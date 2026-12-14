"""Read-only athlete context. Store only allowlisted metrics, never raw profiles.

Garmin supplies the current sport-specific zone floors, not historical zones.
The profile is deliberately independent of the selected recovery date.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import date, datetime, timedelta
from math import isfinite
from threading import RLock
from zoneinfo import ZoneInfo

TZ = ZoneInfo('Europe/Zurich')


def number(value, low, high, decimals=1):
    """Validate physical units and leave missing measurements as None."""
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
        return round(value, decimals) if isfinite(value) and low <= value <= high else None
    except (TypeError, ValueError, OverflowError):
        return None


def obj(value):
    return value if isinstance(value, dict) else {}


def compact(value):
    return value[:80] if isinstance(value, str) and value else None


def clean_fields(record):
    return {k: v for k, v in record.items() if v is not None}


def days(value):
    """Only retain short day names/IDs; never send arbitrary profile data."""
    if not isinstance(value, list):
        return None
    result = []
    for item in value[:7]:
        if isinstance(item, dict):
            item = item.get('dayName', item.get('dayId'))
        if isinstance(item, str) and len(item) <= 20:
            result.append(item)
        elif isinstance(item, int) and not isinstance(item, bool) and 0 <= item <= 7:
            result.append(item)
    return result or None


def normalize_zones(raw):
    """Zone floors are inclusive. Do not derive or transmit lactate threshold HR."""
    if not isinstance(raw, list):
        return None
    result = []
    for row in raw:
        row = obj(row)
        sport = compact(row.get('sport'))
        if not sport:
            continue
        maximum = number(row.get('maxHeartRateUsed'), 50, 250, 0)
        floors = [number(row.get(f'zone{i}Floor'), 20, 250, 0) for i in range(1, 6)]
        # Preserve valid floors, but do not invent a range if a bound is missing.
        valid = all(v is not None for v in floors) and all(a < b for a,b in zip(floors,floors[1:])) and (maximum is None or floors[-1] <= maximum)
        bounds = {}
        if valid:
            for i, floor in enumerate(floors):
                bounds[f'Z{i+1}'] = [int(floor), int(floors[i+1]-1) if i < 4 else (int(maximum) if maximum is not None else None)]
        result.append(clean_fields({'sport':sport, 'calculation_method':compact(row.get('trainingMethod')),
            'max_hr_bpm':maximum, 'resting_hr_used_bpm':number(row.get('restingHeartRateUsed'), 20, 150, 0),
            'resting_hr_auto_update':row.get('restingHrAutoUpdateUsed') if type(row.get('restingHrAutoUpdateUsed')) is bool else None,
            'zone_floors_bpm':{f'Z{i+1}': int(v) for i,v in enumerate(floors) if v is not None},
            'zone_ranges_bpm':bounds or None}))
    return result


def dated(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except (ValueError, TypeError):
        return None


def latest_weight(raw, as_of):
    """Use a dated measurement, not the range average; Garmin weight is grams."""
    records = []
    def add(row, fallback=None):
        row = obj(row)
        stamp = dated(row.get('calendarDate') or row.get('date') or fallback)
        if stamp is None:
            ts = number(row.get('timestampGMT'), 1e11, 5e12, 0)
            if ts is not None:
                stamp = datetime.fromtimestamp(ts / 1000, TZ).date()
        weight = number(row.get('weight'), 15000, 400000, 0)
        if stamp and stamp <= as_of and weight is not None:
            time = number(row.get('timestampGMT'), 1e11, 5e12, 0) or 0
            records.append((stamp, time, clean_fields({'measured_on':stamp.isoformat(), 'weight_kg':round(weight/1000, 2),
                'body_fat_pct':number(row.get('bodyFat'), 0.1, 80), 'bmi':number(row.get('bmi'), 5, 100)})))
    root = obj(raw)
    for day in root.get('dailyWeightSummaries') or []:
        day = obj(day)
        # Prefer the API's latestWeight to avoid guessing order within a day.
        latest = day.get('latestWeight')
        if isinstance(latest, dict):
            add(latest, day.get('calendarDate') or day.get('summaryDate') or day.get('date'))
        else:
            for row in day.get('allWeightMetrics') or []:
                add(row, day.get('calendarDate') or day.get('summaryDate') or day.get('date'))
    # The preceding measurement can be useful if the 90-day window is empty.
    add(root.get('previousDateWeight'))
    for row in (raw if isinstance(raw, list) else root.get('dateWeightList') or []):
        add(row)
    return max(records, key=lambda row:(row[0],row[1]))[2] if records else None


def latest_running_vo2(raw, as_of):
    """Garmin's generic maxmet block is the running estimate; ignore cycling."""
    candidates = []
    for entry in raw if isinstance(raw, list) else []:
        running = obj(obj(entry).get('generic'))
        stamp = dated(running.get('calendarDate'))
        value = number(running.get('vo2MaxPreciseValue'), 5, 100)
        if value is None:
            value = number(running.get('vo2MaxValue'), 5, 100)
        if stamp and stamp <= as_of and value is not None:
            candidates.append((stamp, value))
    if candidates:
        stamp, value = max(candidates)
        return {'value_ml_kg_min':value, 'measured_on':stamp.isoformat(), 'sport':'running'}
    return None


def normalize(raw, as_of):
    """Explicit allowlist: no identifiers, raw JSON, or lactate threshold HR."""
    # The documented fitness-age endpoint can return a list; accept a
    # single object as well for compatibility. Choose the latest dated row.
    age_raw = raw.get('age')
    if isinstance(age_raw, list):
        age_rows = [r for r in age_raw if isinstance(r, dict)]
        age = max(age_rows, key=lambda r: str(r.get('lastUpdated') or ''), default={})
    else:
        age = obj(age_raw)
    profile = obj(raw.get('profile'))
    # Public profile settings normally omit height. Accept explicit cm only;
    # never reverse-engineer height from rounded weight/BMI.
    body = obj(profile.get('userData'))
    height = number(profile.get('heightCm', body.get('heightCm')), 50, 260)
    if height is None:
        height = number(profile.get('height', body.get('height')), 50, 260)
    return {'source':'Garmin Connect Personal API', 'as_of':as_of.isoformat(),
            'chronological_age_years':number(age.get('chronologicalAge'), 1, 120),
            'fitness_age_years':number(age.get('fitnessAge'), 1, 120),
            'height_cm':height, 'body_composition':latest_weight(raw.get('weight'), as_of),
            'running_vo2max':latest_running_vo2(raw.get('vo2'), as_of),
            'available_training_days':days(profile.get('availableTrainingDays', profile.get('preferredTrainingDays'))),
            'preferred_long_training_days':days(profile.get('preferredLongTrainingDays')),
            'sport_hr_zones':normalize_zones(raw.get('zones'))}


class AthleteCache:
    """One in-memory snapshot per account/key/day; explicit refresh replaces it."""
    def __init__(self):
        self._lock = RLock()
        self._data = {}

    def get(self, key, as_of, open_client, *, refresh=False):
        with self._lock:
            for k in list(self._data):
                if k[1] != as_of:
                    del self._data[k]
            cache_key = (key, as_of)
            if cache_key in self._data and not refresh:
                return deepcopy(self._data[cache_key])
            raw, failures = {}, []
            try:
                with open_client() as client:
                    calls = [('zones', lambda: client.get_heart_rate_zones()),
                             ('age', lambda: client.get_fitness_age(as_of)),
                             ('profile', lambda: client.get_user_profile_settings()),
                             ('weight', lambda: client.get_weight_measurements(as_of-timedelta(days=89), as_of)),
                             ('vo2', lambda: client.get_daily_vo2_max(as_of-timedelta(days=29), as_of))]
                    for name, call in calls:
                        try:
                            raw[name] = call()
                        except Exception as exc:
                            failures.append(name)
                            if getattr(exc,'status_code',None) in (401,429):
                                failures.append('remaining requests skipped')
                                break
            except Exception:
                failures.append('connection')
            data = normalize(raw, as_of)
            data['unavailable_requests'] = failures
            data['fetched_at'] = datetime.now(TZ).strftime('%H:%M:%S')
            self._data[cache_key] = data
            return deepcopy(data)
