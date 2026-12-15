"""Deterministic, summary-based Effective VO2max (historical Runalyze-style).

Algorithm references:
https://runalyze.com/help/article/vo2max
https://github.com/Runalyze/Runalyze/blob/support/4.3.x/src/CoreBundle/Bridge/Activity/Calculation/VO2maxCalculator.php
The archived algorithm estimates speed at VO2max from %HRmax and then uses
Daniels/Gilbert oxygen cost. This is a reimplementation of the equations,
not a claim of parity with the current Runalyze service or Garmin VO2max.
"""
from __future__ import annotations

import math


def finite(value):
    """Unknown, boolean and non-finite sensor inputs must not become measurements."""
    if isinstance(value, bool):
        return None
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError, OverflowError):
        return None


def running_max_hr(profile):
    """Prefer the current RUNNING profile; DEFAULT is the documented fallback.

    Do not use cycling HRmax, the activity's own peak HR or an age formula.
    The current setting is used for historical rows too, for consistent comparisons.
    """
    if not isinstance(profile, dict):
        return None
    zones = profile.get('sport_hr_zones') or []
    for sport in ('RUNNING', 'DEFAULT'):
        for row in zones:
            if isinstance(row, dict) and str(row.get('sport', '')).upper() == sport:
                n = finite(row.get('max_hr_bpm'))
                if n is not None and 50 <= n <= 250:
                    return n
    return None


def sport_key(activity):
    value = activity.get('activityType')
    if isinstance(value, dict):
        value = value.get('typeKey')
    return str(value or '').lower().replace(' ', '_')


# Athlete policy: trail running is not eligible for pace/HR-based fitness estimates.
TRAIL_VO2MAX_EXCLUSION = 'Trail running excluded from Effective VO2max by athlete policy.'
RUNNING_TYPES = frozenset({'running', 'treadmill_running',
                           'indoor_running', 'track_running', 'virtual_running',
                           'street_running', 'ultra_run', 'ultra_running', 'obstacle_run'})


def effective_vo2max(activity, max_hr, correction_factor=1.0):
    """Return an estimate and provenance, or a reason why no value is possible.

    Only whole-session distance (m), recorded duration (s), average HR (bpm),
    current running max HR and optional total elevation (m) are used.
    No lap data, LLM calls or extra per-activity API requests are needed.
    """
    sport = sport_key(activity)
    if sport == 'trail_running':
        return {'value': None, 'reason': TRAIL_VO2MAX_EXCLUSION}
    if sport not in RUNNING_TYPES:
        return {'value': None, 'reason': 'Running activities only.'}
    distance, duration, hr, maximum, factor = map(finite, (
        activity.get('distance'), activity.get('duration'), activity.get('averageHR'),
        max_hr, correction_factor))
    if maximum is None or not 50 <= maximum <= 250:
        return {'value': None, 'reason': 'Running/default maximum HR unavailable.'}
    if distance is None or duration is None or distance <= 0 or duration <= 0:
        return {'value': None, 'reason': 'Missing or invalid distance/duration.'}
    if hr is None or not 0 < hr <= maximum:
        return {'value': None, 'reason': 'Average HR missing or exceeds configured max HR.'}
    if factor is None or factor <= 0:
        return {'value': None, 'reason': 'Invalid personal correction factor.'}

    # Historical Runalyze regression: relative HR -> fraction of vVO2max.
    # Use metres per minute in the Daniels/Gilbert speed-cost equation.
    fraction = math.exp((hr / maximum - 1.00466) / 0.68725)

    def estimate(metres):
        speed = (metres * 60 / duration) / fraction
        value = factor * (-4.60 + 0.182258 * speed + 0.000104 * speed**2)
        return value if math.isfinite(value) and value > 0 else None

    # Approximate elevation adjustment (2 m per metre ascent, -1 m per metre
    # descent). Chosen to match the +20 m influence in the user's example.
    # Total ascent/descent cannot capture gradient, technicality or altitude.
    up, down = map(finite, (activity.get('elevationGain'), activity.get('elevationLoss')))
    elevation_known = up is not None and down is not None and up >= 0 and down >= 0
    delta = 2 * up - down if elevation_known else 0.0
    adjusted = distance + delta
    if adjusted <= 0:
        return {'value': None, 'reason': 'Elevation adjustment produced invalid distance.'}
    value = estimate(adjusted)
    if value is None:
        return {'value': None, 'reason': 'Inputs produced a non-positive/invalid estimate.'}
    cautions = []
    if not elevation_known:
        cautions.append('Elevation missing: unadjusted estimate.')
    if (up is not None and up / distance > .02) or (down is not None and down / distance > .02):
        cautions.append('Hilly: compare only similar routes and effort.')
    if duration < 1200 or hr / maximum < .55:
        cautions.append('Short session or low HR: estimate less reliable.')
    return {'value': value, 'unadjusted': estimate(distance), 'max_hr': maximum,
            'factor': factor, 'elevation_delta_m': delta if elevation_known else None,
            'cautions': cautions}


def display_estimate(result, activity):
    """Display missing/excluded values with a reason and warnings separately
    from numeric sorting. Intervals remain whole-session estimates.
    """
    if not result or result.get('value') is None:
        return '—', (result or {}).get('reason', 'No estimate.'), False
    cautions = list(result['cautions'])
    label = ' '.join(str(activity.get(k) or '') for k in ('activityName', '_workout_display')).lower()
    if any(word in label for word in ('interval', 'threshold', 'threashold', 'vo2', 'z4', 'z5', 'fartlek')):
        cautions.append('Interval/quality session: whole-session estimate only.')
    delta = result['elevation_delta_m']
    title = (f"Summary-based estimate; current HRmax {result['max_hr']:g} bpm; "
             f"correction ×{result['factor']:g}; "
             + (f"distance adjustment {delta:+.0f} m. " if delta is not None else 'no elevation adjustment. ')
             + 'Not measured VO2max or Garmin VO2max. '
             + ' '.join(cautions))
    return f"{result['value']:.2f}", title, bool(cautions)


def effective_vo2max_trend(activities, max_hr, correction_factor=1.0):
    """Use the same estimates as the grid; regress against elapsed calendar days.

    Every eligible dated activity is a point, even on duplicate dates. No
    pagination, smoothing, interpolation of missing estimates or extrapolation.
    """
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    points = []
    missing_estimate = missing_date = 0
    for activity in activities:
        estimate = effective_vo2max(activity, max_hr, correction_factor)
        value = estimate.get('value')
        if value is None:
            missing_estimate += 1
            continue
        local = activity.get('startTimeLocal')
        try:
            stamp = datetime.fromisoformat(str(local or activity.get('startTimeGMT') or '').replace('Z', '+00:00'))
            if not local and stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            if not local and stamp.tzinfo is not None:
                stamp = stamp.astimezone(ZoneInfo('Europe/Zurich'))
            day = stamp.date().isoformat()
        except (ValueError, TypeError, OverflowError):
            missing_date += 1
            continue
        points.append({'date': day, 'start': stamp.isoformat(),
                       'name': str(activity.get('activityName') or 'Untitled activity'),
                       'value': round(value, 2),
                       'activity_id': str(activity.get('activityId') or '')})
    points.sort(key=lambda p: (p['date'], p['start'], p['activity_id']))
    trend = []
    if len(points) >= 2:
        xs = [datetime.fromisoformat(p['date']).toordinal() for p in points]
        origin = xs[0]
        xs = [x - origin for x in xs]
        ys = [p['value'] for p in points]
        xmean, ymean = sum(xs) / len(xs), sum(ys) / len(ys)
        variance = sum((x - xmean)**2 for x in xs)
        if variance > 0:
            slope = sum((x - xmean) * (y - ymean) for x, y in zip(xs, ys)) / variance
            trend = [{'date': points[i]['date'], 'value': round(ymean + slope * (xs[i] - xmean), 4)}
                     for i in (0, -1)]
    return {'points': points, 'trend': trend, 'matching_count': len(activities),
            'missing_estimate': missing_estimate, 'missing_date': missing_date,
            'max_hr': max_hr, 'correction_factor': correction_factor}
