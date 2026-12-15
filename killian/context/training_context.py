"""Deterministic training windows and recovery history, independent of LLM."""
from datetime import date, datetime, timedelta, timezone
from collections import defaultdict
from math import isfinite
from zoneinfo import ZoneInfo

TZ = ZoneInfo('Europe/Zurich')


def number(value):
    try:
        if isinstance(value, bool):
            return None
        n = float(value)
        return n if isfinite(n) and n >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


# Parse Garmin timestamps once so all training-window calculations use the same local time basis.
def activity_start(item):
    for field, zone in [('startTimeLocal', TZ), ('startTimeGMT', timezone.utc)]:
        try:
            value = datetime.fromisoformat(str(item.get(field) or '').replace('Z', '+00:00'))
            return (value if value.tzinfo else value.replace(tzinfo=zone)).astimezone(TZ)
        except (ValueError, TypeError):
            continue
    return None


def sport(item):
    value = item.get('activityType')
    return str(value.get('typeKey') if isinstance(value, dict) else value or 'unknown').lower()


# Aggregate raw numerical values rather than asking the LLM to sum activities.
def totals(items):
    result = {'sessions': len(items)}
    for field, key, scale, precision in [('duration','duration_min',60,1), ('distance','distance_km',1000,2), ('elevationGain','gain_m',1,0), ('elevationLoss','loss_m',1,0)]:
        values = [number(i.get(field)) for i in items]
        valid = [x for x in values if x is not None]
        result[key] = round(sum(valid)/scale,precision) if valid or not items else None
        result[key+'_missing_sessions'] = len(items)-len(valid)
    return result


# Build explicit time windows for the selected day; distinguish completed activity from scheduled workouts.
def summarize(items, day, now):
    if items is None:
        return None
    # Start-time attribution, with historical same-day data excluded from prior load.
    cutoff = now if day == now.date() else datetime.combine(day, datetime.min.time(), TZ)
    day_start = datetime.combine(day, datetime.min.time(), TZ)
    dated = [(activity_start(i), i) for i in items if isinstance(i, dict)]
    dated = [(d,i) for d,i in dated if d is not None]
    def make(label, first, last):
        selected = [i for d,i in dated if first <= d < last]
        groups = defaultdict(list)
        for item in selected:
            groups[sport(item)].append(item)
        return {'window':label, 'start_inclusive':first.isoformat(), 'end_exclusive':last.isoformat(),
                'total':totals(selected), 'by_sport':{k:totals(v) for k,v in sorted(groups.items())}}
    return {
        'attribution': 'Activity start time; recorded duration is not time in an HR zone. Sport types are disjoint. Missing values are counted separately.',
        'previous_24_hours':make('24 hours before assessment', (cutoff.astimezone(timezone.utc)-timedelta(hours=24)).astimezone(TZ),cutoff),
        'previous_7_days':make('7 complete calendar days before selected day',day_start-timedelta(days=7),day_start),
        'previous_30_days':make('30 complete calendar days before selected day',day_start-timedelta(days=30),day_start),
        'selected_day':make('Recorded on selected day; historical entries are retrospective only',day_start,now if day == now.date() else day_start+timedelta(days=1)),
    }


# Extract daily recovery observations; missing observations remain missing, not zero.
def recovery_summary(snapshots, day):
    # Keep absent dates and absent values visible; no imputation or readiness score.
    by_day = {s.get('date'):s for s in snapshots if isinstance(s,dict)}
    days=[]
    for offset in range(6,-1,-1):
        key=(day-timedelta(days=offset)).isoformat()
        s=by_day.get(key,{})
        n=s.get('numbers',{})
        days.append({'date':key,'rhr_bpm':number(n.get('rhr')), 'overnight_hrv_ms':number(n.get('hrv')), 'sleep_score':number(n.get('sleep_score')), 'sleep_minutes':round(number(n.get('sleep_duration'))/60,1) if number(n.get('sleep_duration')) is not None else None, 'failures':s.get('failures',[])})
    comparisons={}
    for metric in ('rhr_bpm','overnight_hrv_ms','sleep_score','sleep_minutes'):
        prior=[d[metric] for d in days[:-1] if d[metric] is not None]
        current=days[-1][metric]
        avg=round(sum(prior)/len(prior),1) if prior else None
        comparisons[metric]={'prior_6_days_readings':len(prior),'prior_6_days_average':avg,'selected_day':current,'difference_vs_prior_6_day_average':round(current-sum(prior)/len(prior),1) if current is not None and prior else None,'min_prior':min(prior) if prior else None,'max_prior':max(prior) if prior else None}
    return {'daily':days,'comparisons':comparisons,'note':'Prior 6 calendar days exclude selected day; not Garmin’s rolling 7-day average. Missing readings are null; do not infer a trend from sparse data.'}
