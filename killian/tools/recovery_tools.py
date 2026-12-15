"""Read-only historical Garmin metrics; normalize, cache and aggregate locally."""
from collections import OrderedDict
from datetime import date, datetime, timedelta
from math import isfinite
from statistics import mean, median, pstdev
from threading import RLock
from time import monotonic
from zoneinfo import ZoneInfo

TZ = ZoneInfo('Europe/Zurich')
# Explicit units and broad validity bounds; absent/invalid readings stay null.
METRICS = {
    'resting_hr_bpm': (20, 200), 'overnight_hrv_ms': (1, 500),
    'sleep_hours': (0.01, 24), 'sleep_score': (0, 100),
    'weight_kg': (15, 400), 'running_vo2max': (5, 100),
    'body_battery_at_wake': (0, 100), 'sleep_respiration_per_min': (1, 80),
    'daily_stress': (0, 100),
}
# Both historical recovery tools accept the same inclusive date range.
MAX_RECOVERY_DAYS = 366
# Conservative batches, independent of the tool's overall date range.
SOURCES = {
    'daily': ('get_daily_summaries', 90, ('resting_hr_bpm','daily_stress','body_battery_at_wake')),
    'hrv': ('get_daily_hrv_summaries', 90, ('overnight_hrv_ms',)),
    'sleep': ('get_daily_sleep_summaries', 30, ('sleep_hours','sleep_score','sleep_respiration_per_min','body_battery_at_wake')),
    'weight': ('get_weight_measurements', 90, ('weight_kg',)),
    'vo2': ('get_daily_vo2_max', 90, ('running_vo2max',)),
}


def obj(value):
    return value if isinstance(value, dict) else {}


def pick(*values):
    return next((v for v in values if v is not None), None)


def number(value, low, high):
    if isinstance(value, bool):
        return None
    try:
        n = float(value)
        return round(n, 2) if isfinite(n) and low <= n <= high else None
    except (ValueError, TypeError, OverflowError):
        return None


def day_of(value):
    if isinstance(value, dict):
        value = pick(value.get('localDate'), value.get('date'))
    try:
        return date.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None


def records(raw, keys):
    """Accept only known range envelopes; never recursively harvest unrelated data."""
    # SDK may return None for an HTTP 204 (no measurements).
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    for key in keys:
        value = obj(raw).get(key)
        if isinstance(value, list):
            return value
    raise ValueError('Unexpected range response shape')


def normalize(source, raw, first, last):
    """Keep only dated, allowlisted numeric values. Never forward raw Garmin JSON."""
    keys = {'daily': ('data',), 'hrv': ('hrvSummaries',),
            'sleep': ('dailySleepSummaries','sleepSummaries','data'),
            'weight': ('dailyWeightSummaries','dateWeightList'), 'vo2': ('data',)}
    rows = {}
    dates_seen = 0
    items = records(raw, keys[source])
    for item in items:
        row = obj(item)
        nested = row
        if source == 'hrv':
            nested = obj(row.get('hrvSummary')) or row
        elif source == 'sleep':
            nested = obj(row.get('dailySleepDTO')) or row
        elif source == 'vo2':
            nested = obj(row.get('generic'))  # running only; never use cycling
        stamp = day_of(pick(nested.get('calendarDate'), row.get('calendarDate'),
                            row.get('summaryDate'), row.get('date')))
        if source == 'weight':
            # Garmin weight is grams. Prefer latestWeight, otherwise the latest
            # timestamped measurement for the day; do not use previousDateWeight.
            candidates = [row['latestWeight']] if isinstance(row.get('latestWeight'), dict) else (
                row.get('allWeightMetrics') if isinstance(row.get('allWeightMetrics'), list) else [row])
            for candidate in candidates:
                c = obj(candidate)
                ts = number(c.get('timestampGMT'), 1e11, 5e12)
                d = day_of(pick(c.get('calendarDate'), c.get('date'))) or stamp
                if d is None and ts is not None:
                    d = datetime.fromtimestamp(ts / 1000, TZ).date()
                if d is None:
                    continue
                dates_seen += 1
                kg = number(c.get('weight'), 15000, 400000)
                if first <= d <= last and kg is not None:
                    old = rows.get(d, {})
                    if not old or (ts or 0) >= old.get('_timestamp', 0):
                        rows[d] = {'weight_kg': round(kg / 1000, 2), '_timestamp': ts or 0}
            continue
        if stamp is None:
            continue
        dates_seen += 1
        if not first <= stamp <= last:
            continue
        if source == 'daily':
            values = {'resting_hr_bpm': pick(obj(row.get('heartRate')).get('restingValue'), row.get('restingHeartRate')),
                      'daily_stress': pick(obj(row.get('stress')).get('avgLevel'), row.get('averageStressLevel')),
                      'body_battery_at_wake': pick(row.get('bodyBatteryAtWakeTime'), obj(row.get('bodyBattery')).get('atWakeTime'))}
        elif source == 'hrv':
            values = {'overnight_hrv_ms': nested.get('lastNightAvg')}
        elif source == 'sleep':
            seconds = number(nested.get('sleepTimeSeconds'), 1, 86400)
            values = {'sleep_hours': seconds / 3600 if seconds is not None else None,
                      'sleep_score': pick(obj(obj(nested.get('sleepScores')).get('overall')).get('value'), nested.get('sleepScore')),
                      'sleep_respiration_per_min': nested.get('averageRespirationValue'),
                      'body_battery_at_wake': nested.get('bodyBatteryAtWakeTime')}
        else:
            values = {'running_vo2max': pick(nested.get('vo2MaxPreciseValue'), nested.get('vo2MaxValue'))}
        for metric, value in values.items():
            n = number(value, *METRICS[metric])
            if n is not None:
                rows.setdefault(stamp, {})[metric] = n
    if items and not dates_seen:
        raise ValueError('No recognizable dates in response')
    for row in rows.values():
        row.pop('_timestamp', None)
    return rows


class RecoveryCache:
    """Bounded, account-scoped memory cache. Cache successful normalized batches only."""
    def __init__(self, ttl=900, capacity=128):
        self.ttl, self.capacity = ttl, capacity
        self.entries, self.lock = OrderedDict(), RLock()

    def get(self, key, load, refresh=False):
        with self.lock:
            cached = self.entries.get(key)
            if not refresh and cached and monotonic() - cached[0] < self.ttl:
                self.entries.move_to_end(key)
                return cached[1]
            self.entries.pop(key, None)
            value = load()
            self.entries[key] = (monotonic(), value)
            while len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
            return value


class GarminRecoveryReader:
    """Host-owned SDK client; the agent cannot choose URLs or accounts."""
    def __init__(self, open_client, cache, account_key, *, refresh=False):
        self.open_client, self.cache, self.account_key = open_client, cache, account_key
        self.refresh, self.refreshed = refresh, set()
        self.blocked = False  # Stop new API requests for this investigation after auth/rate-limit errors.

    def __call__(self, first, last, metrics):
        rows, failures = {}, []
        jobs = []
        for source, (method, size, fields) in SOURCES.items():
            if not set(fields).intersection(metrics):
                continue
            start = first
            while start <= last:
                end = min(last, start + timedelta(days=size-1))
                jobs.append((source, method, start, end))
                start = end + timedelta(days=1)
        # Open the authenticated client lazily: cache hits need no authentication.
        from contextlib import ExitStack
        with ExitStack() as stack:
            client = None
            stopped = self.blocked
            for source, method, start, end in jobs:
                key = (self.account_key, source, start, end)
                def load():
                    nonlocal client
                    if stopped:
                        raise RuntimeError('Requests stopped')
                    if client is None:
                        client = stack.enter_context(self.open_client())
                    raw = getattr(client, method)(start, end)
                    return normalize(source, raw, start, end)
                try:
                    batch = self.cache.get(key, load, self.refresh and key not in self.refreshed)
                    self.refreshed.add(key)
                    for d, values in batch.items():
                        rows.setdefault(d, {}).update({k:v for k,v in values.items() if k in metrics})
                except Exception as exc:
                    status = getattr(exc, 'status_code', None) or getattr(exc, 'status', None) or getattr(getattr(exc, 'response', None), 'status_code', None)
                    # Never expose exception messages, raw responses, URLs or credentials.
                    failures.append({'source':source,'start_date':start.isoformat(),'end_date':end.isoformat(),
                                     'reason':'skipped_after_auth_or_rate_limit' if stopped else f'HTTP {status}' if isinstance(status,int) else type(exc).__name__})
                    if status in (401, 403, 429):
                        stopped = self.blocked = True
        return rows, failures


def statistics(rows, first, last, metrics, detailed=False):
    result = {}
    days = (last-first).days+1
    for metric in metrics:
        points = sorted((d, row[metric]) for d,row in rows.items() if first <= d <= last and metric in row)
        vals = [v for _,v in points]
        stat = {'n':len(vals), 'missing_days':days-len(vals), 'mean':round(mean(vals),2) if vals else None,
                'median':round(median(vals),2) if vals else None,
                'sd':round(pstdev(vals),2) if len(vals)>1 else None}
        if detailed:
            stat.update({'first_reading_date':points[0][0].isoformat() if vals else None,
                         'first_reading':vals[0] if vals else None,
                         'last_reading_date':points[-1][0].isoformat() if vals else None,
                         'last_reading':vals[-1] if vals else None,
                         'reading_change':round(vals[-1]-vals[0],2) if len(vals)>1 else None})
        result[metric] = stat
    return result


def compare_period_means(periods, metrics):
    """Compare the requested boundary periods, not individual readings.

    Keep dates and coverage even when a period has no measurements. Never
    silently substitute a different period or imply a change from a single group.
    Differences use the same rounded means the model sees in the period table.
    """
    if len(periods) < 2:
        return {'status':'insufficient_periods', 'metrics':{}}
    first, last = periods[0], periods[-1]
    fields = ('start_date', 'end_date', 'calendar_days', 'includes_incomplete_today')
    comparisons = {}
    for metric in metrics:
        a, b = first['metrics'][metric], last['metrics'][metric]
        start, end = a['mean'], b['mean']
        delta = round(end-start, 2) if start is not None and end is not None else None
        comparisons[metric] = {
            'first_period_mean':start, 'first_period_n':a['n'],
            'last_period_mean':end, 'last_period_n':b['n'],
            'period_mean_change':delta,
            'period_mean_change_pct':round(100*(end-start)/start,2) if delta is not None and start != 0 else None,
        }
    return {'status':'ok' if any(c['period_mean_change'] is not None for c in comparisons.values()) else 'no_comparable_data',
            'first_period':{k:first[k] for k in fields}, 'last_period':{k:last[k] for k in fields},
            'metrics':comparisons}


class RecoveryTools:
    def __init__(self, read, *, as_of):
        self.read, self.as_of = read, as_of

    def schemas(self):
        props = {'start_date':{'type':'string','description':'Inclusive local YYYY-MM-DD'},
                 'end_date':{'type':'string','description':'Inclusive local YYYY-MM-DD, not after assessment date; range up to 366 days'},
                 'metric':{'type':'string','enum':['all',*METRICS], 'description':'Default all; use a single metric for narrower evidence and fewer API requests.'}}
        def schema(name, desc, fields):
            return {'type':'function','function':{'name':name,'description':desc,'parameters':{
                'type':'object','properties':fields,'required':['start_date','end_date'],'additionalProperties':False}}}
        return [schema('search_recovery','Daily Garmin recovery and fitness measurements for 1–366 days, including missing readings. Use for individual dated measurements and before/after workout comparisons over the full requested date range. No historical health data sent to research services.',props),
                schema('summarize_recovery_history','Deterministic Garmin recovery statistics for 1–366 days; compare matched training blocks, use month for annual trends or halves for two periods. Includes coverage, variability, individual boundary readings and explicit first-to-last period mean comparisons; no medical or causal inference.',props | {'group_by':{'type':'string','enum':['halves','month','week'],'description':'Default halves; month = calendar months; week = consecutive 7-day periods from start, same as activity history.'}})]

    def execute(self, name, args):
        schemas = {s['function']['name']:s['function']['parameters']['properties'] for s in self.schemas()}
        if name not in schemas:
            return {'status':'unavailable','reason':'Tool not enabled.'}
        history = name == 'summarize_recovery_history'
        try:
            if not isinstance(args,dict) or set(args)-set(schemas[name]):
                raise ValueError('Unsupported arguments; use the tool schema.')
            first,last = (day_of(args.get(k)) if isinstance(args.get(k), str) and len(args[k]) == 10 else None for k in ('start_date','end_date'))
            limit = MAX_RECOVERY_DAYS
            if first is None or last is None or first.year<1900 or not 1 <= (last-first).days+1 <= limit or last > self.as_of:
                raise ValueError(f'Use 1–{limit} inclusive days in YYYY-MM-DD format, ending on or before {self.as_of}.')
            metric, group = args.get('metric') or 'all', args.get('group_by') or 'halves'
            if metric not in ('all',*METRICS) or group not in ('halves','month','week'):
                raise ValueError('Invalid metric or group_by.')
            metrics = list(METRICS) if metric=='all' else [metric]
        except (TypeError,ValueError) as exc:
            return {'status':'invalid_arguments','reason':str(exc)}
        result = {'start_date':first.isoformat(),'end_date':last.isoformat(), 'calendar_days':(last-first).days+1,
                  'includes_incomplete_today': last==datetime.now(TZ).date(), 'metric':metric}
        try:
            rows, failures = self.read(first,last,metrics)
            total = statistics(rows,first,last,metrics,True)
        except Exception:
            return result | {'status':'unavailable','reason':'Recovery retrieval failed; no measurements can be inferred.'}
        available = any(s['n'] for s in total.values())
        result.update(status='ok' if available else 'unavailable' if failures else 'no_data',
                      total=total, partial=bool(failures), failed_ranges=failures,
                      notes='Missing readings are not zero or interpolated. n counts measured days, not samples within a day. SD is population variability. reading_change is last minus first individual reading, not a period mean change or fitted trend. Today can be incomplete. Weight uses latest daily measurement; VO2max is Garmin running estimate, not Effective VO2max. Recovery markers alone cannot establish adaptation, causation or readiness.')
        if history:
            periods, start = [],first
            days=(last-first).days+1
            while start<=last:
                if group=='halves': end=min(last, first+timedelta(days=max(1,days//2)-1)) if start==first else last
                elif group=='week': end=min(last,start+timedelta(days=6))
                else: end=min(last,(start.replace(day=28)+timedelta(days=4)).replace(day=1)-timedelta(days=1))
                periods.append({'start_date':start.isoformat(),'end_date':end.isoformat(),'calendar_days':(end-start).days+1,
                                'includes_incomplete_today':end==datetime.now(TZ).date(), 'metrics':statistics(rows,start,end,metrics)})
                start=end+timedelta(days=1)
            # Compute comparisons from the full period list before any agent-side trimming.
            result.update(group_by=group, periods=periods, period_mean_comparison=compare_period_means(periods,metrics))
            result['notes'] += ' period_mean_comparison compares the first and last requested groups using rounded means, with measured-day counts; null means unavailable. It remains based on the full range if detail periods are trimmed. Unequal or incomplete periods and sparse readings limit interpretation.'
        else:
            result['days']=[{'date':d.isoformat(),**{m:rows.get(d,{}).get(m) for m in metrics}} for d in (first+timedelta(days=i) for i in range((last-first).days+1))]
        return result
