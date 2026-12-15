"""Normalize Garmin post-workout self-evaluation and cache detail-only fields.

No credentials, raw detail payloads or user ratings are persisted to disk.
"""
from collections import OrderedDict
from threading import RLock
from time import monotonic

FEEL_LABELS = {0: 'Very weak', 25: 'Weak', 50: 'Normal', 75: 'Strong', 100: 'Very strong'}
FIELDS = ('directWorkoutRpe', 'directWorkoutFeel')


def feedback(item):
    # Prefer the list's values, then nested summaryDTO if supplied. Zero is
    # a valid feeling, but not a valid value for Garmin's 1–10 effort scale.
    nested = item.get('summaryDTO')
    nested = nested if isinstance(nested, dict) else {}
    def read(key, valid):
        for raw in (item.get(key), nested.get(key)):
            if type(raw) in (int, float) and raw in valid:
                return int(raw)
        return None
    raw_rpe = read(FIELDS[0], range(10, 101, 10))
    raw_feel = read(FIELDS[1], FEEL_LABELS)
    return {'rpe': raw_rpe // 10 if raw_rpe is not None else None,
            'feel': FEEL_LABELS.get(raw_feel)}


class FeedbackCache:
    """Bounded, account-scoped TTL cache of just the two detail fields."""
    def __init__(self, ttl=900, capacity=2048, clock=monotonic):
        self.ttl, self.capacity, self.clock = ttl, capacity, clock
        self.cache = OrderedDict()
        self.lock = RLock()

    def enrich(self, items, account_key, open_client, *, refresh=False):
        # Copies avoid modifying the shared raw list cache. One client per batch;
        # only selected rows need enrichment, not the whole historical range.
        from contextlib import ExitStack
        rows = [dict(item) for item in items]
        with self.lock, ExitStack() as stack:
            client = None
            stop = False
            for row in rows:
                values = feedback(row)
                if all(v is not None for v in values.values()):
                    continue
                try:
                    ident = int(row['activityId'])
                    if ident <= 0: continue
                except (KeyError, ValueError, TypeError, OverflowError):
                    continue
                key = (account_key, ident)
                entry = self.cache.get(key)
                if not refresh and entry is not None and self.clock() - entry[0] < self.ttl:
                    fields = entry[1]
                    self.cache.move_to_end(key)
                elif not stop:
                    try:
                        if client is None:
                            client = stack.enter_context(open_client())
                        detail = client.get_activity(ident)
                        if not isinstance(detail, dict) or not isinstance(detail.get('summaryDTO'), dict):
                            raise ValueError('Unexpected activity detail response')
                        summary = detail['summaryDTO']
                        fields = {k: summary.get(k) for k in FIELDS}
                        self.cache[key] = (self.clock(), fields)
                        self.cache.move_to_end(key)
                        while len(self.cache) > self.capacity:
                            self.cache.popitem(last=False)
                    except Exception as exc:
                        # Do not cache failures or disclose raw server responses.
                        status = getattr(exc, 'status_code', None)
                        if status is None:
                            status = getattr(getattr(exc, 'response', None), 'status_code', None)
                        if status != 404: stop = True
                        row['_feedback_unavailable'] = True
                        continue
                else:
                    row['_feedback_unavailable'] = True
                    continue
                for key, name in zip(FIELDS, ('rpe', 'feel')):
                    if values[name] is None and fields.get(key) is not None:
                        row[key] = fields[key]
        return rows
