"""Read-only calendar tools for Killian's bounded tool planner.

The host injects a trusted weekly calendar reader. The model supplies only dates;
never URLs, credentials, account IDs or executable code. The existing iCal cache
and recurring-event parser stay in app.py and are reused by dependency injection.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Callable

MAX_DAYS = 31
MAX_WORKOUTS = 24
MAX_BUSY_SLOTS = 80


def _range(args: dict) -> tuple[date, date]:
    """Validate an inclusive ISO date range before any calendar access."""
    if not isinstance(args, dict) or set(args) != {'start_date', 'end_date'}:
        raise ValueError('Expected start_date and end_date only.')
    dates = []
    for name in ('start_date', 'end_date'):
        value = args[name]
        if not isinstance(value, str):
            raise ValueError('Dates must be YYYY-MM-DD.')
        parsed = date.fromisoformat(value)
        if parsed.isoformat() != value or not 1900 <= parsed.year <= 9998:
            raise ValueError('Dates must be YYYY-MM-DD in the supported range.')
        dates.append(parsed)
    first, last = dates
    if not 1 <= (last - first).days + 1 <= MAX_DAYS:
        raise ValueError('Choose an inclusive range of 1–31 days.')
    return first, last


def _compact(value, limit):
    return ' '.join(str(value or '').split())[:limit]


class CalendarTools:
    """Request-scoped tools; the caller controls which sources are available."""

    def __init__(self, read_week: Callable, *, allow_google: bool = False):
        self.read_week = read_week
        self.allow_google = allow_google

    def schemas(self):
        # OpenAI-compatible function schemas are consumed by ChatOllama.bind_tools.
        # They mirror the explicit allowlist in execute(), not arbitrary callables.
        definitions = [('get_training_calendar', 'Read planned Garmin workouts for an inclusive date range; up to 31 days. Only planned events, not completed activities.')]
        if self.allow_google:
            definitions.append(('get_calendar_availability', 'Read busy time slots from the configured Google calendar for an inclusive date range; up to 31 days. No appointment names. Gaps are not confirmed free time.'))
        return [{'type': 'function', 'function': {'name': name, 'description': description,
                 'parameters': {'type': 'object', 'properties': {
                     'start_date': {'type': 'string', 'description': 'Local date YYYY-MM-DD, inclusive'},
                     'end_date': {'type': 'string', 'description': 'Local date YYYY-MM-DD, inclusive'}},
                     'required': ['start_date', 'end_date'], 'additionalProperties': False}}}
                for name, description in definitions]

    def execute(self, name: str, args: dict) -> dict:
        """Dispatch one approved tool and return bounded, JSON-safe data."""
        if name not in {s['function']['name'] for s in self.schemas()}:
            return {'status': 'unavailable', 'reason': 'Tool not enabled.'}
        try:
            first, last = _range(args)
        except (ValueError, TypeError, OverflowError):
            return {'status': 'invalid_range', 'reason': 'Use an inclusive YYYY-MM-DD range of 1–31 days.'}
        source = 'garmin' if name == 'get_training_calendar' else 'google'
        result = {'source': source, 'start_date': first.isoformat(), 'end_date': last.isoformat(),
                  'timezone': 'Europe/Zurich', 'coverage_note': 'The configured feed may omit events or restrict its export horizon. Empty results do not establish availability.'}
        rows = []
        week = first - timedelta(days=first.weekday())
        try:
            # Each week is expanded by the existing parser, using its shared feed cache.
            while week <= last:
                data = self.read_week(week, source)
                if data.get('errors'):
                    raise ValueError('Feed unavailable')
                for day in data['days']:
                    if first <= day['day'] <= last:
                        for event in day['events']:
                            if event.get('source') == source:
                                rows.append((day['day'], event))
                week += timedelta(days=7)
        except Exception:
            # Never expose raw exceptions: subscription URLs may be private.
            return result | {'status': 'unavailable', 'reason': 'Configured calendar feed could not be read.'}
        rows.sort(key=lambda pair: (pair[0], not pair[1].get('all_day'), pair[1].get('sort_time').isoformat() if pair[1].get('sort_time') else '', str(pair[1].get('time', ''))))
        events = []
        for day, event in rows:
            item = {'date': day.isoformat(), 'time': _compact(event.get('time'), 32), 'all_day': bool(event.get('all_day'))}
            if source == 'garmin':
                item.update(title=_compact(event.get('title'), 120), description=_compact(event.get('description'), 240))
            else:
                # TRANSPARENT events do not block time. Untimed/zero-length
                # events cannot establish a busy interval. Never forward titles.
                if event.get('transparent') or (not item['all_day'] and '–' not in item['time']):
                    continue
            if item not in events:
                events.append(item)
        limit = MAX_WORKOUTS if source == 'garmin' else MAX_BUSY_SLOTS
        key = 'planned_workouts' if source == 'garmin' else 'busy_slots'
        return result | {'status': 'ok', 'count': len(events), 'truncated': len(events) > limit,
                         key: events[:limit]}
