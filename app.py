"""Local-only Flask UI for Garmin Connect Personal API activity search."""

from __future__ import annotations

import json
import logging
import math
import os
from collections import OrderedDict
from datetime import date, datetime, timedelta
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import RLock
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

from flask import Flask, Response, render_template_string, request, url_for, stream_with_context
from garmin_personal_api import GarminPersonalApiClient, PersonalApiAuthenticator
from recovery_narrator import RecoveryNarrator
from killian_coach import KillianCoach, ASK_SYSTEM
from race_context import RaceCache, coach_context
from athlete_context import AthleteCache
from calendar_tools import CalendarTools
from activity_tools import ActivityTools
from activity_feedback import FeedbackCache, feedback

feedback_cache = FeedbackCache()
from time import monotonic
from model_settings import local_models, capabilities, resolve_settings
from activity_vo2max import effective_vo2max, running_max_hr, display_estimate

race_cache = RaceCache()
athlete_cache = AthleteCache()

recovery_narrator = RecoveryNarrator()
killian_coach = KillianCoach()


# Configuration: set these environment variables outside the source code.
# Select one account per application process. Restart to change account.
GARMIN_CONFIG_DIR = Path.home() / ".config" / "garmin"


def load_api_key(env_name: str, filename: str) -> str:
    value = os.environ.get(env_name, "").strip()

    if value:
        return value

    key_file = GARMIN_CONFIG_DIR / filename

    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()

    return ""


MAIN_USER_API_KEY = load_api_key(
    "GARMIN_MAIN_USER_API_KEY",
    "connect-personal-api-key"
)

OTHER_USER_API_KEY = load_api_key(
    "GARMIN_OTHER_USER_API_KEY",
    "connect-personal-api-key-other_user"
)

ACCOUNT = os.environ.get("GARMIN_ACCOUNT", "MAIN_USER").strip().upper()

if ACCOUNT == "MAIN_USER":
    API_KEY = MAIN_USER_API_KEY
    KEY_VARIABLE = "GARMIN_MAIN_USER_API_KEY"
    KEY_FILE = GARMIN_CONFIG_DIR / "connect-personal-api-key"
elif ACCOUNT == "OTHER_USER":
    API_KEY = OTHER_USER_API_KEY
    KEY_VARIABLE = "GARMIN_OTHER_USER_API_KEY"
    KEY_FILE = GARMIN_CONFIG_DIR / "connect-personal-api-key-other_user"
else:
    raise ValueError("GARMIN_ACCOUNT must be MAIN_USER or OTHER_USER")

PAGE_SIZE = 20
WORKOUT_CACHE_SIZE = 2048
FETCH_SIZE = 99
MAX_FETCH_BATCHES = 1000
SEARCH_CACHE_SIZE = 3
SEARCH_CACHE_TTL = 900
SORT_FIELDS = {"date", "name", "workout", "sport", "distance", "elevation", "effective_vo2max"}
# Personal calibration stays account-specific. Override locally if desired.
VO2_CORRECTION_FACTOR = float(os.environ.get("KILLIAN_VO2_CORRECTION_FACTOR", "1.12" if ACCOUNT == "MAIN_USER" else "1.0"))
if not math.isfinite(VO2_CORRECTION_FACTOR) or VO2_CORRECTION_FACTOR <= 0:
    raise ValueError("KILLIAN_VO2_CORRECTION_FACTOR must be finite and positive")
NUMERIC_SORT_FIELDS = {"distance": "distance", "elevation": "elevationGain"}
FILTER_FIELDS = ("min_distance", "max_distance", "min_elevation", "max_elevation")
API_SORT_FIELDS = {"date": "startLocal", "name": "name"}
ACTIVITIES_ENDPOINT = "/activitylist-service/activities/search/activities"

# Each filter combination has one in-memory snapshot, shared by all sort orders.
_search_cache: OrderedDict[tuple[str, str, str, str], tuple[float, list[dict[str, Any]]]] = OrderedDict()
_search_lock = RLock()

# In-memory only; keyed by the API key fingerprint and recorded activity ID.
_workout_cache: dict[tuple[str, int], str] = {}

COMMON_SPORT_TYPES = [
    ("", "All sports"),
    ("running", "Running — all"),
    ("running/trail_running", "Running › Trail running"),
    ("cycling", "Cycling"),
    ("swimming", "Swimming"),
    ("fitness_equipment", "Fitness equipment — all"),
    ("fitness_equipment/strength_training", "Fitness equipment › Strength training"),
    ("fitness_equipment/elliptical", "Fitness equipment › Elliptical"),
    ("fitness_equipment/stair_climbing", "Fitness equipment › Stair Climbing"),
]


# The official SDK logs request paths at INFO. Keep this small app quiet by default.
logging.getLogger("garmin_personal_api").setLevel(logging.WARNING)

app = Flask(__name__, instance_relative_config=True)
Path(app.instance_path).mkdir(mode=0o700, parents=True, exist_ok=True)


def _positive_page(raw: str | None) -> int:
    try:
        return max(1, int(raw or "1"))
    except ValueError:
        return 1


def _format_distance(metres: Any) -> str:
    try:
        return f"{float(metres) / 1000:.2f} km"
    except (TypeError, ValueError):
        return "—"

import re

def _session_type(workout: str, activity: str) -> str:
    workout = (workout or "").lower()

    is_z4 = any(
        x in workout for x in ("z4", "threshold", "threashold")
    )

    if is_z4:
        minutes = set(re.findall(
            r"(?<!\d)(\d+)\s*(?:'|min\b)(?!'|\s*r)",
            workout
        ))        
        if minutes & {"4", "5"}:
            return "Mid z4 intervals"

        if minutes & {"1", "2"} or re.search(
            r"(?<!\d)30(?:''|\"|s\b|(?=\s|$))", workout
        ):
            return "Short z4 intervals"

        if minutes & {"10", "12"}:
            return "Long z4 intervals"

    if "z5" in workout:
        return "Z5 Day!"

    return "-"

def _format_duration(seconds: Any) -> str:
    try:
        total = max(0, int(float(seconds)))
    except (TypeError, ValueError):
        return "—"
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


def _type_name(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("typeKey")
    return str(value).replace("_", " ").title() if value else "—"

def _terrain(elevation: str | float | None) -> str:
    try:
        elevation = float(elevation)
    except (TypeError, ValueError):
        return "—"

    if elevation < 100:
        return "Flat"
    if elevation < 900:
        return "Hilly"
    if elevation < 2000:
        return "Mountain"

    return "Epic Mountain"

# Presentation adapter: turn raw Garmin JSON dictionaries into display-ready table rows.
def _rows(items: Any) -> list[dict[str, str]]:
    if not isinstance(items, list):
        return []
    rows: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        vo2_text, vo2_detail, vo2_caution = display_estimate(item.get("_effective_vo2max"), item)
        ratings = feedback(item)
        rows.append(
            {
                "rpe": f"{ratings['rpe']}/10" if ratings["rpe"] is not None else "—",
                "feel": ratings["feel"] or "—",
                "feedback_detail": "Garmin detail lookup unavailable" if item.get("_feedback_unavailable") else "Garmin post-activity self-evaluation; dash means not available",
                "id": str(item.get("activityId") or "—"),
                "name": str(item.get("activityName") or "Untitled activity"),
                "session_type":_session_type(item.get("_workout_display", "Unavailable"),_type_name(item.get("activityType"))),
                "terrain": _terrain(item.get('elevationGain')),
                "workout": item.get("_workout_display", "Unavailable"),
                "type": _type_name(item.get("activityType")),
                "start": str(item.get("startTimeLocal") or item.get("startTimeGMT") or "—"),
                "distance": _format_distance(item.get("distance")),
                "elevation": (
                    f"{item['elevationGain']:.0f} D+ / "
                    f"{item['elevationLoss']:.0f} D-"
                    if item.get("elevationGain") is not None
                    and item.get("elevationLoss") is not None
                    else "—"
                ),
                "duration": _format_duration(item.get("duration")),
                "calories": str(item.get("calories") if item.get("calories") is not None else "—"),
                "effective_vo2max": vo2_text,
                "effective_vo2max_detail": vo2_detail,
                "effective_vo2max_caution": vo2_caution,
                "heart_rate": str(
                    item.get("averageHR") if item.get("averageHR") is not None else "—"
                ),
            }
        )
    return rows


# Authentication and account isolation: cached tokens are keyed by an API-key fingerprint.
def _token_cache_file(api_key: str) -> Path:
    # A rotated key or different account must never reuse the old token cache.
    fingerprint = sha256(api_key.encode("utf-8")).hexdigest()[:20]
    return Path(app.instance_path) / f"garmin-token-{ACCOUNT.lower()}-{fingerprint}.json"


def get_race_snapshot(*, refresh: bool = False) -> dict | None:
    # The two accounts have independent local goal files; do not mix athletes.
    goals_path = Path(__file__).resolve().parent / ('goals.json' if ACCOUNT == 'MAIN_USER' else 'goals-other_user.json')
    def open_client():
        if not API_KEY:
            raise RuntimeError("Garmin API key not configured")
        with PersonalApiAuthenticator(bearer_token_cache_file=_token_cache_file(API_KEY)) as authenticator:
            token = authenticator.obtain_token(API_KEY)
        return GarminPersonalApiClient(token.access_token)
    return race_cache.get(ACCOUNT + ':' + sha256(API_KEY.encode()).hexdigest(), datetime.now(ZoneInfo('Europe/Zurich')).date(), open_client, goals_path=goals_path, refresh=refresh)


def get_athlete_snapshot(*, refresh: bool = False) -> dict | None:
    # Independent from recovery date: these are CURRENT Garmin sport settings.
    if not API_KEY:
        return None
    def open_client():
        with PersonalApiAuthenticator(bearer_token_cache_file=_token_cache_file(API_KEY)) as authenticator:
            token = authenticator.obtain_token(API_KEY)
        return GarminPersonalApiClient(token.access_token)
    return athlete_cache.get(ACCOUNT + ':' + sha256(API_KEY.encode()).hexdigest(),
                             datetime.now(ZoneInfo('Europe/Zurich')).date(), open_client, refresh=refresh)


def race_pace(seconds: float | None) -> str:
    if seconds is None:
        return '—'
    minutes, secs = divmod(round(seconds), 60)
    return f'{minutes}:{secs:02d} /km'


def _build_sport_types(items: Any) -> list[tuple[str, str]]:
    """Convert Garmin's reference records to the tuples expected by Jinja."""
    if not isinstance(items, list):
        raise ValueError("Unexpected activity types response")

    records = [
        item for item in items
        if isinstance(item, dict) and item.get("typeId") is not None
        and isinstance(item.get("typeKey"), str) and item["typeKey"]
    ]
    if not records:
        raise ValueError("No valid activity types returned")

    lookup = {str(item["typeId"]): item["typeKey"] for item in records}
    options = {"": "All sports"}

    for item in records:
        key = item["typeKey"]
        if key.lower() == "any" or item.get("isHidden") is True:
            continue
        parent = lookup.get(str(item.get("parentTypeId")))
        if parent and parent != key and parent.lower() != "any":
            value = f"{parent}/{key}"
            label = f"{_type_name(parent)} › {_type_name(key)}"
        else:
            value = key
            label = _type_name(key)
        options[value] = label

    return [("", "All sports")] + sorted(
        ((value, label) for value, label in options.items() if value),
        key=lambda option: option[1].casefold(),
    )


def _workout_names(workouts: Any) -> str:
    if workouts is None:
        return "—"

    if not isinstance(workouts, list) or any(
        not isinstance(workout, dict) for workout in workouts
    ):
        raise ValueError("Unexpected activity workouts response")

    names = []

    for workout in workouts:
        name = workout.get("workoutName")
        name = name.strip() if isinstance(name, str) else ""

        if name:
            names.append(name)

    return " / ".join(dict.fromkeys(names)) or "—"

# Activity enrichment: fill workout names only when needed and reuse successful lookups.
def _add_activity_workouts(
    client: GarminPersonalApiClient, api_key: str, activities: list[dict[str, Any]]
) -> None:
    """Enrich the current page, using the existing authenticated client."""
    fingerprint = sha256(api_key.encode("utf-8")).hexdigest()
    stop_lookups = False

    for activity in activities:
        if not isinstance(activity, dict):
            continue

        # Keep successful enrichment in the search snapshot even if the
        # smaller shared workout cache has been evicted.
        if activity.get("_workout_display") not in (None, "Unavailable"):
            continue

        # Use the summary name directly if Garmin provides one.
        name = activity.get("workoutName")
        if isinstance(name, str) and name.strip():
            activity["_workout_display"] = name.strip()
            continue

        try:
            activity_id = int(activity["activityId"])
            if activity_id <= 0:
                raise ValueError("Invalid activity ID")
        except (KeyError, TypeError, ValueError, OverflowError):
            activity["_workout_display"] = "Unavailable"
            continue

        cache_key = (fingerprint, activity_id)
        cached_name = _workout_cache.get(cache_key)
        if cached_name is not None:
            activity["_workout_display"] = cached_name
            continue

        if stop_lookups:
            activity["_workout_display"] = "Unavailable"
            continue

        try:
            workouts = client.get_activity_workouts(activity_id)
            name = _workout_names(workouts)
        except Exception as exc:
            app.logger.warning("Garmin workout lookup failed: %s", type(exc).__name__)
            activity["_workout_display"] = "Unavailable"
            # A missing resource is specific to one activity. For other failures,
            # stop this page's extra calls (e.g. rate limits or network problems).
            if getattr(exc, "status_code", None) != 404:
                stop_lookups = True
            continue

        # Cache successful lookups, including activities without a workout.
        # Failures are not cached, so a subsequent search can retry.
        if len(_workout_cache) >= WORKOUT_CACHE_SIZE:
            _workout_cache.clear()
        _workout_cache[cache_key] = name
        activity["_workout_display"] = name


# API pagination: collect matching activities before global sorting and filtering.
def _fetch_all_activities(
    client: GarminPersonalApiClient, *, start_date: str, end_date: str,
    activity_type: str, api_sort: str | None, direction: str
) -> list[dict[str, Any]]:
    """Read all matching summaries; the API does not return a total count."""
    parent, _, subtype = activity_type.partition("/")
    activities: list[dict[str, Any]] = []
    seen: set[str] = set()
    offset = 0
    for _ in range(MAX_FETCH_BATCHES):
        if api_sort:
            params = {
                "start": offset, "limit": FETCH_SIZE,
                "sortBy": api_sort, "sortOrder": direction,
            }
            for key, value in (("startDate", start_date), ("endDate", end_date),
                               ("activityType", parent), ("activitySubType", subtype)):
                if value:
                    params[key] = value
            batch = client.get(ACTIVITIES_ENDPOINT, params=params)
        else:
            batch = client.search_activities(
                start=offset, limit=FETCH_SIZE,
                start_date=start_date or None, end_date=end_date or None,
                activity_type=parent or None, activity_sub_type=subtype or None,
            )
        if not isinstance(batch, list):
            raise ValueError("Unexpected activity search response")
        if not batch:
            return activities
        added = 0
        for item in batch:
            if not isinstance(item, dict) or not item.get("activityId"):
                raise ValueError("Activity summary is missing its ID")
            activity_id = str(item["activityId"])
            if activity_id not in seen:
                seen.add(activity_id)
                activities.append(item)
                added += 1
        if not added:
            raise ValueError("Garmin returned a repeated activity page")
        # Advance by actual response length, not the requested batch size.
        # Continue to an empty response in case Garmin caps its page size.
        offset += len(batch)
    raise ValueError("Activity search exceeded the safety limit; narrow the date range")


def _number(value: Any) -> float | None:
    """Read a finite, non-negative measurement; zero is a valid value."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _parse_range(lower: str, upper: str, label: str) -> tuple[float | None, float | None]:
    minimum = _number(lower) if lower else None
    maximum = _number(upper) if upper else None
    if (lower and minimum is None) or (upper and maximum is None):
        raise ValueError(f"Enter valid non-negative {label} bounds.")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(f"Minimum {label} must not exceed maximum {label}.")
    return minimum, maximum


def _in_range(value: Any, bounds: tuple[float | None, float | None], scale: float = 1) -> bool:
    minimum, maximum = bounds
    if minimum is None and maximum is None:
        return True
    number = _number(value)
    if number is None:
        return False
    number /= scale
    return (minimum is None or number >= minimum) and (maximum is None or number <= maximum)


def _activity_sort_value(item: dict[str, Any], sort_by: str) -> str | float | None:
    if sort_by == "effective_vo2max":
        return (item.get("_effective_vo2max") or {}).get("value")
    if sort_by in NUMERIC_SORT_FIELDS:
        return _number(item.get(NUMERIC_SORT_FIELDS[sort_by]))
    if sort_by == "date":
        value = item.get("startTimeLocal") or item.get("startTimeGMT")
    elif sort_by == "name":
        value = item.get("activityName") or "Untitled activity"
    elif sort_by == "sport":
        value = _type_name(item.get("activityType"))
    else:
        value = item.get("_workout_display")
    text = str(value or "").strip()
    return None if text in ("", "—", "Unavailable") else text.casefold()


def _sort_activities(activities: list[dict[str, Any]], sort_by: str,
                     direction: str) -> list[dict[str, Any]]:
    # Stable secondary ordering keeps equal names/sports/workouts predictable.
    ordered = sorted(activities, key=lambda item: str(item.get("activityId", "")))
    ordered.sort(key=lambda item: _activity_sort_value(item, "date") or "", reverse=True)
    present = [item for item in ordered if _activity_sort_value(item, sort_by) is not None]
    missing = [item for item in ordered if _activity_sort_value(item, sort_by) is None]
    present.sort(key=lambda item: _activity_sort_value(item, sort_by),
                 reverse=direction == "desc")
    return present + missing


def _open_activity_client(api_key: str) -> GarminPersonalApiClient:
    with PersonalApiAuthenticator(bearer_token_cache_file=_token_cache_file(api_key)) as authenticator:
        token = authenticator.obtain_token(api_key)
    return GarminPersonalApiClient(token.access_token)


def _cached_activity_summaries(*, api_key, start_date, end_date, activity_type, sort_by="date", direction="desc", refresh=False):
    """Shared raw Garmin cache for grid, training windows and agent searches.
    Cache identity is the account fingerprint and exact API filter/date range.
    Only the grid enriches missing workout names via additional API requests.
    """
    cache_key = (sha256(api_key.encode("utf-8")).hexdigest(),
                 start_date, end_date, activity_type)

    with _search_lock:
        if refresh or cache_key not in _search_cache or monotonic() - _search_cache[cache_key][0] >= SEARCH_CACHE_TTL:
            with _open_activity_client(api_key) as client:
                # Try documented API sort names for date/name. Sport and workout
                # use the default chronological fetch and local sorting.
                api_sort = API_SORT_FIELDS.get(sort_by, "startLocal")
                api_direction = direction if sort_by in API_SORT_FIELDS else "desc"
                try:
                    activities = _fetch_all_activities(
                        client, start_date=start_date, end_date=end_date,
                        activity_type=activity_type, api_sort=api_sort,
                        direction=api_direction,
                    )
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    if status is None:
                        status = getattr(getattr(exc, "response", None), "status_code", None)
                    # Retry without sorting only when unsupported/rejected, not
                    # after rate limiting or a general network/server failure.
                    if status not in (400, 422) and not isinstance(exc, (TypeError, AttributeError)):
                        raise
                    app.logger.warning("Garmin API sorting rejected; using local sort")
                    activities = _fetch_all_activities(
                        client, start_date=start_date, end_date=end_date,
                        activity_type=activity_type, api_sort=None, direction="desc",
                    )
            _search_cache[cache_key] = (monotonic(), activities)
            _search_cache.move_to_end(cache_key)
            while len(_search_cache) > SEARCH_CACHE_SIZE:
                _search_cache.popitem(last=False)
        else:
            activities = _search_cache[cache_key][1]
            _search_cache.move_to_end(cache_key)

        return activities


# Shared feedback enrichment: the same account cache serves the UI and agent.
def _enrich_activity_feedback(items, api_key, *, refresh=False):
    return feedback_cache.enrich(items, sha256(api_key.encode()).hexdigest(),
                                 lambda: _open_activity_client(api_key), refresh=refresh)


# Activity exploration: filter and sort the cached raw records, then slice the requested page.
def search_activities(
    *, api_key: str, start_date: str, end_date: str, activity_type: str,
    page: int, sort_by: str, direction: str, refresh: bool = False,
    distance_bounds: tuple[float | None, float | None] = (None, None),
    elevation_bounds: tuple[float | None, float | None] = (None, None),
    vo2_max_hr: float | None = None,
) -> tuple[list[dict[str, Any]], int, int, bool]:
    """Return one sorted page, its actual page number, total count and warning flag."""
    def enrich(items):
        if any(item.get("_workout_display") in (None, "Unavailable") for item in items):
            with _open_activity_client(api_key) as client:
                _add_activity_workouts(client, api_key, items)

    with _search_lock:
        activities = _cached_activity_summaries(api_key=api_key, start_date=start_date, end_date=end_date,
            activity_type=activity_type, sort_by=sort_by, direction=direction, refresh=refresh)

        # Filter cached raw summaries before sorting, enrichment and pagination.
        # Distance bounds are kilometres; Garmin distance is in metres.
        # Elevation bounds apply only to positive elevation gain (D+).
        activities = [item for item in activities
                      if _in_range(item.get("distance"), distance_bounds, 1000)
                      and _in_range(item.get("elevationGain"), elevation_bounds)]

        # Only workout sorting requires enrichment of the complete filtered set.
        if sort_by == "workout":
            enrich(activities)
        # For VO2max sorting, derive the metric for every filtered record BEFORE
        # pagination. Copies prevent stale estimates in the raw activity cache.
        if sort_by == "effective_vo2max":
            activities = [dict(item, _effective_vo2max=effective_vo2max(
                item, vo2_max_hr, VO2_CORRECTION_FACTOR)) for item in activities]
        # Local sorting is authoritative, including if Garmin ignored sortBy.
        ordered = _sort_activities(activities, sort_by, direction)
        total = len(ordered)
        total_pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
        page = min(page, total_pages)
        start = (page - 1) * PAGE_SIZE
        visible = ordered[start:start + PAGE_SIZE]
        if sort_by != "workout":
            enrich(visible)
        warning = any(item.get("_workout_display") == "Unavailable"
                      for item in (activities if sort_by == "workout" else visible))
        if sort_by != "effective_vo2max":
            visible = [dict(item, _effective_vo2max=effective_vo2max(
                item, vo2_max_hr, VO2_CORRECTION_FACTOR)) for item in visible]
        visible = _enrich_activity_feedback(visible, api_key, refresh=refresh)
        return visible, page, total, warning


@lru_cache(maxsize=2)
def search_activity_types(api_key: str) -> list[tuple[str, str]]:
    cache_file = _token_cache_file(api_key)
    with PersonalApiAuthenticator(bearer_token_cache_file=cache_file) as authenticator:
        token = authenticator.obtain_token(api_key)

    with GarminPersonalApiClient(token.access_token) as client:
        return _build_sport_types(client.get_activity_types())
            

# Health snapshots are independent of the activity search and its filters.
HEALTH_CACHE_SIZE = 128
_health_cache: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
_health_lock = RLock()


def _obj(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _health_number(value: Any, *, allow_zero: bool = False) -> float | None:
    if isinstance(value, bool):
        return None
    number = _number(value)
    return number if number is not None and (number > 0 or allow_zero) else None


def _health_text(value: Any, suffix: str = "", decimals: int = 0) -> str:
    return "—" if value is None else f"{value:.{decimals}f}{suffix}"


def _health_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"{hours}h {minutes:02d}m"


def _health_delta(current: float | None, average: float | None, unit: str) -> str:
    if current is None or average is None:
        return "—"
    return f"{current - average:+.0f} {unit} vs 7d"


# Recovery adapter: extract typed numbers and human-readable values from independent health endpoints.
def _build_health_dashboard(raw: dict[str, Any], today: date) -> dict[str, Any]:
    heart = _obj(raw.get("heart"))
    hrv = _obj(_obj(raw.get("hrv")).get("hrvSummary")) or _obj(raw.get("hrv"))
    sleep_root = _obj(raw.get("sleep"))
    # The Personal API documents a flat DailySleepDTO; also accept the wrapper
    # returned by some Garmin clients. Do not substitute a previous night's data.
    sleep = _obj(sleep_root.get("dailySleepDTO")) or sleep_root
    summary = _obj(raw.get("summary"))
    heart, hrv, sleep, summary = (dict(record) for record in (heart, hrv, sleep, summary))
    for record in (heart, hrv, sleep, summary):
        if record.get("calendarDate") and record["calendarDate"] != today.isoformat():
            record.clear()

    rhr = _health_number(heart.get("restingHeartRate"))
    rhr_avg = _health_number(heart.get("lastSevenDaysAvgRestingHeartRate"))
    overnight = _health_number(hrv.get("lastNightAvg"))
    hrv_avg = _health_number(hrv.get("weeklyAvg"))
    baseline = _obj(hrv.get("baseline"))
    low = _health_number(baseline.get("balancedLow"))
    high = _health_number(baseline.get("balancedUpper"))
    status = hrv.get("status")
    status = status.replace("_", " ").title() if isinstance(status, str) and status not in ("NONE", "INVALID", "") else "—"
    score = _health_number(_obj(_obj(sleep.get("sleepScores")).get("overall")).get("value"), allow_zero=True)
    if score is not None and score > 100:
        score = None
    duration = _health_number(sleep.get("sleepTimeSeconds"))
    stages = []
    for label, key, css in (
        ("Deep", "deepSleepSeconds", "deep"), ("Light", "lightSleepSeconds", "light"),
        ("REM", "remSleepSeconds", "rem"), ("Awake", "awakeSleepSeconds", "awake"),
        ("Unmeasured", "unmeasurableSleepSeconds", "unknown"),
    ):
        seconds = _health_number(sleep.get(key), allow_zero=True)
        if label == "Unmeasured" and not seconds:
            continue
        stages.append({"label": label, "css": css, "seconds": seconds, "duration": _health_duration(seconds)})
    # Only show percentages when all four primary stages are present.
    stage_total = sum(s["seconds"] or 0 for s in stages)
    complete = all(s["seconds"] is not None for s in stages) and stage_total > 0
    for stage in stages:
        stage["pct"] = 100 * stage["seconds"] / stage_total if complete else None
    wake_battery = _health_number(summary.get("bodyBatteryAtWakeTime"))
    if wake_battery is not None and wake_battery > 100:
        wake_battery = None
    sleep_hr = _health_number(sleep.get("averageHeartRate"))
    respiration = _health_number(sleep.get("averageRespirationValue"))
    sleep_stress = _health_number(sleep.get("avgSleepStress"), allow_zero=True)
    if sleep_stress is None:
        sleep_stress = _health_number(sleep.get("averageSleepStress"), allow_zero=True)
    # VO2 max is often sparse: take the most recent dated running estimate.
    vo2_candidates = []
    for entry in raw.get("vo2", []) if isinstance(raw.get("vo2"), list) else []:
        running = _obj(_obj(entry).get("generic"))
        value = _health_number(running.get("vo2MaxPreciseValue"))
        if value is None:
            value = _health_number(running.get("vo2MaxValue"))
        try:
            measured = date.fromisoformat(running.get("calendarDate", ""))
        except (ValueError, TypeError):
            continue
        if value is not None and today - timedelta(days=29) <= measured <= today:
            vo2_candidates.append((measured, value))
    vo2_date, vo2_value = max(vo2_candidates) if vo2_candidates else (None, None)
    return {
        "date": today.isoformat(), "rhr": _health_text(rhr, " bpm"),
        "numbers": {"rhr": rhr, "hrv": overnight, "sleep_score": score, "sleep_duration": duration},
        "rhr_avg": _health_text(rhr_avg, " bpm"), "rhr_delta": _health_delta(rhr, rhr_avg, "bpm"),
        "hrv": _health_text(overnight, " ms"), "hrv_avg": _health_text(hrv_avg, " ms"),
        "hrv_delta": _health_delta(overnight, hrv_avg, "ms"),
        "hrv_baseline": f"{low:.0f}–{high:.0f} ms" if low is not None and high is not None and low <= high else "—",
        "hrv_status": status, "sleep_score": _health_text(score, "/100"),
        "sleep_duration": _health_duration(duration), "stages": stages, "stage_complete": complete,
        "wake_battery": _health_text(wake_battery, "/100"),
        "sleep_hr": _health_text(sleep_hr, " bpm"),
        "respiration": _health_text(respiration, " /min", 1),
        "sleep_stress": _health_text(sleep_stress, "/100", 1),
        "vo2": _health_text(vo2_value, "", 1),
        "vo2_date": vo2_date.isoformat() if vo2_date else "—",
    }


# Daily cache: reuse individual date snapshots and tolerate partial API failures.
def _get_health_snapshot(api_key: str, today: date, *, refresh: bool = False, core_only: bool = False) -> dict[str, Any]:
    cache_day = date.today()  # Expire snapshots on the local machine’s next day.
    fingerprint = sha256(api_key.encode("utf-8")).hexdigest()
    full_key = (fingerprint, cache_day, today)
    key = (*full_key, "core") if core_only else full_key
    with _health_lock:
        for old_key in list(_health_cache):
            if old_key[1] != cache_day:
                del _health_cache[old_key]
        if core_only and full_key in _health_cache and not refresh:
            return _health_cache[full_key]
        if key in _health_cache and not refresh:
            _health_cache.move_to_end(key)
            return _health_cache[key]
        raw: dict[str, Any] = {}
        failures: list[str] = []
        try:
            with PersonalApiAuthenticator(bearer_token_cache_file=_token_cache_file(api_key)) as authenticator:
                token = authenticator.obtain_token(api_key)
            with GarminPersonalApiClient(token.access_token) as client:
                # Five independent requests. Unsupported or missing metrics do not
                # block the activity search or other dashboard cards.
                calls = (
                    ("heart", "Heart rate", lambda: client.get_daily_heart_rate(today)),
                    ("hrv", "HRV", lambda: client.get_daily_hrv(today)),
                    ("sleep", "Sleep", lambda: client.get_daily_sleep(today)),
                    ("summary", "Daily summary", lambda: client.get("/usersummary-service/usersummary/daily", params={"calendarDate": today.isoformat()})),
                    ("vo2", "VO₂ max", lambda: client.get_daily_vo2_max(today - timedelta(days=29), today)),
                )
                for name, label, fetch in (calls[:3] if core_only else calls):
                    try:
                        raw[name] = fetch()
                    except Exception as exc:
                        failures.append(label)
                        app.logger.warning("Garmin health %s failed: %s", name, type(exc).__name__)
                        if getattr(exc, "status_code", None) in (401, 429):
                            failures.append("Remaining health requests skipped")
                            break
        except Exception as exc:
            failures.append("Health connection")
            app.logger.warning("Garmin health connection failed: %s", type(exc).__name__)
        dashboard = _build_health_dashboard(raw, today)
        dashboard["failures"] = failures
        dashboard["fetched_at"] = datetime.now().strftime("%H:%M")
        # Cache partial snapshots too, avoiding repeated failed API calls on
        # pagination; the explicit refresh button allows retry after syncing.
        _health_cache[key] = dashboard
        _health_cache.move_to_end(key)
        while len(_health_cache) > HEALTH_CACHE_SIZE:
            _health_cache.popitem(last=False)
        return dashboard


def _previous_day_delta(current: float | None, previous: float | None, unit: str, label: str) -> str:
    if current is None or previous is None:
        return f"— {label}"
    if unit == "seconds":
        minutes = round((current - previous) / 60)
        hours, mins = divmod(abs(minutes), 60)
        value = f"{hours}h {mins:02d}m" if hours else f"{mins}m"
        sign = "+" if minutes > 0 else "−" if minutes < 0 else ""
        return f"{sign}{value} {label}"
    difference = round(current - previous)
    return f"{difference:+d} {unit} {label}"


def get_health_dashboard(api_key: str, *, day: date | None = None, refresh: bool = False) -> dict[str, Any]:
    day = day or date.today()
    current = _get_health_snapshot(api_key, day, refresh=refresh)
    previous = _get_health_snapshot(api_key, day - timedelta(days=1), refresh=refresh)
    dashboard = dict(current)
    label = "vs yesterday" if day == date.today() else "vs previous day"
    for field, unit in (("rhr", "bpm"), ("hrv", "ms"), ("sleep_score", "pts"), ("sleep_duration", "seconds")):
        dashboard[field + "_previous_delta"] = _previous_day_delta(
            current["numbers"][field], previous["numbers"][field], unit, label)
    dashboard["previous_numbers"] = dict(previous["numbers"])
    dashboard["previous_vo2"] = previous["vo2"]
    dashboard["previous_failures"] = previous["failures"]
    return dashboard


# Weekly training summaries use a separate daily, per-account cache. They do
# not need workout names or any per-activity detail requests.
WEEKLY_CACHE_SIZE = 6
_weekly_cache: OrderedDict[tuple[str, date, str, str], dict[str, Any]] = OrderedDict()
_weekly_lock = RLock()
AEROBIC_CATEGORIES = (("running", "Running"), ("stairs", "Stair climbing"), ("elliptical", "Elliptical"))


def _training_category(item: dict[str, Any], running_types: set[str]) -> tuple[str, str]:
    raw = item.get("activityType")
    key = str(raw.get("typeKey") if isinstance(raw, dict) else raw or "").strip().lower()
    if key in running_types or key.endswith("_running"):
        return "running", key
    if key in {"stair_climbing", "step_climbing", "stair_stepper", "stair_machine"}:
        return "stairs", key
    if key == "elliptical":
        return "elliptical", key
    if key in {"strength_training", "strength"}:
        return "strength", key
    return "", key


def _running_type_keys(sport_types: list[tuple[str, str]]) -> set[str]:
    # Use Garmin's taxonomy, including descendants of running subtypes.
    keys = {"running", "trail_running", "treadmill_running", "track_running", "indoor_running",
            "virtual_running", "ultra_run", "ultra_running", "obstacle_run", "street_running"}
    edges = [value.partition("/") for value, _ in sport_types if "/" in value]
    while True:
        expanded = keys | {child for parent, _, child in edges if parent in keys}
        if expanded == keys:
            return keys
        keys = expanded


def _training_totals() -> dict[str, Any]:
    return {"seconds": 0.0, "metres": 0.0, "gain": 0.0, "loss": 0.0, "count": 0,
            "missing_duration": 0, "missing_distance": 0, "missing_gain": 0, "missing_loss": 0}


def _add_training_totals(totals: dict[str, Any], item: dict[str, Any]) -> None:
    totals["count"] += 1
    for source, target, missing in (("duration", "seconds", "missing_duration"),
                                     ("distance", "metres", "missing_distance"),
                                     ("elevationGain", "gain", "missing_gain"),
                                     ("elevationLoss", "loss", "missing_loss")):
        value = _number(item.get(source))
        if value is None:
            totals[missing] += 1
        else:
            totals[target] += value


def _training_duration(seconds: float) -> str:
    minutes = int(seconds / 60 + .5)
    return f"{minutes // 60}h {minutes % 60:02d}m"


def _weekly_axis(maximum: float) -> dict[str, Any]:
    """Round chart limits to readable ticks; values are hours or kilometres."""
    if maximum <= 0:
        maximum = 1.0
    raw_step = maximum / 4
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = next(v * magnitude for v in (1, 2, 2.5, 5, 10)
                if v * magnitude >= raw_step)
    count = max(1, math.ceil(maximum / step - 1e-10))
    limit = count * step
    return {"max": limit, "ticks": [
        {"pct": i * 100 / count, "label": f"{i * step:g}"}
        for i in range(count + 1)]}


# Weekly aggregation: deterministic Monday-to-Sunday totals and chart data, with no model inference.
def _build_weekly_training(activities: list[dict[str, Any]], start: date, end: date,
                           sport_types: list[tuple[str, str]]) -> dict[str, Any]:
    running_types = _running_type_keys(sport_types)
    weeks: dict[date, dict[str, Any]] = {}
    monday = start - timedelta(days=start.weekday())
    while monday <= end:
        sunday = monday + timedelta(days=6)
        iso = monday.isocalendar()
        weeks[monday] = {"label": f"{iso.year} W{iso.week:02d}", "start": monday,
                         "end": sunday, "partial": monday < start or sunday > end,
                         "aerobic": _training_totals(), "strength": _training_totals(),
                         "sports": {key: _training_totals() for key, _ in AEROBIC_CATEGORIES},
                         "running_types": {}}
        monday += timedelta(days=7)
    skipped_date = 0
    excluded = 0
    for item in activities:
        category, subtype = _training_category(item, running_types)
        try:
            day = date.fromisoformat(str(item.get("startTimeLocal") or item.get("startTimeGMT") or "")[:10])
        except ValueError:
            skipped_date += 1
            continue
        if not start <= day <= end:
            continue
        if not category:
            excluded += 1
            continue
        week = weeks[day - timedelta(days=day.weekday())]
        if category == "strength":
            _add_training_totals(week["strength"], item)
        else:
            _add_training_totals(week["aerobic"], item)
            _add_training_totals(week["sports"][category], item)
            if category == "running":
                _add_training_totals(week["running_types"].setdefault(subtype, _training_totals()), item)
    rows = list(weeks.values())
    max_aerobic = max((w["aerobic"]["seconds"] for w in rows), default=0)
    max_distance = max((w["aerobic"]["metres"] for w in rows), default=0)
    max_strength = max((w["strength"]["seconds"] for w in rows), default=0)
    axes = {"duration": _weekly_axis(max_aerobic / 3600),
            "distance": _weekly_axis(max_distance / 1000),
            "strength": _weekly_axis(max_strength / 3600)}
    range_totals: dict[str, dict[str, Any]] = {}
    for week in rows:
        for key, totals in list(week["running_types"].items()) + [
                (k, v) for k, v in week["sports"].items() if k != "running"]:
            if totals["count"]:
                combined = range_totals.setdefault(key, _training_totals())
                for field in combined:
                    combined[field] += totals[field]
        week["duration_label"] = _training_duration(week["aerobic"]["seconds"])
        week["distance_label"] = f'{week["aerobic"]["metres"] / 1000:.1f} km'
        week["strength_label"] = _training_duration(week["strength"]["seconds"])
        week["strength_pct"] = 100 * week["strength"]["seconds"] / (axes["strength"]["max"] * 3600)
        week["duration_pct"] = 100 * week["aerobic"]["seconds"] / (axes["duration"]["max"] * 3600)
        week["distance_pct"] = 100 * week["aerobic"]["metres"] / (axes["distance"]["max"] * 1000)
        week["segments"] = []
        for key, label in AEROBIC_CATEGORIES:
            totals = week["sports"][key]
            week["segments"].append({"key": key, "label": label, **totals,
                "duration_label": _training_duration(totals["seconds"]),
                "distance_label": f'{totals["metres"] / 1000:.1f} km',
                "duration_pct": 100 * totals["seconds"] / (axes["duration"]["max"] * 3600),
                "distance_pct": 100 * totals["metres"] / (axes["distance"]["max"] * 1000)})
        week["running_breakdown"] = [
            {"label": _type_name(key), **totals,
             "duration_label": _training_duration(totals["seconds"]),
             "distance_label": f'{totals["metres"] / 1000:.1f} km'}
            for key, totals in sorted(week["running_types"].items())]
    breakdown = [
        {"label": dict(AEROBIC_CATEGORIES).get(key, _type_name(key)), **totals,
         "duration_label": _training_duration(totals["seconds"]),
         "distance_label": f'{totals["metres"] / 1000:.1f} km'}
        for key, totals in sorted(range_totals.items(), key=lambda entry: (entry[0] in {"stairs", "elliptical"}, -entry[1]["seconds"], entry[0]))]
    aerobic_count = sum(w["aerobic"]["count"] for w in rows)
    elevation_totals = {}
    for field in ("gain", "loss"):
        missing = sum(w["aerobic"]["missing_" + field] for w in rows)
        metres = sum(w["aerobic"][field] for w in rows)
        elevation_totals["total_" + field] = "—" if aerobic_count and missing == aerobic_count else f"{metres:,.0f} m"
        elevation_totals["missing_" + field] = missing
    return {"weeks": rows, "axes": axes, "breakdown": breakdown, **elevation_totals,
            "excluded": excluded, "skipped_date": skipped_date,
            "max_aerobic": _training_duration(max_aerobic),
            "max_distance": f"{max_distance / 1000:.1f} km",
            "max_strength": _training_duration(max_strength),
            "total_aerobic": _training_duration(sum(w["aerobic"]["seconds"] for w in rows)),
            "total_distance": f'{sum(w["aerobic"]["metres"] for w in rows) / 1000:.1f} km',
            "total_strength": _training_duration(sum(w["strength"]["seconds"] for w in rows)),
            "strength_count": sum(w["strength"]["count"] for w in rows),
            "aerobic_count": sum(w["aerobic"]["count"] for w in rows),
            "missing_duration": sum(w["aerobic"]["missing_duration"] + w["strength"]["missing_duration"] for w in rows),
            "missing_distance": sum(w["aerobic"]["missing_distance"] for w in rows)}


def get_weekly_training(api_key: str, start: date, end: date,
                        sport_types: list[tuple[str, str]], *, refresh: bool = False) -> dict[str, Any]:
    today = date.today()
    key = (sha256(api_key.encode("utf-8")).hexdigest(), today, start.isoformat(), end.isoformat())
    with _weekly_lock:
        for old in list(_weekly_cache):
            if old[1] != today:
                del _weekly_cache[old]
        if key in _weekly_cache and not refresh:
            _weekly_cache.move_to_end(key)
            return _weekly_cache[key]
        with PersonalApiAuthenticator(bearer_token_cache_file=_token_cache_file(api_key)) as authenticator:
            token = authenticator.obtain_token(api_key)
        with GarminPersonalApiClient(token.access_token) as client:
            activities = _fetch_all_activities(client, start_date=start.isoformat(), end_date=end.isoformat(),
                                               activity_type="", api_sort=None, direction="desc")
        dashboard = _build_weekly_training(activities, start, end, sport_types)
        dashboard["fetched_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        _weekly_cache[key] = dashboard
        _weekly_cache.move_to_end(key)
        while len(_weekly_cache) > WEEKLY_CACHE_SIZE:
            _weekly_cache.popitem(last=False)
        return dashboard



CALENDAR_TZ = ZoneInfo('Europe/Zurich')
CALENDAR_TTL = 15 * 60
CALENDAR_MAX_BYTES = 20 * 1024 * 1024
_calendar_cache: dict[str, tuple[float, Any]] = {}
_calendar_lock = RLock()


# Calendar integration: fetch read-only iCalendar feeds and expand recurring events locally.
# Calendar integration: load private subscription URLs
# from environment variables or external configuration files.
def _calendar_sources() -> list[tuple[str, str, str]]:
    return [
        (
            'google',
            'Google Calendar',
            load_api_key(
                'GOOGLE_ICAL_URL',
                'google-calendar-ical-url'
            )
        ),
        (
            'garmin',
            'Garmin Calendar',
            load_api_key(
                f'GARMIN_{ACCOUNT}_ICAL_URL',
                f'garmin-calendar-ical-url-{ACCOUNT.lower()}'
            ) or load_api_key(
                'GARMIN_ICAL_URL',
                'garmin-calendar-ical-url'
            )
        ),
    ]


def _load_calendar_feed(url: str, refresh: bool = False) -> Any:
    from icalendar import Calendar
    from urllib.request import Request, urlopen
    from urllib.parse import urlsplit
    from time import monotonic
    if url.startswith('webcal://'):
        url = 'https://' + url[len('webcal://'):]
    if urlsplit(url).scheme != 'https':
        raise ValueError('Calendar feeds must use HTTPS')
    key = sha256(url.encode()).hexdigest()
    with _calendar_lock:
        cached = _calendar_cache.get(key)
        if cached and not refresh and monotonic() - cached[0] < CALENDAR_TTL:
            return cached[1]
        req = Request(url, headers={'Accept': 'text/calendar, */*;q=0.1', 'User-Agent': 'LocalTrainingCalendar/1.0'})
        with urlopen(req, timeout=12) as response:
            if urlsplit(response.geturl()).scheme != 'https':
                raise ValueError('Insecure calendar redirect')
            payload = response.read(CALENDAR_MAX_BYTES + 1)
        if len(payload) > CALENDAR_MAX_BYTES:
            raise ValueError('Calendar feed exceeds size limit')
        if not payload.lstrip(b'\xef\xbb\xbf\r\n ').startswith(b'BEGIN:VCALENDAR'):
            raise ValueError('Response is not an iCalendar feed')
        calendar = Calendar.from_ical(payload)
        if len(_calendar_cache) >= 16:
            _calendar_cache.clear()
        _calendar_cache[key] = (monotonic(), calendar)
        return calendar


def _calendar_local(value: datetime | date) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=CALENDAR_TZ) if value.tzinfo is None else value.astimezone(CALENDAR_TZ)
    return datetime.combine(value, datetime.min.time(), CALENDAR_TZ)


def _calendar_week(value: str, today: date) -> date:
    try:
        chosen = date.fromisoformat(value)
    except (ValueError, TypeError):
        chosen = today
    chosen = max(date(1900, 1, 8), min(chosen, date(9998, 12, 20)))
    return chosen - timedelta(days=chosen.weekday())


def _calendar_occurrences(calendar: Any, monday: date, source: str) -> list[dict[str, Any]]:
    import recurring_ical_events
    # Expand recurring meetings, including exceptions; pad the query for floating
    # times and time-zone boundaries, then clip precisely to our local week.
    start_week = _calendar_local(monday)
    end_week = _calendar_local(monday + timedelta(days=7))
    components = recurring_ical_events.of(calendar).between(monday - timedelta(days=1), monday + timedelta(days=8))
    rows = []
    for event in components:
        if str(event.get('STATUS', '')).upper() == 'CANCELLED' or 'DTSTART' not in event:
            continue
        start_raw = event.decoded('DTSTART')
        all_day = isinstance(start_raw, date) and not isinstance(start_raw, datetime)
        start = _calendar_local(start_raw)
        if 'DTEND' in event:
            end = _calendar_local(event.decoded('DTEND'))
        elif 'DURATION' in event:
            end = start + event.decoded('DURATION')
        else:
            end = start + timedelta(days=1) if all_day else start
        if end < start:
            end = start
        if start >= end_week or end < start_week or (end == start_week and end != start):
            continue
        title = str(event.get('SUMMARY') or 'Untitled event')
        location = str(event.get('LOCATION') or '')
        description = str(event.get('DESCRIPTION') or '')[:4000]
        for offset in range(7):
            day = monday + timedelta(days=offset)
            a = _calendar_local(day)
            b = _calendar_local(day + timedelta(days=1))
            if not ((start < b and end > a) or (start == end and a <= start < b)):
                continue
            if all_day:
                time_text = 'All day'
            else:
                left = '00:00' if start < a else start.strftime('%H:%M')
                right = '24:00' if end >= b else end.strftime('%H:%M')
                time_text = left if start == end else f'{left}–{right}'
            rows.append(dict(day=day, source=source, title=title, location=location, description=description,
                             time=time_text, all_day=all_day, sort_time=max(start, a),
                             continues_before=start < a, continues_after=end > b,
                             transparent=str(event.get('TRANSP', 'OPAQUE')).upper() == 'TRANSPARENT'))
    return rows


def get_calendar_week(monday: date, enabled: set[str], *, refresh: bool = False) -> dict[str, Any]:
    rows, errors = [], []
    if enabled:
        for source, label, url in _calendar_sources():
            if source not in enabled:
                continue
            try:
                calendar = _load_calendar_feed(url, refresh)
                rows.extend(_calendar_occurrences(calendar, monday, source))
            except ImportError:
                errors.append('Install calendar support: python -m pip install icalendar recurring-ical-events')
                break
            except Exception as exc:
                # Never log the URL, as it may contain a private subscription key.
                app.logger.warning('%s calendar retrieval failed: %s', label, type(exc).__name__)
                hint = (' Check that it is public, or configure its secret iCal address.' if source == 'google'
                        else ' Check the Garmin calendar export link.')
                errors.append(f'{label} could not be loaded.' + hint)
    days = []
    today = datetime.now(CALENDAR_TZ).date()
    for offset in range(7):
        day = monday + timedelta(days=offset)
        events = sorted((row for row in rows if row['day'] == day),
                        key=lambda r: (not r['all_day'], r['sort_time'], r['title'].casefold()))
        days.append(dict(day=day, label=day.strftime('%a %d %b'), today=day == today, events=events))
    return dict(days=days, errors=errors, label=f'{monday:%d %b %Y} – {monday+timedelta(days=6):%d %b %Y}',
                week=monday.isocalendar().week)


# View: HTML, Jinja template placeholders, CSS, and browser JavaScript are embedded for this POC.
TEMPLATE = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Garmin Activity Search</title>
  <style>
    :root { color-scheme: light dark; font-family: system-ui, sans-serif; }
    body { margin: 0; background: #f3f6f8; color: #17212b; }
    main { width: min(1180px, calc(100% - 32px)); margin: 36px auto; }
    h1 { margin-bottom: 4px; }
    .muted { color: #5f6b76; margin-top: 0; }
    form, .table-wrap, .notice { background: white; border: 1px solid #dce3e8; border-radius: 12px; }
    form { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 14px; padding: 18px; margin: 22px 0; }
    label { display: grid; gap: 6px; font-weight: 600; font-size: .9rem; }
    input, select, button { min-height: 42px; border-radius: 8px; border: 1px solid #b9c5ce; padding: 0 11px; font: inherit; }
    button { align-self: end; background: #087f5b; color: white; border: 0; font-weight: 700; cursor: pointer; }
    .apply-filters { background: #53606b; }
    form input, form select { min-width: 0; }
    .notice { padding: 12px 16px; margin-bottom: 16px; }
    .error { border-color: #e0a4a4; background: #fff5f5; color: #8f1d1d; }
    .table-wrap { overflow-x: auto; }
    /* Activity grid only: keep long names readable and make the scroll area
       independently navigable without affecting calendar or recovery tables. */
    .activity-grid-scroll { overflow: auto; max-height: min(72vh, 820px); max-width: 100%; scrollbar-width: auto; }
    .activity-grid-scroll table { width: max-content; min-width: 100%; border-collapse: separate; border-spacing: 0; }
    .activity-grid-scroll th, .activity-grid-scroll td { padding: 9px 11px; }
    .activity-grid-scroll th { position: sticky; top: 0; z-index: 1; background: #fff; }
    .activity-grid-scroll .activity-name, .activity-grid-scroll .activity-workout { white-space: normal; max-width: 230px; overflow-wrap: anywhere; }
    .activity-grid-scroll:focus-visible, .activity-grid-top:focus-visible { outline: 2px solid #087f5b; outline-offset: 2px; }
    .activity-grid-top { overflow-x: auto; overflow-y: hidden; margin: 0 0 5px; height: 18px; }
    .activity-grid-top > div { height: 1px; }
    .activity-grid-controls { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 5px; }
    .activity-grid-controls[hidden], .activity-grid-top[hidden] { display: none; }
    .activity-grid-controls button { min-height: 30px; padding: 2px 12px; font-size: .85rem; background: #53606b; }
    .activity-grid-controls button:disabled { opacity: .35; cursor: default; }
    .activity-grid-controls span { font-size: .8rem; }
    @media (prefers-color-scheme: dark) {
      .activity-grid-scroll th { background: #18222c; }
      .activity-grid-scroll:focus-visible, .activity-grid-top:focus-visible { outline-color: #5ee0ad; }
    }
    table { width: 100%; border-collapse: collapse; }
    th, td { padding: 12px 14px; border-bottom: 1px solid #e8edf0; text-align: left; white-space: nowrap; }
    .terrain-cell { text-align: center; }
    .workout-link { color: inherit; text-decoration: underline dotted; text-underline-offset: 3px; }
    .workout-link:hover { text-decoration-style: solid; }
    .terrain-icon { width: 23px; height: 23px; vertical-align: middle; color: #087f5b; }
    .terrain-epic { color: #b45309; }
    th { font-size: .82rem; text-transform: uppercase; letter-spacing: .04em; color: #53606b; }
    th.sortable a {
      min-height: 0;
      padding: 0;
      border: 0;
      border-radius: 0;
      background: transparent;
      color: inherit;
      font: inherit;
      font-weight: inherit;
      text-transform: inherit;
      letter-spacing: inherit;
      cursor: pointer;
      user-select: none;
      text-decoration: none;
    }
    th.sortable a:hover { text-decoration: underline; }
    th.sortable a::after { content: " ↕"; opacity: .35; }
    th.sortable[aria-sort="ascending"] a::after { content: " ▲"; opacity: 1; }
    th.sortable[aria-sort="descending"] a::after { content: " ▼"; opacity: 1; }
    .empty { text-align: center; padding: 50px 16px; color: #6b7780; }
    nav { display: flex; justify-content: space-between; align-items: center; margin-top: 14px; }
    nav .page-select { display: inline-flex; align-items: center; gap: 8px; }
    nav a { color: #087f5b; font-weight: 700; text-decoration: none; }
    @media (max-width: 980px) { form { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    @media (max-width: 600px) { form { grid-template-columns: 1fr; } }
    @media (prefers-color-scheme: dark) {
      body { background: #111820; color: #e7edf2; }
      form, .table-wrap, .notice { background: #18222c; border-color: #35424d; }
      .muted, .empty, th { color: #a9b5bf; }
      input, select { background: #111820; border-color: #53616d; color: #e7edf2; }
      th, td { border-color: #303b45; }
      .error { background: #381d21; color: #ffb8b8; }
    }
    @media (prefers-color-scheme: dark) {
      .terrain-icon { color: #5ee0ad; }
      .terrain-epic { color: #fbbf24; }
    }
    .health-panel { background: white; border: 1px solid #dce3e8; border-radius: 12px; padding: 14px 16px; margin: 18px 0; }
    .health-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 6px 14px; margin-bottom: 12px; }
    .health-head h2 { margin: 0; font-size: 1rem; }
    .health-date-nav { display: flex; align-items: center; gap: 10px; }
    .health-date-nav a, .health-date-nav > span { display: inline-flex; align-items: center; justify-content: center; width: 32px; height: 32px; border: 1px solid currentColor; border-radius: 6px; color: inherit; text-decoration: none; font-size: 1.15rem; }
    .health-date-nav a:hover { color: #087f5b; }
    .health-date-nav > span { opacity: .35; }
    .recovery-speaker { display: inline-flex; align-items: center; justify-content: center; align-self: center; min-height: 32px; width: 34px; padding: 0; background: transparent; color: #087f5b; border: 1px solid currentColor; border-radius: 6px; }
    .recovery-speaker:disabled { opacity: .55; cursor: wait; }
    .killian-button { display:inline-flex; align-items:center; gap:6px; align-self:center; min-height:32px; padding:0 9px; border:1px solid currentColor; border-radius:6px; background:transparent; color:#7052b5; font-size:.82rem; cursor:pointer; }
    .killian-settings { margin:8px 0 12px; padding:12px; border:1px solid rgba(112,82,181,.35); border-radius:9px; }
    .killian-settings[hidden] { display:none !important; }
    .killian-settings-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(155px,1fr)); gap:10px; }
    .killian-settings label { display:grid; gap:4px; }
    .killian-settings select { width:100%; min-width:0; }
    .killian-button:disabled { opacity:.55; cursor:wait; }
    .race-panels { margin: 10px 0 16px; display:grid; gap:7px; }
    .race-toolbar { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; font-size:.78rem; }
    .race-toolbar a { color:inherit; text-decoration:underline; }
    .race-panel { border:1px solid rgba(128,128,128,.3); border-radius:9px; padding:8px 12px; }
    .race-panel > summary { cursor:pointer; font-weight:600; font-size:.88rem; }
    .race-scroll { overflow-x:auto; margin-top:8px; }
    .race-panel table { font-size:.8rem; }
    .race-panel td, .race-panel th { padding:7px 9px; }
    .race-notes { white-space:pre-wrap; overflow-wrap:anywhere; min-width:160px; max-width:420px; }
    .race-small { font-size:.76rem; opacity:.8; margin:6px 0; }
    .killian-panel { margin:0 0 12px; padding:12px 14px; border:1px solid rgba(112,82,181,.35); border-radius:9px; font-size:.85rem; }
    .killian-status { display:flex; align-items:center; gap:8px; }
    .killian-text { white-space:pre-wrap; line-height:1.65; overflow-wrap:anywhere; margin:10px 0 0; }
    .killian-meta { opacity:.75; margin:7px 0 0; font-size:.75rem; }
    .killian-warnings { margin:8px 0 0; font-size:.78rem; }
    .killian-actions { display:flex; align-items:center; flex-wrap:wrap; gap:8px; margin-top:10px; }
    .killian-audio-status { display:flex; align-items:center; gap:8px; font-size:.78rem; }
    #killian-player { width:min(100%, 420px); height:36px; margin-top:8px; }
    .killian-ask { margin:0 0 12px; padding:12px 14px; border:1px solid rgba(112,82,181,.35); border-radius:9px; font-size:.85rem; }
    .killian-ask summary { cursor:pointer; font-weight:600; }
    .killian-ask label { display:block; margin:10px 0 4px; }
    .killian-ask textarea { box-sizing:border-box; width:100%; padding:9px; border:1px solid #8393a2; border-radius:6px; background:transparent; color:inherit; font:inherit; line-height:1.5; resize:vertical; }
    .killian-ask .ask-options { display:flex; flex-wrap:wrap; gap:12px; }
    .killian-ask .ask-options label { display:flex; align-items:center; gap:6px; }
    .killian-panel [hidden] { display:none !important; }
    @media (prefers-color-scheme:dark) { .killian-button { color:#c1a5ff; } }
    @media (max-width:600px) { .health-date-nav { flex-wrap:wrap; } }
    .recovery-audio { margin: 0 0 12px; padding: 10px 12px; border: 1px solid currentColor; border-color: rgba(128,128,128,.28); border-radius: 9px; font-size: .82rem; }
    .recovery-audio-status { display: flex; align-items: center; gap: 8px; min-height: 20px; }
    .recovery-spinner { width: 15px; height: 15px; flex: 0 0 15px; box-sizing: border-box; border: 2px solid currentColor; border-right-color: transparent; border-radius: 50%; animation: recovery-spin .8s linear infinite; }
    @keyframes recovery-spin { to { transform: rotate(360deg); } }
    @media (prefers-reduced-motion: reduce) { .recovery-spinner { animation: none; } }
    .recovery-audio-content { display: grid; grid-template-columns: minmax(0, 300px) minmax(0, 1fr); gap: 12px; align-items: center; margin-top: 8px; }
    .recovery-audio audio { display: block; width: 100%; height: 36px; }
    .recovery-transcript { margin: 0; line-height: 1.55; overflow-wrap: anywhere; }
    .recovery-audio [hidden] { display: none !important; }
    @media (max-width: 700px) { .recovery-audio-content { grid-template-columns: 1fr; gap: 8px; } }
    @media (prefers-color-scheme: dark) { .recovery-speaker { color: #5ee0ad; } }
    .health-day-delta { margin: 0 0 4px; font-size: .79rem; font-weight: 600; font-variant-numeric: tabular-nums; }
    .health-meta, .health-sub, .health-note { color: #5f6b76; font-size: .78rem; }
    .health-meta a { color: #087f5b; margin-left: 8px; }
    .health-grid { display: grid; grid-template-columns: 1fr 1fr 2fr 1fr; gap: 10px; }
    .health-card { border: 1px solid #e0e6eb; border-radius: 9px; padding: 10px 12px; min-width: 0; }
    .health-label { color: #53606b; font-size: .76rem; font-weight: 650; }
    .health-value { font-size: 1.42rem; font-weight: 700; font-variant-numeric: tabular-nums; margin: 3px 0; }
    .health-sub { margin-top: 4px; line-height: 1.45; }
    .health-sleep-top { display: flex; gap: 24px; flex-wrap: wrap; }
    .sleep-bar { display: flex; overflow: hidden; height: 9px; border-radius: 5px; margin: 9px 0 6px; background: #e8edf0; }
    .stage-deep { background: #5355a7; } .stage-light { background: #60a5df; } .stage-rem { background: #a66ec1; } .stage-awake { background: #e5a04b; } .stage-unknown { background: #9ba4af; }
    .sleep-legend { display: flex; flex-wrap: wrap; gap: 3px 11px; font-size: .73rem; }
    .sleep-legend span { white-space: nowrap; }
    .sleep-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }
    .health-extra { display: flex; flex-wrap: wrap; gap: 6px 22px; margin-top: 10px; font-size: .8rem; }
    .health-note { margin-top: 8px; }
    @media (max-width: 980px) { .health-grid { grid-template-columns: 1fr 1fr; } }
    @media (max-width: 520px) { .health-grid { grid-template-columns: 1fr; } }
    @media (prefers-color-scheme: dark) {
      .health-panel { background: #18222c; border-color: #35424d; }
      .health-card { border-color: #35424d; }
      .health-label, .health-meta, .health-sub, .health-note { color: #a9b5bf; }
      .health-meta a { color: #5ee0ad; }
    }
    .view-tabs { display: flex; justify-content: flex-start; gap: 6px; border-bottom: 1px solid #dce3e8; margin: 22px 0 0; }
    .view-tabs a { padding: 10px 16px; border: 1px solid transparent; border-radius: 8px 8px 0 0; margin-bottom: -1px; color: inherit; }
    .view-tabs a[aria-current="page"] { border-color: #dce3e8; border-bottom-color: white; background: white; color: #087f5b; }
    .weekly-panel { background: white; border: 1px solid #dce3e8; border-radius: 12px; padding: 16px; }
    .weekly-summary { display: flex; flex-wrap: wrap; gap: 12px 30px; margin: 0 0 16px; }
    .weekly-summary strong { display: block; font-size: 1.35rem; font-variant-numeric: tabular-nums; }
    .weekly-summary span { color: #5f6b76; font-size: .8rem; }
    .weekly-legend { display: flex; flex-wrap: wrap; gap: 8px 18px; font-size: .8rem; margin: 12px 0; }
    .weekly-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; }
    .wk-running { background: #16846b; } .wk-stairs { background: #d49a3c; } .wk-elliptical { background: #508ac5; } .wk-strength { background: #9b79bc; }
    .weekly-scroll { overflow-x: auto; padding-bottom: 8px; }
    .weekly-charts { min-width: 100%; }
    .wk-chart { --wk-grid: #dce3e8; --wk-muted: #5f6b76; --wk-bg: #fff; margin: 14px 0 25px; }
    .wk-chart h3 { position: sticky; left: 0; width: max-content; font-size: .94rem; margin: 0 0 25px; }
    .wk-chart-layout { display: grid; grid-template-columns: 45px minmax(0, 1fr); }
    .wk-y-axis { position: sticky; left: 0; z-index: 4; background: var(--wk-bg); height: 170px; font-size: .72rem; color: var(--wk-muted); }
    .wk-y-axis span { position: absolute; right: 9px; transform: translateY(50%); white-space: nowrap; }
    .wk-plot { position: relative; }
    .wk-grid-lines { position: absolute; inset: 0 0 auto; height: 170px; pointer-events: none; }
    .wk-grid-lines span { position: absolute; left: 0; right: 0; border-top: 1px solid var(--wk-grid); }
    .wk-columns { position: relative; display: grid; grid-template-columns: repeat(var(--weeks), minmax(0, 1fr)); }
    .wk-column { min-width: 0; text-align: center; }
    .wk-track { position: relative; height: 170px; display: flex; flex-direction: column-reverse; align-items: center; }
    .wk-track button { min-height: 0; border: 0; border-radius: 0; padding: 0; margin: 0; align-self: center; width: 68%; max-width: 48px; flex-shrink: 0; cursor: pointer; }
    .wk-track button:hover, .wk-track button[aria-expanded="true"] { filter: brightness(1.12); outline: 2px solid currentColor; outline-offset: -2px; z-index: 2; }
    .wk-track button:focus-visible, .wk-week-button:focus-visible { outline: 2px solid #508ac5; outline-offset: 2px; z-index: 3; }
    .wk-track .wk-total { position: absolute; color: inherit; background: transparent; font-size: .69rem; line-height: 17px; height: 17px; width: 100%; max-width: none; font-weight: 600; white-space: nowrap; z-index: 1; }
    .wk-track .wk-total:hover, .wk-track .wk-total[aria-expanded="true"] { filter: none; outline: none; text-decoration: underline; }
    .wk-distance { background: #16846b; }
    .wk-foot { font-size: .69rem; color: var(--wk-muted, #5f6b76); white-space: nowrap; display: block; margin-top: 2px; }
    .wk-week-button { min-height: 0; border: 0; padding: 5px 0 0; background: transparent; color: inherit; font-size: .72rem; font-weight: 600; border-radius: 2px; width: 100%; }
    .wk-week-button:hover { text-decoration: underline; }
    .wk-range-summary { border-top: 1px solid #dce3e8; padding-top: 12px; }
    .wk-range-summary h3 { font-size: .94rem; margin: 0 0 6px; }
    .wk-range-summary table { font-size: .82rem; }
    .wk-range-summary th, .wk-range-summary td { padding: 7px 9px; text-align: right; }
    .wk-range-summary th:first-child, .wk-range-summary td:first-child { text-align: left; }
    .wk-range-summary .wk-sum { font-weight: 700; }
    .wk-tooltip { position: fixed; z-index: 1000; max-width: min(310px, calc(100vw - 24px)); width: max-content; box-sizing: border-box; white-space: pre-line; padding: 10px 13px; background: #17212b; color: #fff; border: 1px solid #53606b; border-radius: 8px; box-shadow: 0 4px 18px #0003; font-size: .8rem; line-height: 1.5; pointer-events: none; overflow-wrap: anywhere; }
    .wk-tooltip[hidden] { display: none; }
    .wk-note { color: #5f6b76; font-size: .78rem; line-height: 1.5; margin: 12px 0 0; }
    @media (prefers-color-scheme: dark) {
      .view-tabs { border-color: #35424d; }
      .view-tabs a[aria-current="page"] { border-color: #35424d; border-bottom-color: #18222c; background: #18222c; color: #5ee0ad; }
      .weekly-panel { background: #18222c; border-color: #35424d; }
      .weekly-summary span, .wk-note { color: #a9b5bf; }
      .wk-chart { --wk-grid: #35424d; --wk-muted: #a9b5bf; --wk-bg: #18222c; }
      .wk-range-summary { border-color: #35424d; }
      .wk-tooltip { background: #edf2f6; color: #17212b; }
    }
    .calendar-panel { --cal-border:#dce3e8; --cal-bg:white; --cal-muted:#53606b; margin:20px 0; padding:18px; border:1px solid var(--cal-border); border-radius:12px; background:var(--cal-bg); }
    .calendar-toolbar { display:flex; align-items:center; justify-content:center; gap:12px; flex-wrap:wrap; }
    .calendar-heading { text-align:center; }
    .calendar-heading h2 { margin:0; font-size:1.1rem; }
    .calendar-heading span { font-size:.75rem; color:var(--cal-muted); }
    .calendar-nav { color:inherit; text-decoration:none; border:1px solid var(--cal-border); padding:7px 12px; border-radius:8px; font-weight:700; }
    .calendar-nav:hover { color:#087f5b; }
    .calendar-today { font-size:.8rem; }
    .calendar-controls { display:flex; align-items:center; flex-wrap:wrap; gap:12px; margin:14px 0; padding:0; border:0; background:transparent; }
    .calendar-controls label { display:flex; align-items:center; gap:7px; cursor:pointer; }
    .calendar-controls input[type=checkbox] { width:16px; height:16px; min-height:0; padding:0; accent-color:#087f5b; }
    .calendar-controls button { margin-left:auto; min-height:34px; font-size:.8rem; }
    .calendar-dot { width:10px; height:10px; display:inline-block; border-radius:50%; }
    .calendar-dot.google { background:#427bc8; } .calendar-dot.garmin { background:#16846b; }
    .calendar-scroll { overflow-x:auto; border:1px solid var(--cal-border); border-radius:8px; }
    .calendar-grid { display:grid; grid-template-columns:repeat(7,minmax(135px,1fr)); min-width:945px; }
    .calendar-day { min-height:245px; min-width:0; padding:7px; border-right:1px solid var(--cal-border); }
    .calendar-day:last-child { border-right:0; }
    .calendar-day h3 { font-size:.84rem; margin:0 0 8px; padding:5px 2px 8px; border-bottom:1px solid var(--cal-border); }
    .calendar-day h3 small { display:block; font-size:.7rem; color:#087f5b; }
    .calendar-current-day { background:rgba(8,127,91,.06); }
    .calendar-event { --event-color:#427bc8; --event-bg:rgba(66,123,200,.12); margin:0 0 6px; border-left:3px solid var(--event-color); background:var(--event-bg); border-radius:5px; overflow-wrap:anywhere; font-size:.8rem; }
    .calendar-event.garmin { --event-color:#16846b; --event-bg:rgba(22,132,107,.13); }
    .calendar-event summary { padding:7px; cursor:pointer; list-style:none; }
    .calendar-event summary::-webkit-details-marker { display:none; }
    .calendar-event-time { display:block; font-size:.7rem; color:var(--cal-muted); margin-bottom:2px; }
    .calendar-details { border-top:1px solid var(--cal-border); padding:7px; font-size:.74rem; white-space:pre-wrap; }
    .calendar-details p { margin:4px 0; } .calendar-empty { text-align:center; color:var(--cal-muted); font-size:.8rem; padding:10px; }
    @media (prefers-color-scheme:dark) { .calendar-panel { --cal-border:#35424d; --cal-bg:#18222c; --cal-muted:#a9b5bf; } .calendar-day h3 small { color:#5ee0ad; } }
    @media (max-width:600px) { .view-tabs { flex-wrap:wrap; } .calendar-panel { padding:10px; } .calendar-controls button { margin-left:0; } }
    #killian-console { position:fixed; bottom:0; right:16px; width:min(620px, calc(100vw - 32px)); z-index:1000; color:#dce7e6; background:#111b22; border:1px solid #42535f; border-radius:10px 10px 0 0; box-shadow:0 4px 24px #0004; font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; }
    #killian-console[hidden], #killian-console-body[hidden] { display:none !important; }
    #killian-console-toggle { width:100%; min-height:36px; padding:6px 12px; border:0; background:#22313c; border-radius:9px 9px 0 0; display:flex; align-items:center; justify-content:space-between; color:#eff6f6; font:inherit; cursor:pointer; }
    #killian-console-body { max-height: min(40vh,340px); overflow:auto; padding:10px; }
    #killian-console-body details { margin:4px 0 10px; }
    #killian-console-body summary { cursor:pointer; color:#8cdbc6; }
    #killian-console-body pre { margin:5px 0; white-space:pre-wrap; overflow-wrap:anywhere; font:inherit; }
    .killian-trace-line { margin:4px 0; overflow-wrap:anywhere; }
    .killian-trace-tag { color:#a8c9fc; }
    .killian-trace-warning { color:#fbc779; }
    #killian-sources { margin-top:10px; font-size:.78rem; }
    #killian-sources a { color:inherit; text-decoration:underline; }
    #killian-sources li { margin:4px 0; }
  </style>
</head>
<body>
{% macro terrain_icon(terrain) -%}
  {% if terrain in ["Flat", "Hilly", "Mountain", "Epic Mountain"] %}
    <svg class="terrain-icon{% if terrain == 'Epic Mountain' %} terrain-epic{% endif %}"
         viewBox="0 0 24 24" fill="none" stroke="currentColor"
         stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"
         role="img" aria-label="{{ terrain }}">
      <title>{{ terrain }}</title>
      {% if terrain == "Flat" %}
        <path d="M8 4 3 21M16 4l5 17M12 4v3m0 3v3m0 3v5"/>
      {% elif terrain == "Hilly" %}
        <path d="M2 19c3-1 4-9 8-9s5 6 8 6c2 0 3-2 4-3M2 21h20"/>
      {% else %}
        <path d="m2 20 8-15 5 9 3-5 4 11H2zM7 11l3 2 3-2"/>
      {% endif %}
    </svg>
  {% else %}
    —
  {% endif %}
{%- endmacro %}
<main>
  <h1>Garmin Activity Search</h1>
  <p class="muted">Account: {{ account }} · Your browser talks only to this local Flask process. Search results and workout names are cached in memory only.</p>

  {% if health %}
  <section class="health-panel" aria-label="Daily recovery dashboard">
    <div class="health-head">
      <div class="health-date-nav">
        {% if health_previous_url %}<a href="{{ health_previous_url }}" aria-label="Previous recovery day" title="Previous day">&#8592;</a>{% else %}<span aria-disabled="true">&#8592;</span>{% endif %}
        <h2>Daily recovery · {{ health.date }}</h2>
        {% if health_next_url %}<a href="{{ health_next_url }}" aria-label="Next recovery day" title="Next day">&#8594;</a>{% else %}<span aria-disabled="true" title="Today is the latest day">&#8594;</span>{% endif %}
        <button type="button" id="recovery-speaker" class="recovery-speaker" aria-label="Listen to recovery briefing" title="Listen to AI recovery briefing" data-url="{{ url_for('recovery_audio', day=health.date) }}">
          <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M11 5 6 9H3v6h3l5 4V5Z"/><path d="M15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13"/></svg>
        </button>
        <button type="button" class="killian-button" id="killian-button" title="Ask Killian about recovery and planned training" data-url="{{ url_for('killian_analysis', day=health.date) }}">
          <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m12 2 2.2 6.8L21 11l-6.8 2.2L12 20l-2.2-6.8L3 11l6.8-2.2L12 2Z"/><path d="M20 2v5M17.5 4.5h5M4 17v5M1.5 19.5h5"/></svg> Killian
        </button>
        <button type="button" id="killian-ask-toggle" class="killian-button" aria-controls="killian-ask" aria-expanded="false">Ask Killian</button>
        <button type="button" id="killian-settings-toggle" class="killian-button" aria-controls="killian-settings" aria-expanded="false" title="Killian settings">⚙ Settings</button>
      </div>
      <div class="health-meta">Snapshot {{ health.fetched_at }} · cached for today {% if health_today_url %}<a href="{{ health_today_url }}">Today</a>{% endif %}<a href="{{ health_refresh_url }}">Refresh health</a></div>
    </div>
    <div id="recovery-audio" class="recovery-audio" hidden>
      <div class="recovery-audio-status" role="status" aria-live="polite">
        <span id="recovery-spinner" class="recovery-spinner" aria-hidden="true" hidden></span>
        <span id="recovery-audio-status"></span>
      </div>
      <div id="recovery-audio-content" class="recovery-audio-content" hidden>
        <audio id="recovery-player" controls preload="none" aria-label="Recovery briefing audio"></audio>
        <p id="recovery-transcript" class="recovery-transcript"></p>
      </div>
    </div>
    <!-- Settings are browser preferences, not a server-side athlete profile. -->
    <section id="killian-settings" class="killian-settings" hidden>
      <strong>Killian settings</strong>
      <p id="killian-settings-status" role="status" class="killian-meta"></p>
      <div class="killian-settings-grid">
        <label>Language model<select id="killian-model"></select></label>
        <label>Reasoning mode<select id="killian-reasoning"><option value="auto">Auto</option><option value="off">Off</option><option value="on">On</option></select></label>
        <label>Context window<select id="killian-context"><option value="8192">8K</option><option value="16384">16K</option><option value="32768">32K</option></select></label>
        <label>Generation token budget<select id="killian-output"><option value="0">Auto (model profile)</option><option value="1024">1,024</option><option value="2048">2,048</option><option value="4096">4,096</option><option value="8192">8,192</option><option value="16384">16,384</option><option value="-1">No explicit cap</option></select></label>
        <label>Agent execution<select id="killian-agent-mode"><option value="react">ReAct · investigate</option><option value="single">Single-pass · plan once</option></select></label>
        <label>Investigation rounds<select id="killian-agent-rounds"><option value="1">1</option><option value="2">2</option><option value="3" selected>3 (default)</option><option value="5">5</option></select></label>
        <label>Total tool attempts<select id="killian-agent-calls"><option value="2">2</option><option value="4">4</option><option value="6" selected>6 (default)</option><option value="10">10</option></select></label>
        <label>Investigation time budget<select id="killian-agent-minutes"><option value="5">5 minutes</option><option value="10" selected>10 minutes (default)</option><option value="20">20 minutes</option></select></label>
        <label>Keep model in memory<select id="killian-keep"><option value="0">Unload immediately</option><option value="2m">2 minutes (default)</option><option value="5m">5 minutes</option><option value="15m">15 minutes</option><option value="-1">Until unloaded</option></select></label>
      </div>
      <div class="killian-actions"><button class="killian-button" type="button" id="killian-settings-reload">Refresh models</button></div>
      <p class="killian-meta">Changes apply automatically to the next question or analysis. Recovery narration uses its own model. Larger contexts and thinking budgets may use more memory. The generation budget applies to the answer (and citation repair), not the tool planner. Reasoning may use some of that budget. No explicit cap still has context and runtime constraints. ReAct limits are shared across all investigation rounds; the time budget is checked between actions, excludes final synthesis and cannot interrupt an in-flight call. Single-pass ignores these investigation limits.</p>
    </section>
    <!-- One-shot question editor. No question history is sent or saved. -->
    <section id="killian-ask" class="killian-ask" hidden>
      <strong>Ask Killian</strong>
      <p class="killian-meta">One question at a time. Uses the selected recovery date and current model settings. No chat history.</p>
      <label for="killian-question">Question</label>
      <textarea id="killian-question" rows="3" maxlength="3000" placeholder="How should I adjust my training for the next week given my recent load and race goals?"></textarea>
      <details>
        <summary>System prompt (editable)</summary>
        <label for="killian-system-prompt">Instructions for this question</label>
        <textarea id="killian-system-prompt" rows="7" maxlength="6000">{{ ask_system }}</textarea>
        <button class="killian-button" type="button" id="killian-prompt-reset">Reset default prompt</button>
        <p class="killian-meta">Changes affect Ask Killian only. Data safety and citation rules remain in place.</p>
      </details>
      <div class="ask-options">
        <label><input type="checkbox" id="killian-ask-context" checked> Include Garmin context, goals and training calendar tool</label>
        <label><input type="checkbox" id="killian-ask-research" checked> Use scientific literature and PubMed tools</label>
        <label><input type="checkbox" id="killian-ask-coaching" checked> Use local coaching knowledge (Uphill Athlete PDFs)</label>
        {% if account == "MAIN_USER" %}<label><input type="checkbox" id="killian-ask-availability"> Allow Google calendar busy slots (no appointment details; requires personal context)</label>{% endif %}
      </div>
      <div class="killian-actions"><button class="killian-button" type="button" id="killian-ask-submit">Ask</button></div>
    </section>
    <div id="killian-panel" class="killian-panel" hidden>
      <div class="killian-status" role="status" aria-live="polite"><span class="recovery-spinner" id="killian-spinner" hidden aria-hidden="true"></span><strong id="killian-status"></strong></div>
      <div id="killian-meta" class="killian-meta"></div>
      <div id="killian-warnings" class="killian-warnings" hidden></div>
      <div id="killian-text" class="killian-text" aria-live="polite"></div>
      <div id="killian-sources" hidden></div>
      <div class="killian-meta">AI interpretation, not medical advice. Calendar access is read-only. Google busy slots are optional; free time is not confirmed.</div>
      <div class="killian-actions">
        <button type="button" id="killian-refresh" class="killian-button" hidden>Refresh analysis</button>
        <button type="button" id="killian-speaker" class="killian-button" hidden aria-label="Listen to Killian analysis" title="Listen to Killian analysis" data-url="{{ url_for('killian_audio', day=health.date) }}">
          <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M11 5 6 9H3v6h3l5 4V5Z"/><path d="M15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13"/></svg> Listen
        </button>
        <div class="killian-audio-status" role="status" aria-live="polite"><span class="recovery-spinner" id="killian-audio-spinner" hidden aria-hidden="true"></span><span id="killian-audio-status"></span></div>
      </div>
      <audio id="killian-player" controls preload="none" hidden aria-label="Killian analysis audio"></audio>
    </div>
    <div class="health-grid">
      <div class="health-card">
        <div class="health-label">Resting heart rate</div>
        <div class="health-value">{{ health.rhr }}</div>
        <div class="health-day-delta">{{ health.rhr_previous_delta }}</div>
        <div class="health-sub">7d RHR: <strong>{{ health.rhr_avg }}</strong><br>{{ health.rhr_delta }}</div>
      </div>
      <div class="health-card">
        <div class="health-label">Overnight HRV</div>
        <div class="health-value">{{ health.hrv }}</div>
        <div class="health-day-delta">{{ health.hrv_previous_delta }}</div>
        <div class="health-sub">7d HRV: <strong>{{ health.hrv_avg }}</strong> · {{ health.hrv_delta }}<br>Baseline: {{ health.hrv_baseline }}<br>Status: {{ health.hrv_status }}</div>
      </div>
      <div class="health-card">
        <div class="health-sleep-top">
          <div><div class="health-label">Sleep score</div><div class="health-value">{{ health.sleep_score }}</div><div class="health-day-delta">{{ health.sleep_score_previous_delta }}</div></div>
          <div><div class="health-label">Total sleep</div><div class="health-value">{{ health.sleep_duration }}</div><div class="health-day-delta">{{ health.sleep_duration_previous_delta }}</div></div>
        </div>
        {% if health.stage_complete %}
        <div class="sleep-bar" role="img" aria-label="Distribution of recorded sleep stages including awake time">
          {% for stage in health.stages %}<div class="stage-{{ stage.css }}" style="width: {{ stage.pct }}%" title="{{ stage.label }}: {{ stage.duration }} ({{ stage.pct|round|int }}%)"></div>{% endfor %}
        </div>
        {% endif %}
        <div class="sleep-legend">
          {% for stage in health.stages %}<span><i class="sleep-dot stage-{{ stage.css }}"></i>{{ stage.label }} {{ stage.duration }}{% if stage.pct is not none %} ({{ stage.pct|round|int }}%){% endif %}</span>{% endfor %}
        </div>
        {% if health.stage_complete %}<div class="health-sub">% of recorded stages, including awake time</div>{% endif %}
      </div>
      <div class="health-card">
        <div class="health-label">Running VO₂ max</div>
        <div class="health-value">{{ health.vo2 }}</div>
        <div class="health-sub">ml/kg/min · {{ health.vo2_date }}</div>
        <div class="health-label" style="margin-top: 8px">Body Battery at wake</div>
        <div class="health-value">{{ health.wake_battery }}</div>
      </div>
    </div>
    <div class="health-extra">
      <span>Sleep HR <strong>{{ health.sleep_hr }}</strong></span>
      <span>Sleep respiration <strong>{{ health.respiration }}</strong></span>
      <span>Sleep stress <strong>{{ health.sleep_stress }}</strong></span>
    </div>
    {% if health.failures %}<div class="health-note">Could not retrieve: {{ health.failures|join(', ') }}. Other metrics and activity search remain available.</div>{% endif %}
    {% if health.previous_failures %}<div class="health-note">Previous day data incomplete: {{ health.previous_failures|join(', ') }}.</div>{% endif %}
    <div class="health-note">— = not available. Refresh after syncing the watch. Daily values are estimates from Garmin, not a live recovery assessment.</div>
  </section>
  {% endif %}

  {% if races %}
  {% macro metric(value, suffix='', decimals=0) %}{% if value is not none %}{{ ('%.*f'|format(decimals,value)) }}{{ suffix }}{% else %}—{% endif %}{% endmacro %}
  <section class="race-panels" aria-label="Race history and objectives">
    <div class="race-toolbar"><span>Race history &amp; local goals · {{ races.as_of }} {{ races.fetched_at }} · cached for the day</span><a href="{{ races_refresh_url }}">Refresh races</a></div>
    <details class="race-panel">
      <summary>Past races · {% if races.past is none %}Unavailable{% else %}{{ races.past|length }}{% endif %} · Last 5 years</summary>
      <p class="race-small">{{ races.first }} to {{ races.as_of }} · Garmin activities classified as Race. Pace uses recorded duration, not elapsed time.</p>
      {% if races.past_error %}<p>{{ races.past_error }}</p>
      {% elif not races.past %}<p>No race-tagged activities returned.</p>
      {% else %}<div class="race-scroll"><table><thead><tr><th>Date</th><th>Race</th><th>Sport</th><th>Distance</th><th>D+</th><th>D−</th><th>Duration</th><th>Elapsed</th><th>Avg pace</th><th>Avg HR</th><th>Notes</th></tr></thead><tbody>
      {% for r in races.past %}<tr><td>{{ r.date }}</td><td>{{ r.name }}</td><td>{{ r.sport or '—' }}</td><td>{{ metric(r.km,' km',2) }}</td><td>{{ metric(r.gain_m,' m') }}</td><td>{{ metric(r.loss_m,' m') }}</td><td>{{ race_duration(r.duration_s) }}</td><td>{{ race_duration(r.elapsed_s) }}</td><td>{{ race_pace(r.pace_s_km) }}</td><td>{{ metric(r.avg_hr,' bpm') }}</td><td class="race-notes">{{ r.notes or '—' }}</td></tr>{% endfor %}
      </tbody></table></div>{% endif %}
    </details>
    <details class="race-panel">
      <summary>Next races · {% if races.next is none %}Unavailable{% else %}{{ races.next|length }}{% endif %}</summary>
      <p class="race-small">Source: {{ races.goals_file }} · Edit the file and click Refresh races. Example goals are displayed but excluded from Killian’s analysis until you remove the example flag or set it to false.</p>
      {% if races.next_error %}<p>{{ races.next_error }}</p>
      {% elif not races.next %}<p>No upcoming goals configured.</p>
      {% else %}<div class="race-scroll"><table><thead><tr><th>Date</th><th>Race</th><th>Sport</th><th>Days away</th><th>Distance</th><th>D+</th><th>D+ / km</th><th>Priority</th><th>Notes</th></tr></thead><tbody>
      {% for r in races.next %}<tr><td>{{ r.date }}</td><td>{{ r.name }}{% if r.example %} <small>(example)</small>{% endif %}</td><td>{{ r.sport or '—' }}</td><td>{{ r.days_until }}</td><td>{{ metric(r.km,' km',2) }}</td><td>{{ metric(r.gain_m,' m') }}</td><td>{{ metric(r.vertical_m_per_km,' m',1) }}</td><td>{{ r.priority or '—' }}</td><td class="race-notes">{{ r.notes or '—' }}</td></tr>{% endfor %}
      </tbody></table></div>{% endif %}
    </details>
  </section>
  {% endif %}

  {% if athlete %}
  <section class="race-panels" aria-label="Athlete data">
    <div class="race-toolbar"><span>Athlete profile · {{ athlete.as_of }} {{ athlete.fetched_at }} · cached for the day</span><a href="{{ athlete_refresh_url }}">Refresh athlete data</a></div>
    <details class="race-panel">
      <summary>Athlete data · Garmin profile &amp; sport-specific HR zones</summary>
      <p class="race-small">Current settings, not historical. Missing values are unavailable from Garmin; no threshold HR is included. Running VO₂ max only.</p>
      {% if athlete.unavailable_requests %}<p class="race-small">Unavailable: {{ athlete.unavailable_requests|join(', ') }}</p>{% endif %}
      {% set body = athlete.body_composition or {} %}{% set vo2 = athlete.running_vo2max or {} %}
      <div class="race-scroll"><table><tbody>
        {% for label, value in [('Age', metric(athlete.chronological_age_years,' years',1)), ('Fitness age',metric(athlete.fitness_age_years,' years',1)), ('Height',metric(athlete.height_cm,' cm',1)), ('Weight',metric(body.get('weight_kg'),' kg',2)), ('Body fat',metric(body.get('body_fat_pct'),' %',1)), ('BMI',metric(body.get('bmi'),'',1)), ('Weight date',body.get('measured_on') or '—'), ('Running VO₂ max',metric(vo2.get('value_ml_kg_min'),' ml/kg/min',1)), ('VO₂ max date',vo2.get('measured_on') or '—'), ('Available training days',athlete.available_training_days|join(', ') if athlete.available_training_days else '—'), ('Preferred long training days',athlete.preferred_long_training_days|join(', ') if athlete.preferred_long_training_days else '—')] %}
        <tr><th>{{ label }}</th><td>{{ value }}</td></tr>{% endfor %}
      </tbody></table></div>
      <p class="race-small">HR ranges in bpm. DEFAULT applies when there is no sport-specific configuration. Values are current, not historic.</p>
      {% if athlete.sport_hr_zones %}<div class="race-scroll"><table><thead><tr><th>Sport</th><th>Method</th><th>Max HR</th><th>Resting HR used</th><th>Auto RHR</th>{% for n in range(1,6) %}<th>Z{{ n }}</th>{% endfor %}</tr></thead><tbody>
        {% for z in athlete.sport_hr_zones %}<tr><td>{{ z.sport }}</td><td>{{ z.get('calculation_method') or '—' }}</td><td>{{ metric(z.get('max_hr_bpm'),' bpm') }}</td><td>{{ metric(z.get('resting_hr_used_bpm'),' bpm') }}</td><td>{{ z.get('resting_hr_auto_update') if z.get('resting_hr_auto_update') is not none else '—' }}</td>
        {% for n in range(1,6) %}{% set key = 'Z' ~ n %}{% set bounds = z.get('zone_ranges_bpm',{}).get(key) %}{% set floor = z.zone_floors_bpm.get(key) %}<td>{% if bounds %}{{ bounds[0] }}–{{ bounds[1] if bounds[1] is not none else '?' }}{% elif floor is not none %}floor {{ floor }}{% else %}—{% endif %}</td>{% endfor %}</tr>{% endfor %}
      </tbody></table></div>{% else %}<p>HR zones unavailable.</p>{% endif %}
    </details>
  </section>
  {% endif %}

  <nav class="view-tabs" aria-label="Training views">
    <a href="{{ activities_tab_url }}"{% if tab == 'activities' %} aria-current="page"{% endif %}>Activity exploration</a>
    <a href="{{ training_tab_url }}"{% if tab == 'training' %} aria-current="page"{% endif %}>Training histogram per week</a>
    <a href="{{ calendar_tab_url }}"{% if tab == 'calendar' %} aria-current="page"{% endif %}>Weekly calendar</a>
  </nav>

  {% if tab == 'calendar' %}
  <section class="calendar-panel" aria-label="Weekly calendar">
    <div class="calendar-toolbar">
      <a class="calendar-nav" href="{{ calendar_previous_url }}" aria-label="Previous week">←</a>
      <div class="calendar-heading"><h2>Week {{ calendar.week }} · {{ calendar.label }}</h2><span>Europe/Zurich</span></div>
      <a class="calendar-nav" href="{{ calendar_next_url }}" aria-label="Next week">→</a>
      <a class="calendar-nav calendar-today" href="{{ calendar_today_url }}">This week</a>
    </div>
    <form class="calendar-controls" method="get">
      <input type="hidden" name="tab" value="calendar">
      {% for key, value in calendar_form_state.items() %}<input type="hidden" name="{{ key }}" value="{{ value }}">{% endfor %}
      <input type="hidden" name="calendar_filters" value="1">
      <label><input type="checkbox" name="show_google" value="1" {% if show_google %}checked{% endif %} onchange="this.form.requestSubmit()"><span class="calendar-dot google"></span> Google Calendar</label>
      <label><input type="checkbox" name="show_garmin" value="1" {% if show_garmin %}checked{% endif %} onchange="this.form.requestSubmit()"><span class="calendar-dot garmin"></span> Garmin Calendar</label>
      <button type="submit" name="calendar_refresh" value="1">Refresh calendars</button>
    </form>
    {% for message in calendar.errors %}<div class="notice error">{{ message }}</div>{% endfor %}
    {% if not show_google and not show_garmin %}<p class="wk-note">Select a calendar to show its events.</p>{% endif %}
    <div class="calendar-scroll">
      <div class="calendar-grid">
        {% for day in calendar.days %}
        <div class="calendar-day{% if day.today %} calendar-current-day{% endif %}">
          <h3>{{ day.label }}{% if day.today %}<small>Today</small>{% endif %}</h3>
          {% for event in day.events %}
          <details class="calendar-event {{ event.source }}">
            <summary><span class="calendar-event-time">{{ event.time }}</span><strong>{% if event.continues_before %}← {% endif %}{{ event.title }}{% if event.continues_after %} →{% endif %}</strong></summary>
            <div class="calendar-details"><small>{{ 'Google Calendar' if event.source == 'google' else 'Garmin Calendar' }}</small>{% if event.location %}<div>{{ event.location }}</div>{% endif %}{% if event.description %}<p>{{ event.description }}</p>{% endif %}</div>
          </details>
          {% else %}<div class="calendar-empty">—</div>{% endfor %}
        </div>
        {% endfor %}
      </div>
    </div>
    <p class="wk-note">Read-only calendar subscriptions. Events are shown in local Swiss time, with all-day events first. Feed data is cached for 15 minutes; refresh to retrieve the latest published version.</p>
  </section>
  {% elif tab == 'training' %}
  <form method="get">
    <input type="hidden" name="tab" value="training">
    <input type="hidden" name="health_date" value="{{ health_date }}">
    {% for key, value in calendar_state.items() %}<input type="hidden" name="{{ key }}" value="{{ value }}">{% endfor %}
    {% for key, value in activity_state.items() %}<input type="hidden" name="{{ key }}" value="{{ value }}">{% endfor %}
    <label>Date range
      <select id="date_range" onchange="applyDateRange(this.value)">
        <option value="">Custom range</option>
        <option value="today">Today</option>
        <option value="this_week">This week</option>
        <option value="this_month">This month</option>
        <option value="last_3_months">Last 3 months</option>
        <option value="last_6_months">Last 6 months</option>
        <option value="this_year">This year</option>
        <option value="since_2016">Since 2016</option>
      </select>
    </label>
    <label>From date <input id="start_date" type="date" name="training_start" value="{{ training_start }}" required></label>
    <label>To date <input id="end_date" type="date" name="training_end" value="{{ training_end }}" required></label>
    <button type="submit" class="apply-filters">Apply range</button>
    <button type="submit" name="training_refresh" value="1">Refresh training</button>
  </form>
  {% if error %}<div class="notice error">{{ error }}</div>{% endif %}
  {% if warning %}<div class="notice">{{ warning }}</div>{% endif %}
  {% if weekly %}
  <section class="weekly-panel" aria-label="Weekly training histogram">
    <div class="health-head"><h2>Training volume · {{ weekly.weeks|length }} weeks</h2><div class="health-meta">Snapshot {{ weekly.fetched_at }} · cached for today</div></div>
    <div class="weekly-summary">
      <div><span>Aerobic time · {{ weekly.aerobic_count }} sessions</span><strong>{{ weekly.total_aerobic }}</strong></div>
      <div><span>Recorded aerobic distance</span><strong>{{ weekly.total_distance }}</strong></div>
      <div><span>Recorded aerobic D+</span><strong>{{ weekly.total_gain }}{% if weekly.missing_gain and weekly.total_gain != '—' %}†{% endif %}</strong></div>
      <div><span>Recorded aerobic D−</span><strong>{{ weekly.total_loss }}{% if weekly.missing_loss and weekly.total_loss != '—' %}†{% endif %}</strong></div>
      <div><span>Strength time · {{ weekly.strength_count }} sessions</span><strong>{{ weekly.total_strength }}</strong></div>
    </div>
    <div class="weekly-legend"><span><i class="wk-running"></i>Running (all types)</span><span><i class="wk-stairs"></i>Stair climbing</span><span><i class="wk-elliptical"></i>Elliptical</span></div>
    {% macro metrics_tip(label, totals, duration, distance) -%}
{{ label }} · {{ duration }}{% if totals.missing_duration %}†{% endif %}
{{ totals.count }} sessions · {{ distance }}{% if totals.missing_distance %}†{% endif %}{% if totals.gain or totals.missing_gain %}
{{ totals.gain|round|int }} m D+{% if totals.missing_gain %}†{% endif %}{% endif %}
    {%- endmacro %}
    {% macro week_tip(w, kind) -%}
{{ w.label }} · {{ w.start.strftime('%d %b') }} – {{ w.end.strftime('%d %b') }}{% if w.partial %} (partial){% endif %}
{% if kind == 'strength' -%}
Strength training: {{ w.strength_label }}{% if w.strength.missing_duration %}†{% endif %}
{{ w.strength.count }} sessions
{%- else -%}
Total aerobic: {{ w.duration_label }}{% if w.aerobic.missing_duration %}†{% endif %} · {{ w.distance_label }}{% if w.aerobic.missing_distance %}†{% endif %}
{{ w.aerobic.count }} sessions
{% for s in w.segments if s.count -%}
{{ s.label }}: {{ s.duration_label }}{% if s.missing_duration %}†{% endif %} · {{ s.distance_label }}{% if s.missing_distance %}†{% endif %}
{% endfor -%}
{% endif -%}
    {%- endmacro %}
    <div class="weekly-scroll" tabindex="0" aria-label="Weekly training charts, scroll horizontally for more weeks">
      <div class="weekly-charts" style="--weeks: {{ weekly.weeks|length }}; min-width: max(100%, {{ 45 + weekly.weeks|length * 60 }}px)">
      {% for kind, title, unit in [('duration', 'Aerobic duration', 'h'), ('distance', 'Aerobic distance', 'km'), ('strength', 'Strength training', 'h')] %}
        <section class="wk-chart" aria-label="{{ title }} per week">
          <h3>{{ title }} ({{ unit }})</h3>
          <div class="wk-chart-layout">
            <div class="wk-y-axis" aria-hidden="true">{% for tick in weekly.axes[kind].ticks %}<span style="bottom:{{ tick.pct }}%">{{ tick.label }}</span>{% endfor %}</div>
            <div class="wk-plot">
              <div class="wk-grid-lines" aria-hidden="true">{% for tick in weekly.axes[kind].ticks %}<span style="bottom:{{ tick.pct }}%"></span>{% endfor %}</div>
              <div class="wk-columns">
                {% for w in weekly.weeks %}
                  {% set total_tip = week_tip(w, kind) %}
                  {% set pct = w.duration_pct if kind == 'duration' else (w.distance_pct if kind == 'distance' else w.strength_pct) %}
                  {% set value = w.duration_label if kind == 'duration' else (w.distance_label if kind == 'distance' else w.strength_label) %}
                  <div class="wk-column">
                    <div class="wk-track">
                      {% if kind == 'duration' %}
                        {% for s in w.segments if s.duration_pct > 0 %}
                          {% set segment_tip %}{{ w.label }}
{{ metrics_tip(s.label, s, s.duration_label, s.distance_label) }}{% if s.key == 'running' %}{% for r in w.running_breakdown %}
{{ r.label }}: {{ r.duration_label }} · {{ r.distance_label }} · {{ r.count }} sessions{% if r.missing_duration or r.missing_distance %}†{% endif %}{% endfor %}{% endif %}{% endset %}
                          <button type="button" class="wk-{{ s.key }}" style="height:{{ s.duration_pct }}%" data-tip="{{ segment_tip|trim }}" aria-label="{{ w.label }} {{ s.label }} {{ s.duration_label }}" aria-expanded="false"></button>
                        {% endfor %}
                      {% elif pct > 0 %}
                        <button type="button" class="wk-{{ kind }}" style="height:{{ pct }}%" data-tip="{{ total_tip|trim }}" aria-label="{{ w.label }} {{ title }} {{ value }}" aria-expanded="false"></button>
                      {% endif %}
                      <button type="button" class="wk-total" style="bottom:{{ pct }}%" data-tip="{{ total_tip|trim }}" aria-label="{{ w.label }} {{ title }} total {{ value }}" aria-expanded="false">{% if kind == 'distance' %}{{ '%.1f'|format(w.aerobic.metres / 1000) }}{% elif kind == 'strength' %}{{ '%.1f'|format(w.strength.seconds / 3600) }}{% else %}{{ '%.1f'|format(w.aerobic.seconds / 3600) }}{% endif %}{% if (kind == 'duration' and w.aerobic.missing_duration) or (kind == 'distance' and w.aerobic.missing_distance) or (kind == 'strength' and w.strength.missing_duration) %}†{% endif %}</button>
                    </div>
                    <button type="button" class="wk-week-button" data-tip="{{ total_tip|trim }}" aria-label="{{ w.label }} {{ title }} details" aria-expanded="false">W{{ w.label[-2:] }}{% if w.partial %}*{% endif %}</button>
                    <span class="wk-foot">{{ w.start.strftime('%d %b') }}</span>
                    {% if kind == 'strength' %}<span class="wk-foot">{{ w.strength.count }} sessions</span>{% endif %}
                  </div>
                {% endfor %}
              </div>
            </div>
          </div>
        </section>
      {% endfor %}
      </div>
    </div>
    <div id="weekly-tooltip" class="wk-tooltip" role="tooltip" hidden></div>
    <section class="wk-range-summary" aria-label="Aerobic breakdown for the selected range">
      <h3>Aerobic breakdown · {{ training_start }} to {{ training_end }}</h3>
      {% if weekly.breakdown %}
      <div class="table-wrap"><table>
        <thead><tr><th>Sport</th><th>Duration</th><th>Distance</th><th>D+</th><th>Sessions</th></tr></thead>
        <tbody>{% for s in weekly.breakdown %}<tr><td>{{ s.label }}</td><td>{{ s.duration_label }}{% if s.missing_duration %}†{% endif %}</td><td>{{ s.distance_label }}{% if s.missing_distance %}†{% endif %}</td><td>{% if s.missing_gain == s.count %}—{% else %}{{ s.gain|round|int }} m{% if s.missing_gain %}†{% endif %}{% endif %}</td><td>{{ s.count }}</td></tr>{% endfor %}</tbody>
        <tfoot><tr class="wk-sum"><td>Total aerobic</td><td>{{ weekly.total_aerobic }}{% if weekly.weeks|selectattr('aerobic.missing_duration')|list %}†{% endif %}</td><td>{{ weekly.total_distance }}{% if weekly.missing_distance %}†{% endif %}</td><td>{{ weekly.total_gain }}{% if weekly.missing_gain and weekly.total_gain != '—' %}†{% endif %}</td><td>{{ weekly.aerobic_count }}</td></tr></tfoot>
      </table></div>
      {% else %}<p class="wk-note">No aerobic activities in this range.</p>{% endif %}
    </section>
    <p class="wk-note">Monday–Sunday weeks. * Partial week: only dates within the selected range are counted. Aerobic volume includes all running types, stair climbing and elliptical only. Duration uses Garmin's recorded activity duration, not time in HR zones. Distance sums recorded distance, including gym distance if supplied; no conversion of floors or steps to kilometres. Strength is separate and counted by duration and number of sessions.</p>
    {% if weekly.missing_duration or weekly.missing_distance %}<p class="wk-note">† Incomplete recorded totals: {{ weekly.missing_duration }} included activities lack duration; {{ weekly.missing_distance }} aerobic activities lack distance. Missing measurements are not estimated.</p>{% endif %}
    {% if weekly.missing_gain or weekly.missing_loss %}<p class="wk-note">† Elevation totals sum recorded aerobic activities only: {{ weekly.missing_gain }} lack D+, {{ weekly.missing_loss }} lack D−. Missing measurements are not estimated.</p>{% endif %}
    {% if weekly.skipped_date or weekly.excluded %}<p class="wk-note">{{ weekly.excluded }} activities outside the selected training categories excluded.{% if weekly.skipped_date %} {{ weekly.skipped_date }} activities could not be dated.{% endif %}</p>{% endif %}
  </section>
  {% endif %}
  {% else %}
  <form method="get">
    <input type="hidden" name="tab" value="activities">
    <input type="hidden" name="health_date" value="{{ health_date }}">
    {% for key, value in calendar_state.items() %}<input type="hidden" name="{{ key }}" value="{{ value }}">{% endfor %}
    {% for key, value in training_state.items() %}<input type="hidden" name="{{ key }}" value="{{ value }}">{% endfor %}
    <input type="hidden" name="searched" value="1">
    <input type="hidden" name="sort" value="{{ sort_by }}">
    <input type="hidden" name="direction" value="{{ direction }}">
    <label>Date range
      <select id="date_range" onchange="applyDateRange(this.value)">
        <option value="">Custom range</option>
        <option value="today">Today</option>
        <option value="this_week">This week</option>
        <option value="this_month">This month</option>
        <option value="last_3_months">Last 3 months</option>
        <option value="last_6_months">Last 6 months</option>
        <option value="this_year">This year</option>
        <option value="since_2016">Since 2016</option>
      </select>
    </label>
    <label>From date <input id="start_date" type="date" name="start_date" value="{{ start_date }}"></label>
    <label>To date <input id="end_date" type="date" name="end_date" value="{{ end_date }}"></label>
    <label>Sport type
      <select name="activity_type">
        {% for value, label in sport_types %}
          <option value="{{ value }}" {% if value == activity_type %}selected{% endif %}>{{ label }}</option>
        {% endfor %}
      </select>
    </label>
    <button type="submit" name="refresh" value="1">Search</button>
    <label>Min distance (km)
      <input type="number" name="min_distance" min="0" step="any" placeholder="Any" value="{{ filters.min_distance }}">
    </label>
    <label>Max distance (km)
      <input type="number" name="max_distance" min="0" step="any" placeholder="Any" value="{{ filters.max_distance }}">
    </label>
    <label>Min elevation D+ (m)
      <input type="number" name="min_elevation" min="0" step="any" placeholder="Any" value="{{ filters.min_elevation }}">
    </label>
    <label>Max elevation D+ (m)
      <input type="number" name="max_elevation" min="0" step="any" placeholder="Any" value="{{ filters.max_elevation }}">
    </label>
    <button type="submit" class="apply-filters">Apply filters</button>
  </form>

  {% if error %}<div class="notice error">{{ error }}</div>{% endif %}
  {% if warning %}<div class="notice">{{ warning }}</div>{% endif %}

  {% if rows %}
  <div id="activity-grid-controls" class="activity-grid-controls" hidden>
    <button id="activity-grid-left" type="button" aria-label="Scroll activity columns left" aria-controls="activity-grid-scroll">← Left</button>
    <span class="muted" style="margin:0">Scroll sideways to view all columns</span>
    <button id="activity-grid-right" type="button" aria-label="Scroll activity columns right" aria-controls="activity-grid-scroll">Right →</button>
  </div>
  <div id="activity-grid-top" class="activity-grid-top" tabindex="0" role="region" aria-label="Horizontal activity grid scrollbar" hidden><div></div></div>
  {% endif %}
  <div class="table-wrap{% if rows %} activity-grid-scroll{% endif %}"{% if rows %} id="activity-grid-scroll" tabindex="0" role="region" aria-label="Activity results, scroll for more columns and rows"{% endif %}>
    {% if rows %}
    <table id="activity-grid">
      <thead><tr><th class="sortable" scope="col"{% if sort_by == "date" %} aria-sort="{{ 'ascending' if direction == 'asc' else 'descending' }}"{% endif %}><a href="{{ sort_url('date') }}">Date</a></th><th>Terrain</th><th class="sortable" scope="col"{% if sort_by == "name" %} aria-sort="{{ 'ascending' if direction == 'asc' else 'descending' }}"{% endif %}><a href="{{ sort_url('name') }}">Name</a></th><th>Session type</th><th class="sortable" scope="col"{% if sort_by == "workout" %} aria-sort="{{ 'ascending' if direction == 'asc' else 'descending' }}"{% endif %}><a href="{{ sort_url('workout') }}">Workout</a></th><th class="sortable" scope="col"{% if sort_by == "sport" %} aria-sort="{{ 'ascending' if direction == 'asc' else 'descending' }}"{% endif %}><a href="{{ sort_url('sport') }}">Sport</a></th><th class="sortable" scope="col"{% if sort_by == "distance" %} aria-sort="{{ 'ascending' if direction == 'asc' else 'descending' }}"{% endif %}><a href="{{ sort_url('distance') }}">Distance</a></th><th>Duration</th><th class="sortable" scope="col"{% if sort_by == "elevation" %} aria-sort="{{ 'ascending' if direction == 'asc' else 'descending' }}"{% endif %}><a href="{{ sort_url('elevation') }}">Elevation</a></th><th>Calories</th><th>Avg HR</th><th class="sortable" scope="col"{% if sort_by == "effective_vo2max" %} aria-sort="{{ 'ascending' if direction == 'asc' else 'descending' }}"{% endif %}><a href="{{ sort_url('effective_vo2max') }}" title="Runalyze-style estimate from activity summary; trail running excluded; not measured VO2max">Eff. VO₂max</a></th><th title="Subjective perceived effort, 1–10">RPE</th><th title="Subjective post-workout feeling">Feeling</th><th>ID</th></tr></thead>
      <tbody>
      {% for row in rows %}
        <tr><td>{{ row.start }}</td><td class="terrain-cell">{{ terrain_icon(row.terrain) }}</td><td class="activity-name">{{ row.name }}</td><td>{{ row.session_type }}</td><td class="activity-workout">{% if row.id.isdigit() %}<a class="workout-link" href="{{ url_for('inspect_workout', activity_id=row.id|int) }}" target="_blank" rel="noopener noreferrer" title="Inspect workout JSON">{{ row.workout }}</a>{% else %}{{ row.workout }}{% endif %}</td><td>{{ row.type }}</td><td>{{ row.distance }}</td><td>{{ row.duration }}</td><td>{{ row.elevation }}</td><td>{{ row.calories }}</td><td>{{ row.heart_rate }}</td><td title="{{ row.effective_vo2max_detail }}">{{ row.effective_vo2max }}{% if row.effective_vo2max_caution %} <span aria-label="Interpret with caution">*</span>{% endif %}</td><td title="{{ row.feedback_detail }}">{{ row.rpe }}</td><td title="{{ row.feedback_detail }}">{{ row.feel }}</td><td>{{ row.id }}</td></tr>
      {% endfor %}
      </tbody>
    </table>
    {% else %}
      <div class="empty">{% if searched and not error %}No activities matched your filters.{% else %}Choose filters and search to load activities.{% endif %}</div>
    {% endif %}
  </div>

  {% if rows %}<p class="muted">Eff. VO₂max: local Runalyze-style estimate (ml/kg/min), correction ×{{ vo2_factor }}, current running/default HRmax {{ vo2_hrmax if vo2_hrmax is not none else 'unavailable' }} bpm. * Interpret with caution; compare similar routes and workouts. Trail running is excluded (—). Hover over a value for details. Not Garmin VO₂max. RPE and Feeling are your Garmin self-evaluations; — means missing or unavailable. Ratings are loaded only for displayed activities.</p>{% endif %}
  {% if searched and not error and total %}
  <nav>
    <span>{% if page > 1 %}<a href="{{ page_url(page - 1) }}">← Previous</a>{% endif %}</span>
    <span class="page-select">
      <label for="page_jump">Page</label>
      <select id="page_jump" aria-label="Jump to page" onchange="window.location.assign(this.value)">
        {% for number in range(1, total_pages + 1) %}
          <option value="{{ page_url(number) }}"{% if number == page %} selected{% endif %}>{{ number }}</option>
        {% endfor %}
      </select>
      <span>of {{ total_pages }} · {{ total }} activities</span>
    </span>
    <span>{% if has_next %}<a href="{{ page_url(page + 1) }}">Next →</a>{% endif %}</span>
  </nav>
  {% endif %}
  {% endif %}
</main>
<aside id="killian-console" hidden aria-label="Killian agent activity console">
  <button id="killian-console-toggle" type="button" aria-expanded="true" aria-controls="killian-console-body"><span>⌘ Killian · Agent activity <span id="killian-console-state"></span></span><span id="killian-console-arrow">▾</span></button>
  <div id="killian-console-body" role="log" aria-label="Tool calls and decision summaries"></div>
</aside>
<script>
  // Generate on demand and play the returned WAV in the browser.
  const recoverySpeaker = document.getElementById("recovery-speaker");
  if (recoverySpeaker) {
    const panel = document.getElementById("recovery-audio");
    const status = document.getElementById("recovery-audio-status");
    const player = document.getElementById("recovery-player");
    const spinner = document.getElementById("recovery-spinner");
    const content = document.getElementById("recovery-audio-content");
    const transcript = document.getElementById("recovery-transcript");
    let audioUrl = null;
    recoverySpeaker.addEventListener("click", async () => {
      panel.hidden = false;
      if (audioUrl) {
        if (!player.paused) { player.pause(); return; }
        player.currentTime = 0;
        try { await player.play(); } catch (_) { status.textContent = "Press Play to listen."; }
        return;
      }
      recoverySpeaker.disabled = true;
      recoverySpeaker.setAttribute("aria-busy", "true");
      spinner.hidden = false;
      status.textContent = "Generating recovery briefing and speech locally…";
      try {
        const response = await fetch(recoverySpeaker.dataset.url, {
          method: "POST", headers: {"Content-Type": "application/json"}, body: "{}", cache: "no-store"
        });
        if (!response.ok) {
          const error = await response.json().catch(() => ({}));
          throw new Error(error.error || "Could not generate the briefing.");
        }
        const text = decodeURIComponent(response.headers.get("X-Recovery-Text") || "");
        audioUrl = URL.createObjectURL(await response.blob());
        player.src = audioUrl;
        transcript.textContent = text;
        content.hidden = false;
        spinner.hidden = true;
        status.textContent = response.headers.get("X-Recovery-Source") === "verified-template"
          ? "Verified wording · Kokoro speech" : "Local LLM · Kokoro speech";
        try { await player.play(); } catch (_) { status.textContent += " · Press Play to listen."; }
      } catch (error) {
        status.textContent = error.message;
      } finally {
        spinner.hidden = true;
        recoverySpeaker.disabled = false;
        recoverySpeaker.removeAttribute("aria-busy");
      }
    });
    window.addEventListener("pagehide", (event) => {
      if (audioUrl && !event.persisted) URL.revokeObjectURL(audioUrl);
    });
  }

  const killianButton = document.getElementById("killian-button");
  if (killianButton) {
    const panel = document.getElementById("killian-panel");
    const status = document.getElementById("killian-status");
    const spinner = document.getElementById("killian-spinner");
    const meta = document.getElementById("killian-meta");
    const warnings = document.getElementById("killian-warnings");
    const text = document.getElementById("killian-text");
    const refresh = document.getElementById("killian-refresh");
    const speaker = document.getElementById("killian-speaker");
    const audioSpinner = document.getElementById("killian-audio-spinner");
    const audioStatus = document.getElementById("killian-audio-status");
    const player = document.getElementById("killian-player");
    let audioUrl = null;
    let audioPending = false;
    const sourcesBox = document.getElementById("killian-sources");
    const consoleBox = document.getElementById("killian-console");
    const consoleBody = document.getElementById("killian-console-body");
    const consoleToggle = document.getElementById("killian-console-toggle");
    const consoleState = document.getElementById("killian-console-state");
    const consoleArrow = document.getElementById("killian-console-arrow");
    // Read local Ollama model metadata only when the settings panel is opened.
    // Store preferences in this browser; every request is validated by Flask.
    const settingsPanel = document.getElementById("killian-settings");
    const settingsToggle = document.getElementById("killian-settings-toggle");
    const modelSelect = document.getElementById("killian-model");
    const reasoningSelect = document.getElementById("killian-reasoning");
    const contextSelect = document.getElementById("killian-context");
    const keepSelect = document.getElementById("killian-keep");
    const outputSelect = document.getElementById("killian-output");
    const agentMode = document.getElementById("killian-agent-mode");
    const agentRounds = document.getElementById("killian-agent-rounds");
    const agentCalls = document.getElementById("killian-agent-calls");
    const agentMinutes = document.getElementById("killian-agent-minutes");
    const settingsStatus = document.getElementById("killian-settings-status");
    const askToggle = document.getElementById("killian-ask-toggle");
    const askPanel = document.getElementById("killian-ask");
    const askSubmit = document.getElementById("killian-ask-submit");
    const questionInput = document.getElementById("killian-question");
    const promptInput = document.getElementById("killian-system-prompt");
    const defaultPrompt = promptInput.value;
    const contextInput = document.getElementById("killian-ask-context");
    const researchInput = document.getElementById("killian-ask-research");
    const coachingInput = document.getElementById("killian-ask-coaching");
    const availabilityInput = document.getElementById("killian-ask-availability");
    // Availability is opt-in and cannot be enabled without personal context.
    if (availabilityInput) {
      const syncAvailability = () => {
        availabilityInput.disabled = !contextInput.checked;
        if (!contextInput.checked) availabilityInput.checked = false;
      };
      contextInput.addEventListener("change", syncAvailability);
      syncAvailability();
    }
    let lastMode = "assessment";
    askToggle.addEventListener("click", () => {
      askPanel.hidden = !askPanel.hidden;
      askToggle.setAttribute("aria-expanded", String(!askPanel.hidden));
      if (!askPanel.hidden) questionInput.focus();
    });
    document.getElementById("killian-prompt-reset").addEventListener("click", () => { promptInput.value = defaultPrompt; });
    let modelList = [];
    let preferences = {reasoning:"auto", num_ctx:16384, keep_alive:"2m", num_predict:0, agent_mode:"react", agent_rounds:3, agent_calls:6, agent_minutes:10};
    try { preferences = {...preferences, ...JSON.parse(localStorage.getItem("killian-settings-v21") || "{}")}; } catch (_) {}
    function updateCapability() {
      for (const control of [agentRounds,agentCalls,agentMinutes]) control.disabled = agentMode.value !== "react";
      const info = modelList.find(m => m.name === modelSelect.value);
      const on = reasoningSelect.querySelector('option[value="on"]');
      on.disabled = !info || !info.thinking;
      if (on.disabled && reasoningSelect.value === "on") reasoningSelect.value = "auto";
      if (info) settingsStatus.textContent = info.thinking ? "This model supports thinking mode." : "This model does not advertise thinking mode; Auto uses direct generation.";
    }
    async function loadModels() {
      settingsStatus.textContent = "Reading installed local models…";
      try {
        const response = await fetch("{{ url_for('killian_models') }}", {cache:"no-store"});
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Ollama unavailable.");
        modelList = data.models;
        modelSelect.replaceChildren();
        for (const m of modelList) {
          const option = document.createElement("option");
          option.value = m.name; option.textContent = m.name; modelSelect.append(option);
        }
        const desired = preferences.model || data.default_model;
        if (modelList.some(m => m.name === desired)) modelSelect.value = desired;
        reasoningSelect.value = preferences.reasoning || "auto";
        contextSelect.value = String(preferences.num_ctx || 16384);
        keepSelect.value = String(preferences.keep_alive || "2m");
        outputSelect.value = String(preferences.num_predict ?? 0);
        if (!outputSelect.value) outputSelect.value = "0";
        agentMode.value = preferences.agent_mode || "react";
        agentRounds.value = String(preferences.agent_rounds || 3);
        agentCalls.value = String(preferences.agent_calls || 6);
        agentMinutes.value = String(preferences.agent_minutes || 10);
        updateCapability();
        if (!modelList.length) settingsStatus.textContent = "No installed local tool-calling model found.";
      } catch (err) { settingsStatus.textContent = err.message; }
    }
    settingsToggle.addEventListener("click", () => {
      settingsPanel.hidden = !settingsPanel.hidden;
      settingsToggle.setAttribute("aria-expanded", String(!settingsPanel.hidden));
      if (!settingsPanel.hidden) loadModels();
    });
    document.getElementById("killian-settings-reload").addEventListener("click", loadModels);
    // Persist settings when changed, and capture the live controls again at
    // submission time. Selecting a model no longer requires an Apply click.
    function currentSettings() {
      if (modelSelect.value && modelList.some(m => m.name === modelSelect.value)) {
        preferences = {model:modelSelect.value, reasoning:reasoningSelect.value, num_ctx:Number(contextSelect.value), num_predict:Number(outputSelect.value), keep_alive:keepSelect.value, agent_mode:agentMode.value, agent_rounds:Number(agentRounds.value), agent_calls:Number(agentCalls.value), agent_minutes:Number(agentMinutes.value)};
        try { localStorage.setItem("killian-settings-v21", JSON.stringify(preferences)); } catch (_) {}
      }
      return {...preferences};
    }
    for (const control of [modelSelect, reasoningSelect, contextSelect, outputSelect, keepSelect, agentMode, agentRounds, agentCalls, agentMinutes]) {
      control.addEventListener("change", () => { updateCapability(); currentSettings(); });
    }
    consoleToggle.addEventListener("click", () => {
      consoleBody.hidden = !consoleBody.hidden;
      consoleToggle.setAttribute("aria-expanded", String(!consoleBody.hidden));
      consoleArrow.textContent = consoleBody.hidden ? "▴" : "▾";
    });
    function addTrace(event) {
      const line = document.createElement("div");
      line.className = "killian-trace-line";
      const label = document.createElement("span");
      label.className = event.stage === "warning" ? "killian-trace-warning" : "killian-trace-tag";
      label.textContent = `${new Date().toLocaleTimeString()} [${event.stage}] `;
      line.append(label, document.createTextNode(event.message || ""));
      consoleBody.append(line);
      if (event.data) {
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = "Inspect input / output";
        const pre = document.createElement("pre");
        pre.textContent = JSON.stringify(event.data, null, 2);
        details.append(summary, pre);
        consoleBody.append(details);
      }
      consoleBody.scrollTop = consoleBody.scrollHeight;
    }
    function renderSources(sources) {
      sourcesBox.replaceChildren();
      sourcesBox.hidden = !sources.length;
      if (!sources.length) return;
      const heading = document.createElement("strong");
      heading.textContent = "Sources · Scientific research & local coaching knowledge";
      const list = document.createElement("ul");
      for (const source of sources) {
        if (source.source === "coaching_pdf") {
          const item = document.createElement("li");
          const locations = (source.locations || []).map(loc => `p. ${loc.page} · ${loc.section}`).join("; ");
          item.textContent = `${source.title} (${source.source_id}) · Coaching PDF · ${source.filename}${locations ? " · " + locations : ""}${source.cited ? " · Cited" : " · Retrieved"}`;
          list.append(item);
          continue;
        }
        if (!/^\d+$/.test(source.pmid)) continue;
        const item = document.createElement("li");
        const link = document.createElement("a");
        link.href = `https://pubmed.ncbi.nlm.nih.gov/${source.pmid}/`;
        link.target = "_blank"; link.rel = "noopener noreferrer";
        link.textContent = `${source.title} (PMID ${source.pmid})`;
        item.append(link, document.createTextNode((source.source === "local_full_text" ? " · Local full-text passages" : " · PubMed abstract") + (source.cited ? " · Cited" : " · Retrieved")));
        if (source.source === "local_full_text" && /^PMC\d+$/.test(source.pmcid || "")) {
          const full = document.createElement("a"); full.href = `https://pmc.ncbi.nlm.nih.gov/articles/${source.pmcid}/`;
          full.target = "_blank"; full.rel = "noopener noreferrer"; full.textContent = "Full article";
          item.append(document.createTextNode(" · "), full);
        }
        if (source.research_topic && /^https:\/\/www\.frontiersin\.org\/research-topics\//.test(source.research_topic_url || "")) {
          const collection = document.createElement("a");
          collection.href = source.research_topic_url;
          collection.target = "_blank"; collection.rel = "noopener noreferrer";
          collection.textContent = "Frontiers: " + source.research_topic;
          item.append(document.createTextNode(" · "), collection);
        }
        list.append(item);
      }
      sourcesBox.append(heading, list);
    }
    let analysisText = "";
    let pending = false;
    function resetAudio() {
      player.pause();
      player.removeAttribute("src");
      player.load();
      if (audioUrl) URL.revokeObjectURL(audioUrl);
      audioUrl = null;
      player.hidden = speaker.hidden = audioSpinner.hidden = true;
      audioStatus.textContent = "";
      analysisText = "";
    }
    speaker.addEventListener("click", async () => {
      if (audioPending || pending || !analysisText) return;
      if (audioUrl) {
        if (!player.paused) { player.pause(); return; }
        try { await player.play(); } catch (_) { audioStatus.textContent = "Press Play to listen."; }
        return;
      }
      audioPending = true;
      speaker.disabled = refresh.disabled = killianButton.disabled = askSubmit.disabled = true;
      speaker.setAttribute("aria-busy", "true");
      audioSpinner.hidden = false;
      audioStatus.textContent = "Generating Killian's voice locally…";
      try {
        const response = await fetch(speaker.dataset.url, {
          method:"POST", headers:{"Content-Type":"application/json"},
          body:JSON.stringify({text:analysisText}), cache:"no-store"
        });
        if (!response.ok) {
          const error = await response.json().catch(() => ({}));
          throw new Error(error.error || "Could not generate speech.");
        }
        audioUrl = URL.createObjectURL(await response.blob());
        player.src = audioUrl;
        player.hidden = false;
        audioStatus.textContent = "Kokoro speech · Existing analysis";
        try { await player.play(); } catch (_) { audioStatus.textContent += " · Press Play to listen."; }
      } catch (error) {
        audioStatus.textContent = error.message;
      } finally {
        audioPending = false;
        audioSpinner.hidden = true;
        speaker.disabled = refresh.disabled = killianButton.disabled = askSubmit.disabled = false;
        speaker.removeAttribute("aria-busy");
      }
    });
    window.addEventListener("pagehide", () => { if (audioUrl) URL.revokeObjectURL(audioUrl); });
    // Both modes use the same NDJSON reader, source renderer and audio player.
    async function analyse(refreshContext, mode = "assessment") {
      if (pending || audioPending) return;
      const payload = {refresh:refreshContext, settings:currentSettings()};
      if (mode === "ask") {
        const question = questionInput.value.trim();
        if (!question) { questionInput.focus(); return; }
        Object.assign(payload, {question, system_prompt:promptInput.value, include_context:contextInput.checked, research:researchInput.checked, coaching:coachingInput.checked, allow_availability:contextInput.checked && !!availabilityInput?.checked});
      }
      lastMode = mode;
      pending = true;
      resetAudio();
      panel.hidden = false;
      killianButton.disabled = refresh.disabled = askSubmit.disabled = true;
      killianButton.setAttribute("aria-busy", "true");
      spinner.hidden = false;
      status.textContent = mode === "ask" ? "Killian is preparing your question…" : "Killian is reading recovery, training history and Garmin training calendar…";
      text.textContent = meta.textContent = warnings.textContent = "";
      warnings.hidden = true;
      refresh.hidden = true;
      sourcesBox.replaceChildren(); sourcesBox.hidden = true;
      consoleBody.replaceChildren(); consoleBox.hidden = false; consoleBody.hidden = false;
      consoleToggle.setAttribute("aria-expanded", "true"); consoleArrow.textContent = "▾";
      consoleState.textContent = "· Running";
      addTrace({stage:"start",message:"Starting local agent. Only generic research topics go to PubMed."});
      try {
        const response = await fetch(killianButton.dataset.url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload), cache:"no-store"});
        if (!response.ok) {
          const error = await response.json().catch(() => ({}));
          throw new Error(error.error || "Could not generate analysis.");
        }
        if (!response.body) throw new Error("Streaming is unavailable in this browser.");
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = ""; let result = null;
        function consume(line) {
          if (!line.trim()) return;
          const event = JSON.parse(line);
          if (event.type === "trace") {
            addTrace(event);
            status.textContent = event.stage === "tool_call" ? (event.message === "search_literature" ? "Killian is searching the local library…" : event.message === "search_pubmed" ? "Killian is searching PubMed…" : "Killian is reading the calendar…") : event.stage === "decision" ? "Killian is preparing the assessment…" : status.textContent;
          } else if (event.type === "reset") {
            text.textContent = "";
            status.textContent = "Killian is correcting evidence citations…";
          } else if (event.type === "token") {
            status.textContent = "Killian is writing…";
            text.append(document.createTextNode(event.text));
          } else if (event.type === "done") { result = event.result; }
          else if (event.type === "error") { throw new Error(event.message); }
        }
        try {
          while (true) {
            const {value, done} = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, {stream:true});
            const lines = buffer.split("\n"); buffer = lines.pop();
            for (const line of lines) consume(line);
          }
          buffer += decoder.decode();
          if (buffer.trim()) consume(buffer);
        } finally { await reader.cancel().catch(() => {}); reader.releaseLock(); }
        if (!result) throw new Error("The stream ended before the analysis completed.");
        status.textContent = mode === "ask" ? "Ask Killian · Answer" : "Killian · Recovery & planned training";
        renderSources(result.sources || []);
        consoleState.textContent = "· Complete";
        const count = result.activity_count === null ? "Activities unavailable" : `${result.activity_count} activities summarized · details on demand`;
        const cal = result.calendar_count === null ? "Calendar unavailable" : `${result.calendar_count} Garmin scheduled events`;
        const scope = result.personal_context === false ? "No personal Garmin context" : `${result.from_date} – ${result.date} · ${count} · ${cal}`;
        const budget = result.settings?.num_predict ?? 0;
        const budgetLabel = budget === -1 ? "uncapped generation" : budget === 0 ? "auto generation budget" : `${budget} generation tokens max`;
        meta.textContent = `${result.model} · ${result.settings?.thinking ? "Thinking on" : "Direct"} · ${result.settings?.num_ctx || 16384} context · ${budgetLabel} · ${result.settings?.agent_mode === "react" ? `ReAct (max ${result.settings.agent_rounds} rounds / ${result.settings.agent_calls} calls)` : "Single-pass"} · ${scope} · ${result.cached ? "Cached" : "Generated"} ${result.generated_at}`;
        warnings.textContent = (result.warnings || []).join(" ");
        warnings.hidden = !warnings.textContent;
        text.replaceChildren();
        for (const line of result.text.split("\n")) {
          const heading = /^(Recovery|Recent training|Planned training|Evidence|Evidence limitations)\s*:?$/i.test(line.trim());
          const node = document.createElement(heading ? "strong" : "span");
          node.textContent = line;
          text.append(node, document.createTextNode("\n"));
        }
        analysisText = result.text;
        speaker.hidden = !analysisText;
      } catch (error) {
        status.textContent = "Killian could not complete the analysis.";
        consoleState.textContent = "· Failed";
        addTrace({stage:"warning",message:error.message});
        text.textContent = error.message;
      } finally {
        pending = false;
        spinner.hidden = true;
        killianButton.disabled = refresh.disabled = askSubmit.disabled = false;
        killianButton.removeAttribute("aria-busy");
        refresh.hidden = false;
        refresh.textContent = mode === "ask" ? "Ask again" : "Refresh analysis";
      }
    }
    killianButton.addEventListener("click", () => analyse(false));
    refresh.addEventListener("click", () => analyse(lastMode === "assessment", lastMode));
    askSubmit.addEventListener("click", () => analyse(false, "ask"));
  }

  // Format a local calendar date without converting it to UTC.
  function formatLocalDate(date) {
    const year = date.getFullYear();
    const month = String(date.getMonth() + 1).padStart(2, "0");
    const day = String(date.getDate()).padStart(2, "0");
    return `${year}-${month}-${day}`;
  }

  // Subtract calendar months, clamping to the last day of the target month.
  function monthsAgo(date, months) {
    const result = new Date(date.getFullYear(), date.getMonth() - months, 1);
    const lastDay = new Date(result.getFullYear(), result.getMonth() + 1, 0).getDate();
    result.setDate(Math.min(date.getDate(), lastDay));
    return result;
  }

  function applyDateRange(preset) {
    const today = new Date();
    const start = new Date(today.getFullYear(), today.getMonth(), today.getDate());
    let from = start;

    switch (preset) {
      case "today":
        break;
      case "this_week":
        // JavaScript numbers Sunday as 0. Convert to a Monday-based week.
        from.setDate(from.getDate() - (from.getDay() + 6) % 7);
        break;
      case "this_month":
        from.setDate(1);
        break;
      case "last_3_months":
        from = monthsAgo(today, 3);
        break;
      case "last_6_months":
        from = monthsAgo(today, 6);
        break;
      case "this_year":
        from = new Date(today.getFullYear(), 0, 1);
        break;
      case "since_2016":
        from = new Date(2016, 0, 1);
        break;
      default:
        return;
    }

    document.getElementById("start_date").value = formatLocalDate(from);
    document.getElementById("end_date").value = formatLocalDate(today);
  }

  // Synchronize the activity grid's upper scrollbar with its own scroll area.
  // Explicit buttons also work on macOS when native scrollbars auto-hide.
  const activityGridScroll = document.getElementById("activity-grid-scroll");
  if (activityGridScroll) {
    const top = document.getElementById("activity-grid-top");
    const controls = document.getElementById("activity-grid-controls");
    const left = document.getElementById("activity-grid-left");
    const right = document.getElementById("activity-grid-right");
    function updateActivityScrollButtons() {
      left.disabled = activityGridScroll.scrollLeft <= 1;
      right.disabled = activityGridScroll.scrollLeft >= activityGridScroll.scrollWidth - activityGridScroll.clientWidth - 1;
    }
    function measureActivityGrid() {
      const overflow = activityGridScroll.scrollWidth > activityGridScroll.clientWidth + 1;
      controls.hidden = top.hidden = !overflow;
      // The upper scrollbar's content width must account for any vertical
      // scrollbar in the actual grid, so both have the same travel distance.
      top.firstElementChild.style.width = `${activityGridScroll.scrollWidth - activityGridScroll.clientWidth + top.clientWidth}px`;
      top.scrollLeft = activityGridScroll.scrollLeft;
      updateActivityScrollButtons();
    }
    activityGridScroll.addEventListener("scroll", () => {
      if (Math.abs(top.scrollLeft - activityGridScroll.scrollLeft) > 0.5) top.scrollLeft = activityGridScroll.scrollLeft;
      updateActivityScrollButtons();
    }, {passive: true});
    top.addEventListener("scroll", () => {
      if (!top.hidden && Math.abs(top.scrollLeft - activityGridScroll.scrollLeft) > 0.5) activityGridScroll.scrollLeft = top.scrollLeft;
    }, {passive: true});
    left.addEventListener("click", () => activityGridScroll.scrollBy({left: -Math.max(150, activityGridScroll.clientWidth * 0.75)}));
    right.addEventListener("click", () => activityGridScroll.scrollBy({left: Math.max(150, activityGridScroll.clientWidth * 0.75)}));
    window.addEventListener("resize", measureActivityGrid);
    if (typeof ResizeObserver !== "undefined") {
      const activityResizeObserver = new ResizeObserver(measureActivityGrid);
      activityResizeObserver.observe(activityGridScroll);
      activityResizeObserver.observe(document.getElementById("activity-grid"));
    }
    measureActivityGrid();
  }

  // Keep the newest weeks in view when the histogram overflows horizontally.
  const weeklyScroll = document.querySelector(".weekly-scroll");
  if (weeklyScroll) {
    weeklyScroll.scrollLeft = weeklyScroll.scrollWidth;
    const tooltip = document.getElementById("weekly-tooltip");
    let activeBar = null;
    function closeWeeklyTooltip() {
      if (activeBar) {
        activeBar.setAttribute("aria-expanded", "false");
        activeBar.removeAttribute("aria-describedby");
      }
      activeBar = null;
      tooltip.hidden = true;
    }
    function showWeeklyTooltip(bar) {
      if (bar === activeBar) { closeWeeklyTooltip(); return; }
      closeWeeklyTooltip();
      activeBar = bar;
      tooltip.textContent = bar.dataset.tip;
      tooltip.hidden = false;
      bar.setAttribute("aria-expanded", "true");
      bar.setAttribute("aria-describedby", tooltip.id);
      positionWeeklyTooltip();
    }
    function positionWeeklyTooltip() {
      if (!activeBar) return;
      const anchor = activeBar.getBoundingClientRect();
      const bounds = weeklyScroll.getBoundingClientRect();
      if (anchor.bottom < 0 || anchor.top > window.innerHeight ||
          anchor.right <= bounds.left + 45 || anchor.left >= bounds.right) {
        closeWeeklyTooltip(); return;
      }
      const tip = tooltip.getBoundingClientRect();
      const left = Math.max(12, Math.min(anchor.left + anchor.width / 2 - tip.width / 2, window.innerWidth - tip.width - 12));
      let top = anchor.top - tip.height - 8;
      if (top < 12) top = anchor.bottom + 8;
      top = Math.max(12, Math.min(top, window.innerHeight - tip.height - 12));
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
    }
    weeklyScroll.addEventListener("click", event => {
      const bar = event.target.closest("button[data-tip]");
      if (bar) showWeeklyTooltip(bar);
    });
    document.addEventListener("click", event => {
      if (!event.target.closest(".weekly-scroll button[data-tip]")) closeWeeklyTooltip();
    });
    document.addEventListener("keydown", event => {
      if (event.key === "Escape") closeWeeklyTooltip();
    });
    window.addEventListener("resize", closeWeeklyTooltip);
    window.addEventListener("scroll", positionWeeklyTooltip, {passive: true, capture: true});
  }

  // Manual editing returns the dropdown to Custom range.
  for (const id of ["start_date", "end_date"]) {
    document.getElementById(id)?.addEventListener("input", () => {
      document.getElementById("date_range").value = "";
    });
  }

</script>
</body>
</html>
"""


@app.get("/activity/<int:activity_id>/workout")
def inspect_workout(activity_id: int) -> Response:
    """Inspect the complete workout payload for one activity, on demand."""
    status = 200
    if activity_id <= 0:
        payload = {"error": "Invalid activity ID."}
        status = 400
    elif not API_KEY:
        payload = {"error": "Garmin API key is not configured."}
        status = 503
    else:
        try:
            cache_file = _token_cache_file(API_KEY)
            with PersonalApiAuthenticator(bearer_token_cache_file=cache_file) as authenticator:
                token = authenticator.obtain_token(API_KEY)
            with GarminPersonalApiClient(token.access_token) as client:
                payload = client.get_activity_workouts(activity_id)
        except Exception as exc:
            app.logger.warning("Garmin workout inspection failed: %s", type(exc).__name__)
            payload = {"error": "Garmin workout details could not be retrieved."}
            status = 502

    return Response(
        json.dumps(payload, indent=2, ensure_ascii=False),
        status=status,
        mimetype="application/json",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


# Audio endpoint: validate the selected day, ask the narrator, and return browser-playable audio.
@app.post("/recovery/audio/<day>")
def recovery_audio(day: str) -> Response:
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}

    def error(message: str, status: int) -> Response:
        return Response(json.dumps({"error": message}), status=status,
                        mimetype="application/json", headers=headers)

    # A JSON POST prevents ordinary cross-site forms from starting inference.
    if not request.is_json:
        return error("Expected a JSON request.", 415)
    if request.headers.get("Sec-Fetch-Site") == "cross-site":
        return error("Cross-site requests are not permitted.", 403)
    try:
        selected = date.fromisoformat(day)
    except ValueError:
        return error("Invalid recovery date.", 400)
    if not date(1900, 2, 1) <= selected <= date.today():
        return error("Recovery date out of range.", 400)
    if not API_KEY:
        return error("Garmin API key is not configured.", 503)
    try:
        health = get_health_dashboard(API_KEY, day=selected)
        audio = recovery_narrator.generate_audio(health, account=ACCOUNT)
    except ModuleNotFoundError as exc:
        app.logger.warning("Recovery audio dependency missing: %s", exc.name)
        return error("Audio dependencies are missing. Install the recovery requirements.", 503)
    except Exception as exc:
        app.logger.warning("Recovery audio failed: %s", type(exc).__name__)
        return error("Audio generation failed. Check Ollama, the local model, Kokoro and the Flask terminal.", 502)
    # Return readable source text; Kokoro receives pronunciation-normalized wording.
    # Percent-encoding keeps the response header ASCII-safe, including newlines.
    return Response(audio.wav, mimetype="audio/wav", headers={
        **headers, "X-Recovery-Source": audio.source,
        "X-Recovery-Text": quote(audio.text, safe=""),
    })


@app.post("/recovery/killian/<day>/audio")
def killian_audio(day: str) -> Response:
    """Speak the analysis already visible in the local browser, without LLM inference."""
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    def error(message: str, status: int) -> Response:
        return Response(json.dumps({"error": message}), status=status,
                        mimetype="application/json", headers=headers)
    if not request.is_json:
        return error("Expected a JSON request.", 415)
    if request.headers.get("Sec-Fetch-Site") == "cross-site":
        return error("Cross-site requests are not permitted.", 403)
    try:
        selected = date.fromisoformat(day)
    except ValueError:
        return error("Invalid recovery date.", 400)
    if not date(1900, 2, 1) <= selected <= date.today():
        return error("Recovery date out of range.", 400)
    if request.content_length is None or request.content_length > 100000:
        return error("Invalid speech request size.", 413)
    payload = request.get_json(silent=True)
    text = payload.get("text") if isinstance(payload, dict) else None
    if not isinstance(text, str) or not text.strip() or len(text) > 10000:
        return error("Invalid analysis text.", 400)
    try:
        speech = re.sub(r"\[PMID\s*:\s*\d+\]|\[unverified citation removed\]", "", text, flags=re.I).strip()
        audio = recovery_narrator.speak_text(speech, account=ACCOUNT, day=selected.isoformat())
    except ModuleNotFoundError as exc:
        app.logger.warning("Killian audio dependency missing: %s", exc.name)
        return error("Audio dependencies are missing. Install the recovery requirements.", 503)
    except Exception as exc:
        app.logger.warning("Killian audio failed: %s", type(exc).__name__)
        return error("Speech generation failed. Check Kokoro and the Flask terminal.", 502)
    return Response(audio.wav, mimetype="audio/wav", headers=headers)


# Model discovery uses Ollama's local metadata endpoints; only tool-capable
# text models are exposed. No weights are loaded by opening this panel.
@app.get("/recovery/killian/models")
def killian_models() -> Response:
    try:
        models = []
        for entry in local_models():
            try:
                models.append(capabilities(entry['name']))
            except ValueError:
                continue
        return Response(json.dumps({"models": models, "default_model": killian_coach.model}), mimetype="application/json", headers={"Cache-Control":"no-store"})
    except Exception:
        return Response(json.dumps({"error":"Could not read local Ollama models. Is Ollama running?"}), status=503, mimetype="application/json")


# Agent endpoint: collect Garmin context, then yield NDJSON events incrementally to the browser.
@app.post("/recovery/killian/<day>")
def killian_analysis(day: str) -> Response:
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    def respond(data: dict, status: int = 200) -> Response:
        return Response(json.dumps(data, ensure_ascii=False), status=status,
                        mimetype="application/json", headers=headers)
    if not request.is_json:
        return respond({"error": "Expected a JSON request."}, 415)
    if request.headers.get("Sec-Fetch-Site") == "cross-site":
        return respond({"error": "Cross-site requests are not permitted."}, 403)
    try:
        selected = date.fromisoformat(day)
    except ValueError:
        return respond({"error": "Invalid recovery date."}, 400)
    if not date(1900, 2, 1) <= selected <= date.today():
        return respond({"error": "Recovery date out of range."}, 400)
    if request.content_length is None or request.content_length > 100000:
        return respond({"error": "Invalid request size."}, 413)
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return respond({"error": "Expected a JSON object."}, 400)
    question = payload.get("question")
    system_prompt = payload.get("system_prompt", ASK_SYSTEM)
    include_context = payload.get("include_context", True)
    research = payload.get("research", True)
    coaching = payload.get("coaching", research)
    allow_availability = payload.get("allow_availability", False)
    if question is not None:
        if not isinstance(question, str) or not question.strip() or len(question) > 3000:
            return respond({"error": "Enter a question of 1–3000 characters."}, 400)
        if not isinstance(system_prompt, str) or len(system_prompt) > 6000:
            return respond({"error": "Invalid system prompt (maximum 6000 characters)."}, 400)
        if type(include_context) is not bool or type(research) is not bool or type(coaching) is not bool or type(allow_availability) is not bool:
            return respond({"error": "Invalid question options."}, 400)
        question = question.strip()
    else:
        include_context, research, coaching, allow_availability = True, True, True, False
    if include_context and not API_KEY:
        return respond({"error": "Garmin API key is not configured."}, 503)
    refresh = payload.get("refresh") is True
    # Validate settings before starting a stream or retrieving private data.
    try:
        settings = resolve_settings(payload.get("settings", {}) if isinstance(payload, dict) else {}, killian_coach.model)
    except ValueError as exc:
        return respond({"error": str(exc)}, 400)
    except Exception:
        return respond({"error": "Could not validate local Ollama model. Is Ollama running?"}, 503)

    refreshed_activity_ranges = set()
    def read_activity_range(first: date, last: date, activity_type: str = "") -> list[dict]:
        # Same account-scoped raw cache as the grid. Copy rows so the tool
        # cannot modify cached data, and never request each activity's workout.
        key = (first, last, activity_type)
        with _search_lock:
            items = _cached_activity_summaries(api_key=API_KEY, start_date=first.isoformat(),
                end_date=last.isoformat(), activity_type=activity_type,
                refresh=refresh and key not in refreshed_activity_ranges)
            refreshed_activity_ranges.add(key)
            fingerprint = sha256(API_KEY.encode()).hexdigest()
            rows = [dict(item) for item in items]
            for item in rows:
                try:
                    cached = _workout_cache.get((fingerprint, int(item["activityId"])))
                    if cached and not item.get("workoutName"):
                        item["_workout_display"] = cached
                except (KeyError, TypeError, ValueError):
                    pass
            return rows

    def recent_activities(first: date, last: date) -> list[dict]:
        return read_activity_range(first, last)

    def garmin_schedule(chosen: date) -> dict:
        monday = chosen - timedelta(days=chosen.weekday())
        # Secondary profiles require their own Garmin calendar for coaching.
        # Do not mix another account's recovery with the main training schedule.
        if ACCOUNT != "MAIN_USER":
            url = load_api_key(f"GARMIN_{ACCOUNT}_ICAL_URL", f"garmin-calendar-ical-url-{ACCOUNT.lower()}")
            if not url:
                return {"errors": ["No account-specific Garmin Calendar configured."]}
            feed = _load_calendar_feed(url, refresh)
            refreshed_sources.add("garmin")
            rows = _calendar_occurrences(feed, monday, "garmin")
            return {"errors": [], "days": [{"day": chosen, "events": [r for r in rows if r["day"] == chosen]}]}
        result = get_calendar_week(monday, {"garmin"}, refresh=refresh)
        if not result.get("errors"):
            refreshed_sources.add("garmin")
        return result

    # Keep calendar sources under host control. A model never sees feed URLs.
    # Refresh each source at most once per request, even over multiple weeks.
    refreshed_sources = set()
    def read_tool_week(monday: date, source: str) -> dict:
        if source == "google" and not (allow_availability and include_context and ACCOUNT == "MAIN_USER"):
            return {"errors": ["Google availability not enabled."]}
        if source == "garmin" and ACCOUNT != "MAIN_USER":
            url = load_api_key(f"GARMIN_{ACCOUNT}_ICAL_URL", f"garmin-calendar-ical-url-{ACCOUNT.lower()}")
            if not url:
                return {"errors": ["No account-specific Garmin Calendar configured."]}
        else:
            url = next((u for key, _, u in _calendar_sources() if key == source), "")
        feed = _load_calendar_feed(url, refresh and source not in refreshed_sources)
        refreshed_sources.add(source)
        rows = _calendar_occurrences(feed, monday, source)
        return {"errors": [], "days": [{"day": monday + timedelta(days=i),
                    "events": [r for r in rows if r["day"] == monday + timedelta(days=i)]} for i in range(7)]}

    calendar_tools = CalendarTools(read_tool_week, allow_google=bool(question is not None and include_context and allow_availability and ACCOUNT == "MAIN_USER"))

    def stream():
        def encode(event):
            return json.dumps(event, ensure_ascii=False) + "\n"
        try:
            # Report the actual validated settings before doing any expensive work.
            yield encode({"type":"trace","stage":"configuration","message":"Validated request model and settings.", "data":settings})
            if question is not None and not include_context:
                for event in killian_coach.ask_without_personal_context(day=selected, question=question,
                        system_prompt=system_prompt, research=research, settings=settings, coaching=coaching):
                    yield encode(event)
                return
            yield encode({"type":"trace","stage":"retrieval","message":"Loading selected-day health metrics."})
            health = get_health_dashboard(API_KEY, day=selected, refresh=refresh)
            history = [health]
            yield encode({"type":"trace","stage":"retrieval","message":"Loading 7 calendar days of RHR, HRV and sleep (cached where available)."})
            # The selected day and preceding day are already loaded for the dashboard.
            previous = {"date": (selected-timedelta(days=1)).isoformat(), "numbers": health.get("previous_numbers", {}), "failures":health.get("previous_failures", [])}
            history.append(previous)
            if not any("Remaining health requests skipped" in x for x in health.get("failures", []) + previous["failures"]):
                for offset in range(2, 7):
                    snapshot = _get_health_snapshot(API_KEY, selected-timedelta(days=offset), core_only=True)
                    history.append(snapshot)
                    yield encode({"type":"trace","stage":"retrieval","message":f"Recovery history: {snapshot['date']}","data":{"numbers":snapshot.get("numbers",{}),"failures":snapshot.get("failures",[])}})
                    if "Remaining health requests skipped" in snapshot.get("failures",[]):
                        break
            profile = get_athlete_snapshot()
            activity_tools = ActivityTools(read_activity_range, _in_range, _sort_activities,
                enrich_feedback=lambda rows: _enrich_activity_feedback(rows, API_KEY, refresh=refresh),
                as_of=selected, max_hr=running_max_hr(profile), correction_factor=VO2_CORRECTION_FACTOR)
            for event in killian_coach.analyse(account=ACCOUNT, day=selected, health=health, recovery_history=history,
                                               fetch_activities=recent_activities, fetch_calendar=garmin_schedule,
                                               race_context=coach_context(get_race_snapshot(), selected), athlete_profile=profile, refresh=refresh, settings=settings,
                                               question=question, system_prompt=system_prompt, research=research, calendar_tools=calendar_tools, coaching=coaching, activity_tools=activity_tools):
                yield encode(event)
        except ModuleNotFoundError as exc:
            app.logger.warning("Killian dependency missing: %s", exc.name)
            yield encode({"type":"error","message":"Install the existing LangChain/Ollama requirements."})
        except Exception as exc:
            app.logger.warning("Killian analysis failed: %s", type(exc).__name__)
            yield encode({"type":"error","message":"Analysis failed. Check Ollama, the local model and the Flask terminal."})
    return Response(stream_with_context(stream()), mimetype="application/x-ndjson",
                    headers={**headers, "X-Accel-Buffering":"no"})


# Main controller: read query parameters, fetch/cache data, and render the page.
@app.get("/")
def index() -> str:
    tab = request.args.get("tab", "activities")
    if tab not in ("activities", "training", "calendar"):
        tab = "activities"
    today = date.today()
    cal_today = datetime.now(CALENDAR_TZ).date()
    monday = _calendar_week(request.args.get('calendar_week', ''), cal_today)
    submitted = request.args.get('calendar_filters') == '1'
    show_google = request.args.get('show_google', '0' if submitted else '1') == '1'
    show_garmin = request.args.get('show_garmin', '0' if submitted else '1') == '1'
    calendar_state = dict(calendar_week=monday.isoformat(), show_google='1' if show_google else '0', show_garmin='1' if show_garmin else '0')
    calendar = None
    # Keep the recovery date independent of activity/training date ranges.
    earliest_health_date = date(1900, 2, 1)
    try:
        health_day = date.fromisoformat(request.args.get("health_date", today.isoformat()))
    except ValueError:
        health_day = today
    health_day = min(today, max(earliest_health_date, health_day))
    default_start = today - timedelta(days=today.weekday() + 11 * 7)
    training_start = request.args.get("training_start", default_start.isoformat()).strip()
    training_end = request.args.get("training_end", today.isoformat()).strip()
    training_state = dict(training_start=training_start, training_end=training_end)
    weekly = None
    searched = request.args.get("searched") == "1"
    start_date = request.args.get("start_date", "").strip()
    end_date = request.args.get("end_date", "").strip()
    activity_type = request.args.get("activity_type", "").strip()
    filters = {field: request.args.get(field, "").strip() for field in FILTER_FIELDS}
    page = _positive_page(request.args.get("page"))
    sort_by = request.args.get("sort", "date")
    if sort_by not in SORT_FIELDS:
        sort_by = "date"
    direction = request.args.get("direction", "desc" if sort_by == "date" else "asc")
    if direction not in ("asc", "desc"):
        direction = "desc" if sort_by == "date" else "asc"
    refresh = request.args.get("refresh") == "1"
    total = 0
    error = ""
    warning = ""
    activities: list[dict[str, Any]] = []
    activity_types = COMMON_SPORT_TYPES
    # Reuse the athlete panel's daily cache; do not fetch a max HR per activity.
    athlete = get_athlete_snapshot(refresh=request.args.get("athlete_refresh") == "1")
    vo2_hrmax = running_max_hr(athlete)

    if API_KEY and tab != "calendar":
        try:
            activity_types = search_activity_types(API_KEY)
        except Exception as exc:
            app.logger.warning("Garmin activity types failed: %s", type(exc).__name__)
            warning = "Activity types unavailable. Showing the default sport filters."

    if tab == 'calendar':
        enabled = {source for source, show in [('google', show_google), ('garmin', show_garmin)] if show}
        calendar = get_calendar_week(monday, enabled, refresh=request.args.get('calendar_refresh') == '1')
    elif not API_KEY:
        error = f"Set {KEY_VARIABLE} or provide the key in {KEY_FILE}, then restart the app."
    elif tab == "training":
        try:
            first = date.fromisoformat(training_start)
            last = date.fromisoformat(training_end)
            if first > last:
                raise ValueError("The from date must be on or before the to date.")
            if (last - first).days > 366 * 40:
                raise ValueError("Choose a training date range of 40 years or less.")
        except ValueError as exc:
            error = str(exc) if str(exc).startswith(("The from", "Choose")) else "Enter valid training dates in YYYY-MM-DD format."
        if not error:
            try:
                weekly = get_weekly_training(API_KEY, first, last, activity_types,
                                             refresh=request.args.get("training_refresh") == "1")
            except Exception as exc:
                app.logger.warning("Garmin weekly training failed: %s", type(exc).__name__)
                error = "Weekly training could not be retrieved. Check the connection or choose a narrower range, then refresh."
    elif searched:
        try:
            if start_date:
                date.fromisoformat(start_date)
            if end_date:
                date.fromisoformat(end_date)
        except ValueError:
            error = "Enter valid dates in YYYY-MM-DD format."

        if not error and start_date and end_date and start_date > end_date:
            error = "The from date must be on or before the to date."
        if not error and activity_type not in dict(activity_types):
            error = "Choose an available sport type."

        if not error:
            try:
                distance_bounds = _parse_range(filters["min_distance"], filters["max_distance"], "distance")
                elevation_bounds = _parse_range(filters["min_elevation"], filters["max_elevation"], "elevation gain")
            except ValueError as exc:
                error = str(exc)

        if not error:
            try:
                activities, page, total, workout_warning = search_activities(
                    api_key=API_KEY,
                    start_date=start_date,
                    end_date=end_date,
                    activity_type=activity_type,
                    page=page,
                    sort_by=sort_by,
                    direction=direction,
                    refresh=refresh,
                    distance_bounds=distance_bounds,
                    elevation_bounds=elevation_bounds,
                    vo2_max_hr=vo2_hrmax,
                )
                if workout_warning:
                    message = "Some workout details could not be retrieved. Activity results are still available."
                    if sort_by == "workout":
                        message += " Workout sorting is incomplete; unavailable names are placed last."
                    warning = f"{warning} {message}".strip()
            except Exception as exc:
                app.logger.warning("Garmin activity search failed: %s", type(exc).__name__)
                error = "Garmin rejected the request or could not be reached. Check the key, filters, and connection."

    def page_url(target: int, field: str = sort_by, order: str = direction) -> str:
        return url_for("index", tab="activities", searched="1", start_date=start_date,
                       end_date=end_date, activity_type=activity_type,
                       page=target, sort=field, direction=order, health_date=health_day.isoformat(), **filters, **training_state, **calendar_state)

    def sort_url(field: str) -> str:
        order = ("asc" if direction == "desc" else "desc") if field == sort_by else (
            "desc" if field in ("date", "effective_vo2max") else "asc"
        )
        return page_url(1, field, order)

    total_pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    health = get_health_dashboard(API_KEY, day=health_day, refresh=request.args.get("health_refresh") == "1") if API_KEY else None
    activity_state = dict(start_date=start_date, end_date=end_date, activity_type=activity_type,
                          page=page, sort=sort_by, direction=direction, **filters)
    if searched:
        activity_state["searched"] = "1"
    view_state = dict(**activity_state, **training_state, **calendar_state, health_date=health_day.isoformat())
    calendar_form_state = {key: value for key, value in view_state.items() if key not in ('show_google', 'show_garmin')}

    def calendar_week_url(day: date) -> str:
        return url_for('index', tab='calendar', **{**view_state, 'calendar_week': day.isoformat()})
    health_args = dict(tab=tab, health_refresh="1", **view_state)

    def health_day_url(day: date) -> str:
        return url_for("index", tab=tab, **{**view_state, "health_date": day.isoformat()})

    races = get_race_snapshot(refresh=request.args.get('races_refresh') == '1')
    return render_template_string(
        TEMPLATE,
        ask_system=ASK_SYSTEM,
        races=races,
        athlete=athlete,
        vo2_factor=VO2_CORRECTION_FACTOR,
        vo2_hrmax=vo2_hrmax,
        athlete_refresh_url=url_for("index", tab=tab, athlete_refresh="1", **view_state),
        races_refresh_url=url_for('index', tab=tab, races_refresh='1', **view_state),
        race_duration=_format_duration,
        race_pace=race_pace,
        tab=tab,
        calendar=calendar,
        calendar_state=calendar_state,
        calendar_form_state=calendar_form_state,
        show_google=show_google,
        show_garmin=show_garmin,
        calendar_tab_url=url_for('index', tab='calendar', **view_state),
        calendar_previous_url=calendar_week_url(monday - timedelta(days=7)),
        calendar_next_url=calendar_week_url(monday + timedelta(days=7)),
        calendar_today_url=calendar_week_url(cal_today),
        weekly=weekly,
        training_start=training_start,
        training_end=training_end,
        training_state=training_state,
        activity_state=activity_state,
        activities_tab_url=url_for("index", tab="activities", **view_state),
        training_tab_url=url_for("index", tab="training", **view_state),
        health=health,
        health_date=health_day.isoformat(),
        health_previous_url=health_day_url(health_day - timedelta(days=1)) if health_day > earliest_health_date else None,
        health_next_url=health_day_url(health_day + timedelta(days=1)) if health_day < today else None,
        health_today_url=health_day_url(today) if health_day < today else None,
        health_refresh_url=url_for("index", **health_args),
        searched=searched,
        rows=_rows(activities),
        error=error,
        warning=warning,
        account=ACCOUNT,
        start_date=start_date,
        end_date=end_date,
        activity_type=activity_type,
        sport_types=activity_types,
        filters=filters,
        page=page,
        has_next=page < total_pages,
        total=total,
        total_pages=total_pages,
        sort_by=sort_by,
        direction=direction,
        sort_url=sort_url,
        page_url=page_url,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)


