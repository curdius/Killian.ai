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

from flask import Flask, Response, render_template, request, url_for, stream_with_context
from garmin_personal_api import GarminPersonalApiClient, PersonalApiAuthenticator
from killian.recovery_narrator import RecoveryNarrator
from killian.agent.killian_coach import KillianCoach, ASK_SYSTEM
from killian.context.race_context import RaceCache, coach_context
from killian.context.athlete_context import AthleteCache
from killian.tools.calendar_tools import CalendarTools
from killian.tools.activity_tools import ActivityTools
from killian.tools.recovery_tools import RecoveryTools, GarminRecoveryReader, RecoveryCache
from killian.activities.activity_feedback import FeedbackCache, feedback

feedback_cache = FeedbackCache()
recovery_cache = RecoveryCache()
from time import monotonic
from killian.agent.model_settings import local_models, capabilities, resolve_settings
from killian.activities.activity_vo2max import effective_vo2max, running_max_hr, display_estimate, effective_vo2max_trend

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

# Keep user data and authentication caches at the repository root even
# though the Flask implementation now lives in the web package.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
app = Flask(__name__, instance_relative_config=True,
            instance_path=str(PROJECT_ROOT / "instance"))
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
    goals_path = PROJECT_ROOT / ('goals.json' if ACCOUNT == 'MAIN_USER' else 'goals-other_user.json')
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

        if not name:
            # Garmin may return a generic, empty placeholder for a free activity.
            # Only recognize the empty shape; unnamed workouts with actual steps
            # or identifying metadata are still unresolved, not negative matches.
            raw_name = workout.get("workoutName")
            blank_name = raw_name is None or isinstance(raw_name, str) and not raw_name.strip()
            sport = workout.get("sport")
            generic = isinstance(sport, str) and sport.strip().upper() == "GENERIC"
            no_steps = workout.get("steps") in (None, [])
            no_manufacturer = workout.get("manufacturer") in (None, "")
            no_id = workout.get("workoutId") in (None, "", 0)
            if blank_name and generic and no_steps and no_manufacturer and no_id:
                continue
            raise ValueError("Linked workout name missing")
        names.append(name)

    return " / ".join(dict.fromkeys(names)) or "—"

# Activity enrichment: fill workout names only when needed and reuse successful lookups.
def _add_activity_workouts(
    client: GarminPersonalApiClient, api_key: str, activities: list[dict[str, Any]],
    *, full_names: bool = False,
) -> None:
    """Resolve linked names; full_names bypasses possibly truncated summaries."""
    fingerprint = sha256(api_key.encode("utf-8")).hexdigest()
    stop_lookups = False

    for activity in activities:
        if not isinstance(activity, dict):
            continue

        # Keep successful enrichment in the search snapshot even if the
        # smaller shared workout cache has been evicted.
        if not full_names and activity.get("_workout_display") not in (None, "Unavailable"):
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

        # Use the summary only when no verified cached result is available.
        name = activity.get("workoutName")
        if not full_names and isinstance(name, str) and name.strip():
            activity["_workout_display"] = name.strip()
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
            status = getattr(exc, "status_code", None)
            if status is None:
                status = getattr(getattr(exc, "response", None), "status_code", None)
            if status != 404 and not isinstance(exc, ValueError):
                stop_lookups = True
            continue

        # Cache successful lookups, including activities without a workout.
        # Failures are not cached, so a subsequent search can retry.
        if len(_workout_cache) >= WORKOUT_CACHE_SIZE:
            _workout_cache.clear()
        _workout_cache[cache_key] = name
        activity["_workout_display"] = name


# Agent workout-name filters must use the endpoint cache, not summary names.
# Resolve every candidate, including rows beyond the visible/detail limit. The
# existing helper stops new calls after service-wide failure (e.g. rate limit).
def _resolve_activity_workouts(items: list[dict[str, Any]], api_key: str) -> None:
    fingerprint = sha256(api_key.encode("utf-8")).hexdigest()
    with _search_lock:
        pending = []
        for item in items:
            item["_workout_display"] = "Unavailable"
            try:
                activity_id = int(item["activityId"])
                if activity_id <= 0:
                    continue
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            cached = _workout_cache.get((fingerprint, activity_id))
            if cached is not None:
                item["_workout_display"] = cached
            else:
                pending.append(item)
        if not pending:
            return
        try:
            with _open_activity_client(api_key) as client:
                _add_activity_workouts(client, api_key, pending, full_names=True)
        except Exception as exc:
            # Authentication/transport failures leave unresolved rows explicit.
            app.logger.warning("Garmin full workout lookup failed: %s", type(exc).__name__)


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


def _filter_activity_summaries(activities, distance_bounds, elevation_bounds):
    """Use identical distance and elevation filters for grid and trend."""
    return [item for item in activities
            if _in_range(item.get("distance"), distance_bounds, 1000)
            and _in_range(item.get("elevationGain"), elevation_bounds)]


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
    The grid enriches visible rows; agent workout-name filters explicitly resolve full linked names.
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
        activities = _filter_activity_summaries(activities, distance_bounds, elevation_bounds)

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
        # cannot modify cached data. Explicit workout filters resolve names separately.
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
                    if cached is not None:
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
                resolve_workouts=lambda rows: _resolve_activity_workouts(rows, API_KEY),
                as_of=selected, max_hr=running_max_hr(profile), correction_factor=VO2_CORRECTION_FACTOR)
            # Only personal-context requests reach this reader. Credentials remain
            # in the host closure; tools receive validated, dated metrics only.
            recovery_tools = RecoveryTools(GarminRecoveryReader(
                lambda: _open_activity_client(API_KEY), recovery_cache,
                ACCOUNT + ':' + sha256(API_KEY.encode()).hexdigest(), refresh=refresh), as_of=selected)
            for event in killian_coach.analyse(account=ACCOUNT, day=selected, health=health, recovery_history=history,
                                               fetch_activities=recent_activities, fetch_calendar=garmin_schedule,
                                               race_context=coach_context(get_race_snapshot(), selected), athlete_profile=profile, refresh=refresh, settings=settings,
                                               question=question, system_prompt=system_prompt, research=research, calendar_tools=calendar_tools, coaching=coaching, activity_tools=activity_tools, recovery_tools=recovery_tools):
                yield encode(event)
        except ModuleNotFoundError as exc:
            app.logger.warning("Killian dependency missing: %s", exc.name)
            yield encode({"type":"error","message":"Install the existing LangChain/Ollama requirements."})
        except Exception as exc:
            app.logger.warning("Killian analysis failed: %s", type(exc).__name__)
            yield encode({"type":"error","message":"Analysis failed. Check Ollama, the local model and the Flask terminal."})
    return Response(stream_with_context(stream()), mimetype="application/x-ndjson",
                    headers={**headers, "X-Accel-Buffering":"no"})


# VO2max chart: reuse the raw search cache, without enriching workouts or feedback.
@app.get("/activities/vo2max-trend")
def vo2max_trend() -> Response:
    def respond(data, status=200):
        return Response(json.dumps(data, ensure_ascii=False), status=status,
                        mimetype="application/json", headers={"Cache-Control": "no-store"})
    if request.headers.get("Sec-Fetch-Site") == "cross-site":
        return respond({"error": "Cross-site requests are not permitted."}, 403)
    if not API_KEY:
        return respond({"error": "Garmin API key unavailable."}, 503)
    first, last = (request.args.get(k, "").strip() for k in ("start_date", "end_date"))
    sport = request.args.get("activity_type", "").strip()
    try:
        for value in (first, last):
            if value:
                date.fromisoformat(value)
        if first and last and first > last:
            raise ValueError("Invalid date range.")
        distance = _parse_range(request.args.get("min_distance", ""), request.args.get("max_distance", ""), "distance")
        elevation = _parse_range(request.args.get("min_elevation", ""), request.args.get("max_elevation", ""), "elevation gain")
    except ValueError:
        return respond({"error": "Invalid activity search filters."}, 400)
    try:
        try:
            sports = search_activity_types(API_KEY)
        except Exception:
            sports = COMMON_SPORT_TYPES
        if sport not in dict(sports):
            return respond({"error": "Choose an available sport type."}, 400)
        raw = _cached_activity_summaries(api_key=API_KEY, start_date=first,
                                         end_date=last, activity_type=sport)
        records = _filter_activity_summaries(raw, distance, elevation)
        return respond(effective_vo2max_trend(records, running_max_hr(get_athlete_snapshot()), VO2_CORRECTION_FACTOR))
    except Exception as exc:
        app.logger.warning("VO2max trend retrieval failed: %s", type(exc).__name__)
        return respond({"error": "Could not retrieve the activity trend. Try refreshing the search."}, 502)


# Main controller: read query parameters, fetch/cache data, and render the page.
@app.get("/")
def index() -> str:
    tab = request.args.get("tab", "activities" if request.args.get("searched") == "1" else "today")
    if tab not in ("today", "activities", "training", "calendar"):
        tab = "today"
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

    if API_KEY and tab in ("activities", "training"):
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
    elif tab == "activities" and searched:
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
    health = get_health_dashboard(API_KEY, day=health_day, refresh=request.args.get("health_refresh") == "1") if API_KEY and tab == "today" else None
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
    return render_template(
        "index.html",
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
        today_tab_url=url_for("index", tab="today", **view_state),
        vo2_trend_url=url_for("vo2max_trend", start_date=start_date, end_date=end_date, activity_type=activity_type, **filters),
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
