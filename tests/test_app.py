"""Flask and SDK integration tests. All Garmin responses are mocked."""
from collections import OrderedDict
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from killian.web import routes as app_module


@pytest.fixture(autouse=True)
def isolate_dashboard(monkeypatch):
    # These tests exercise the local web application, not live Garmin services.
    monkeypatch.setattr(app_module, 'API_KEY', 'mock-key')
    monkeypatch.setattr(app_module, 'get_athlete_snapshot', lambda **kwargs: None)
    monkeypatch.setattr(app_module, 'get_race_snapshot', lambda **kwargs: None)
    monkeypatch.setattr(app_module, 'get_health_dashboard', lambda *args, **kwargs: None)
    monkeypatch.setattr(app_module, 'search_activity_types', lambda key: app_module.COMMON_SPORT_TYPES)
    monkeypatch.setattr(app_module, '_search_cache', OrderedDict())
    monkeypatch.setattr(app_module, '_workout_cache', {})
    # Fail immediately if an unmocked test accidentally attempts authentication.
    def no_network(*args, **kwargs):
        pytest.fail('Unexpected Garmin authentication in an offline test')
    monkeypatch.setattr(app_module, 'PersonalApiAuthenticator', no_network)


def test_initial_page_is_empty(monkeypatch):
    search = MagicMock()
    monkeypatch.setattr(app_module, 'search_activities', search)
    client = app_module.app.test_client()
    response = client.get('/')
    assert response.status_code == 200
    assert b'aria-current="page">Today</a>' in response.data
    assert b'id="killian-dock"' in response.data
    assert b'Choose filters and search to load activities.' not in response.data
    assert b'Choose filters and search to load activities.' in client.get('/?tab=activities').data
    assert b'/static/css/dashboard.css' in response.data
    assert b'/static/js/dashboard.js' in response.data
    search.assert_not_called()
    # Verify that Flask serves both extracted assets, not just their links.
    css = client.get('/static/css/dashboard.css')
    javascript = client.get('/static/js/dashboard.js')
    assert css.status_code == 200 and b'.health-panel' in css.data
    assert javascript.status_code == 200 and b'function currentSettings()' in javascript.data
    assert b'{{ url_for' not in javascript.data


def test_search_uses_official_sdk_and_pagination(monkeypatch, tmp_path):
    authenticator = MagicMock()
    authenticator.__enter__.return_value = authenticator
    authenticator.obtain_token.return_value = SimpleNamespace(access_token='mock-token')
    auth_class = MagicMock(return_value=authenticator)
    api_client = MagicMock()
    api_client.__enter__.return_value = api_client
    client_class = MagicMock(return_value=api_client)

    # Garmin can return shorter batches than the requested limit. The current
    # application collects all records, then sorts and paginates locally.
    rows = [dict(activityId=i, activityName='Run', activityType='running',
                 startTimeLocal=f'2026-01-{(i - 1) // 2 + 1:02d} 07:{(i - 1) % 2:02d}:00',
                 distance=5000, duration=1505, averageHR=142,
                 workoutName='Easy run', directWorkoutRpe=30, directWorkoutFeel=75)
            for i in range(1, 42)]
    api_client.get.side_effect = [rows[:25], rows[25:], []]
    monkeypatch.setattr(app_module, 'PersonalApiAuthenticator', auth_class)
    monkeypatch.setattr(app_module, 'GarminPersonalApiClient', client_class)
    monkeypatch.setattr(app_module.app, 'instance_path', str(tmp_path))

    visible, page, total, warning = app_module.search_activities(
        api_key='mock-key', start_date='2026-01-01', end_date='2026-01-31',
        activity_type='running', page=3, sort_by='date', direction='desc',
    )
    assert (page, total, warning) == (3, 41, False)
    assert [item['activityId'] for item in visible] == [1]
    fingerprint = sha256(b'mock-key').hexdigest()[:20]
    auth_class.assert_any_call(bearer_token_cache_file=tmp_path / f'garmin-token-{app_module.ACCOUNT.lower()}-{fingerprint}.json')
    authenticator.obtain_token.assert_any_call('mock-key')
    client_class.assert_any_call('mock-token')
    expected = dict(limit=app_module.FETCH_SIZE, sortBy='startLocal', sortOrder='desc',
                    startDate='2026-01-01', endDate='2026-01-31', activityType='running')
    assert api_client.get.call_args_list == [
        call(app_module.ACTIVITIES_ENDPOINT, params=dict(expected, start=offset))
        for offset in (0, 25, 41)
    ]
    api_client.get_activity.assert_not_called()
    api_client.get_activity_workouts.assert_not_called()


def test_mocked_route_renders_activity(monkeypatch):
    search = MagicMock(return_value=([{
        'activityId': 123, 'activityName': 'Morning Run',
        'activityType': {'typeKey': 'running'},
        'startTimeLocal': '2026-01-02 07:30:00', 'distance': 5000,
        'duration': 1505, 'calories': 410, 'averageHR': 142,
    }], 2, 41, False))
    monkeypatch.setattr(app_module, 'search_activities', search)
    client = app_module.app.test_client()
    response = client.get('/?searched=1&start_date=2026-01-01&end_date=2026-01-31&activity_type=running&page=2')
    assert response.status_code == 200
    assert b'Morning Run' in response.data
    assert b'5.00 km' in response.data
    assert b'0:25:05' in response.data
    assert 'of 3 · 41 activities' in response.get_data(as_text=True)
    assert b'id="page_jump"' in response.data
    search.assert_called_once_with(
        api_key='mock-key', start_date='2026-01-01', end_date='2026-01-31',
        activity_type='running', page=2, sort_by='date', direction='desc',
        refresh=False, distance_bounds=(None, None), elevation_bounds=(None, None),
        vo2_max_hr=None,
    )


def test_invalid_date_range_does_not_call_garmin(monkeypatch):
    search = MagicMock()
    monkeypatch.setattr(app_module, 'search_activities', search)
    response = app_module.app.test_client().get('/?searched=1&start_date=2026-02-01&end_date=2026-01-01')
    assert response.status_code == 200
    assert b'from date must be on or before the to date' in response.data
    search.assert_not_called()


def test_vo2max_trend_uses_all_filtered_summaries_without_workout_details(monkeypatch):
    from tests.test_vo2max_trend import run
    raw = [run(i, i, 8000 + 100*i) for i in range(1, 29)]
    raw += [dict(run(1, 30), activityType='trail_running'), run(2, 31, 4000)]
    cached = MagicMock(return_value=raw)
    monkeypatch.setattr(app_module, '_cached_activity_summaries', cached)
    monkeypatch.setattr(app_module, 'get_athlete_snapshot', lambda **kwargs: {'sport_hr_zones':[{'sport':'RUNNING','max_hr_bpm':175}]})
    response = app_module.app.test_client().get('/activities/vo2max-trend?start_date=2026-09-01&end_date=2026-09-30&min_distance=5')
    assert response.status_code == 200
    result = response.get_json()
    assert len(result['points']) == 28
    assert result['matching_count'] == 29 and result['missing_estimate'] == 1
    cached.assert_called_once_with(api_key='mock-key',start_date='2026-09-01',end_date='2026-09-30',activity_type='')
