from types import SimpleNamespace
from unittest.mock import MagicMock

import app as app_module


def test_initial_page_is_empty(monkeypatch):
    search = MagicMock()
    monkeypatch.setattr(app_module, "search_activities", search)
    client = app_module.app.test_client()

    response = client.get("/")

    assert response.status_code == 200
    assert b"Choose filters and search to load activities." in response.data
    search.assert_not_called()


def test_search_uses_official_sdk_and_pagination(monkeypatch, tmp_path):
    authenticator = MagicMock()
    authenticator.__enter__.return_value = authenticator
    authenticator.__exit__.return_value = None
    authenticator.obtain_token.return_value = SimpleNamespace(access_token="mock-token")
    auth_class = MagicMock(return_value=authenticator)

    api_client = MagicMock()
    api_client.__enter__.return_value = api_client
    api_client.__exit__.return_value = None
    api_client.search_activities.return_value = [{"activityId": 42}]
    client_class = MagicMock(return_value=api_client)

    monkeypatch.setattr(app_module, "PersonalApiAuthenticator", auth_class)
    monkeypatch.setattr(app_module, "GarminPersonalApiClient", client_class)
    monkeypatch.setattr(app_module.app, "instance_path", str(tmp_path))

    result = app_module.search_activities(
        api_key="mock-key",
        start_date="2026-01-01",
        end_date="2026-01-31",
        activity_type="running",
        page=3,
    )

    assert result == [{"activityId": 42}]
    auth_class.assert_called_once_with(
        bearer_token_cache_file=tmp_path / "garmin-bearer-token.json"
    )
    authenticator.obtain_token.assert_called_once_with("mock-key")
    client_class.assert_called_once_with("mock-token")
    api_client.search_activities.assert_called_once_with(
        start=40,
        limit=20,
        start_date="2026-01-01",
        end_date="2026-01-31",
        activity_type="running",
    )


def test_mocked_route_renders_activity(monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "mock-key")
    monkeypatch.setattr(
        app_module,
        "search_activities",
        MagicMock(
            return_value=[
                {
                    "activityId": 123,
                    "activityName": "Morning Run",
                    "activityType": {"typeKey": "running"},
                    "startTimeLocal": "2026-01-02 07:30:00",
                    "distance": 5000,
                    "duration": 1505,
                    "calories": 410,
                    "averageHR": 142,
                }
            ]
        ),
    )
    client = app_module.app.test_client()

    response = client.get(
        "/?searched=1&start_date=2026-01-01&end_date=2026-01-31&activity_type=running&page=2"
    )

    assert response.status_code == 200
    assert b"Morning Run" in response.data
    assert b"5.00 km" in response.data
    assert b"0:25:05" in response.data
    assert b"Page 2" in response.data
    app_module.search_activities.assert_called_once_with(
        api_key="mock-key",
        start_date="2026-01-01",
        end_date="2026-01-31",
        activity_type="running",
        page=2,
    )


def test_invalid_date_range_does_not_call_garmin(monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "mock-key")
    search = MagicMock()
    monkeypatch.setattr(app_module, "search_activities", search)
    client = app_module.app.test_client()

    response = client.get("/?searched=1&start_date=2026-02-01&end_date=2026-01-01")

    assert response.status_code == 200
    assert b"from date must be on or before the to date" in response.data
    search.assert_not_called()
