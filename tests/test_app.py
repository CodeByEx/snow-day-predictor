from unittest.mock import Mock, patch

import requests

from snowday.models import RuleBasedModel

SAMPLE_RESPONSE = {
    "data": {
        "timelines": [
            {
                "intervals": [
                    # 03:00 UTC = 10 PM Eastern the night before: counts as overnight snow.
                    {"startTime": "2025-12-01T03:00:00Z", "values": {"temperature": 25, "snowAccumulation": 2.5}},
                    # 12:00 UTC = 7:00 AM Eastern, inside the commute window.
                    {"startTime": "2025-12-01T12:00:00Z", "values": {"temperature": 20, "snowAccumulation": 1.0}},
                ]
            }
        ]
    }
}


def test_pages_render(client):
    for path in ("/", "/about"):
        assert client.get(path).status_code == 200


def test_unknown_page_returns_404(client):
    response = client.get("/does-not-exist")
    assert response.status_code == 404
    assert b"Page Not Found" in response.data


@patch("snowday.weather.requests.get")
def test_predict_returns_daily_probabilities(mock_get, client):
    mock_get.return_value = Mock(json=Mock(return_value=SAMPLE_RESPONSE), raise_for_status=Mock())

    response = client.post("/predict")

    assert response.status_code == 200
    [day] = response.get_json()
    assert day["day"] == "Monday (Dec 01)"
    assert day["probability"] > 0
    assert day["source"] == "rules"
    assert day["conditions"]["snow_overnight"] == 3.5
    assert day["factors"][0] == "Overnight snowfall"
    assert mock_get.call_args.kwargs["params"]["apikey"] == "test-key"


@patch("snowday.weather.requests.get", side_effect=requests.ConnectionError("offline"))
def test_predict_handles_weather_api_failure(_mock_get, client):
    response = client.post("/predict")
    assert response.status_code == 502
    assert "error" in response.get_json()


def test_predict_without_api_key(client, config):
    from dataclasses import replace

    from app import create_app

    app = create_app(replace(config, tomorrow_api_key=None), model=RuleBasedModel())
    response = app.test_client().post("/predict")
    assert response.status_code == 503


def test_summary_falls_back_without_gemini_key(client):
    response = client.post("/generate_summary", json={"day": "Monday (Dec 01)", "conditions": {}})
    assert response.get_json() == {"summary": "Summary currently unavailable."}


def test_summary_requires_day(client):
    assert client.post("/generate_summary", json={}).status_code == 400
