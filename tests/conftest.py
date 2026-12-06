from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from app import create_app
from snowday.config import Config
from snowday.models import RuleBasedModel
from snowday.weather import HourlyWeather

TZ = ZoneInfo("America/New_York")


def make_hours(day: date, *, snow_per_hour: float = 0.0, temp: float = 40.0, wind: float = 5.0, precip=None):
    """Hourly weather from noon the day before ``day`` through noon on ``day``."""
    start = datetime(day.year, day.month, day.day, 12, tzinfo=TZ) - timedelta(days=1)
    return [
        HourlyWeather(
            time=start + timedelta(hours=i),
            temperature=temp,
            precipitation=snow_per_hour / 10 if precip is None else precip,
            snow=snow_per_hour,
            wind_speed=wind,
        )
        for i in range(25)
    ]


@pytest.fixture
def config():
    return Config(
        tomorrow_api_key="test-key",
        gemini_api_key=None,
        gemini_model="test-model",
        latitude=42.0987,
        longitude=-75.9180,
        timezone="America/New_York",
        model_path=Path("does-not-exist.joblib"),
    )


@pytest.fixture
def client(config):
    app = create_app(config, model=RuleBasedModel())
    app.testing = True
    return app.test_client()
