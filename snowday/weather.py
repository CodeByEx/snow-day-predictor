"""Hourly weather data: live forecasts from Tomorrow.io and historical data from Open-Meteo."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

import requests

logger = logging.getLogger(__name__)

TOMORROW_TIMELINES_URL = "https://api.tomorrow.io/v4/timelines"
TOMORROW_FIELDS = ("temperature", "precipitationIntensity", "snowAccumulation", "visibility", "windSpeed")

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FIELDS = ("temperature_2m", "precipitation", "snowfall", "wind_speed_10m")

DEFAULT_VISIBILITY_MI = 10.0


class WeatherServiceError(RuntimeError):
    """Raised when weather data cannot be fetched or parsed."""


@dataclass(frozen=True)
class HourlyWeather:
    time: datetime  # timezone-aware, in the configured local timezone
    temperature: float  # °F
    precipitation: float  # inches of liquid-equivalent precipitation in this hour
    snow: float  # inches of new snow in this hour
    wind_speed: float  # mph
    visibility: float = DEFAULT_VISIBILITY_MI  # miles


def fetch_forecast(
    api_key: str, latitude: float, longitude: float, timezone: str, *, timeout: float = 10.0
) -> list[HourlyWeather]:
    """Fetch the hourly forecast (roughly the next 5 days) from Tomorrow.io."""
    params = {
        "location": f"{latitude},{longitude}",
        "fields": ",".join(TOMORROW_FIELDS),
        "timesteps": "1h",
        "units": "imperial",
        "apikey": api_key,
    }
    try:
        response = requests.get(TOMORROW_TIMELINES_URL, params=params, timeout=timeout)
        response.raise_for_status()
        intervals = response.json()["data"]["timelines"][0]["intervals"]
    except requests.RequestException as exc:
        raise WeatherServiceError(f"Tomorrow.io request failed: {exc}") from exc
    except (KeyError, IndexError, ValueError) as exc:
        raise WeatherServiceError("Unexpected response format from Tomorrow.io") from exc

    tz = ZoneInfo(timezone)
    return [_parse_tomorrow_interval(interval, tz) for interval in intervals]


def _parse_tomorrow_interval(interval: dict, tz: ZoneInfo) -> HourlyWeather:
    values = interval["values"]
    # Tomorrow.io returns UTC timestamps; convert so day/commute logic uses local time.
    start = datetime.fromisoformat(interval["startTime"].replace("Z", "+00:00")).astimezone(tz)
    return HourlyWeather(
        time=start,
        temperature=values.get("temperature", 0.0),
        precipitation=values.get("precipitationIntensity", 0.0),
        snow=values.get("snowAccumulation", 0.0),
        wind_speed=values.get("windSpeed", 0.0),
        visibility=values.get("visibility", DEFAULT_VISIBILITY_MI),
    )


def fetch_history(
    latitude: float, longitude: float, timezone: str, start: date, end: date, *, timeout: float = 60.0
) -> list[HourlyWeather]:
    """Fetch observed hourly weather between two dates (inclusive) from the Open-Meteo archive."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(OPEN_METEO_FIELDS),
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        # Unix time lets us apply DST-aware conversion ourselves.
        "timeformat": "unixtime",
        "timezone": timezone,
    }
    try:
        response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout)
        response.raise_for_status()
        hourly = response.json()["hourly"]
    except requests.RequestException as exc:
        raise WeatherServiceError(f"Open-Meteo request failed: {exc}") from exc
    except (KeyError, ValueError) as exc:
        raise WeatherServiceError("Unexpected response format from Open-Meteo") from exc

    tz = ZoneInfo(timezone)
    rows = zip(
        hourly["time"],
        hourly["temperature_2m"],
        hourly["precipitation"],
        hourly["snowfall"],
        hourly["wind_speed_10m"],
        strict=True,
    )
    return [
        HourlyWeather(
            time=datetime.fromtimestamp(ts, tz),
            temperature=temp,
            precipitation=precip or 0.0,
            snow=snow or 0.0,
            wind_speed=wind or 0.0,
        )
        for ts, temp, precip, snow, wind in rows
        if temp is not None
    ]
