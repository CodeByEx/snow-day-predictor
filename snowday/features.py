"""Turns hourly weather into the per-school-day features the models score.

The same feature code runs on historical observations (training) and live
forecasts (inference), so the model always sees identically built inputs.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import astuple, dataclass, fields
from datetime import date, datetime, time, timedelta

from snowday.weather import HourlyWeather

FREEZING_F = 32.0
# The hills around Binghamton run ~1,000 ft above the valley, where "rain" at 33-36°F is often snow or sleet.
NEAR_FREEZING_F = 36.0
SNOW_TO_LIQUID_RATIO = 10.0

# Buses start at 6:00 and school starts at 8:30 local time.
COMMUTE_START = time(6, 0)
COMMUTE_END = time(8, 30)
# Snow that falls from 6 PM the evening before through the commute has not been cleared yet.
OVERNIGHT_START = time(18, 0)


@dataclass(frozen=True)
class DayFeatures:
    """Model inputs for one school day. Field order is the model's feature order."""

    snow_overnight: float  # in, 6 PM prior evening to 8:30 AM
    precip_overnight: float  # in liquid, same window
    freezing_precip: float  # in, liquid precipitation falling below freezing (ice risk)
    snow_prior_day: float  # in, the 24 hours before the overnight window
    min_temp_commute: float  # °F, 6:00-8:30 AM
    max_wind_commute: float  # mph, 6:00-8:30 AM
    precip_near_freezing: float  # in, overnight precipitation at or below 36°F

    def as_vector(self) -> list[float]:
        return list(astuple(self))


FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in fields(DayFeatures))

FEATURE_LABELS = {
    "snow_overnight": "Overnight snowfall",
    "precip_overnight": "Overnight precipitation",
    "freezing_precip": "Freezing rain / ice",
    "snow_prior_day": "Snow from the day before",
    "min_temp_commute": "Cold morning temperatures",
    "max_wind_commute": "Strong winds",
    "precip_near_freezing": "Wintry mix near freezing",
}


def _freezing_precip(hours: list[HourlyWeather]) -> float:
    """Liquid precipitation falling at or below freezing, after removing the snow's water content."""
    total = sum(max(h.precipitation - h.snow / SNOW_TO_LIQUID_RATIO, 0.0) for h in hours if h.temperature <= FREEZING_F)
    return round(total, 2)


def _window(hours: Iterable[HourlyWeather], start: datetime, end: datetime) -> list[HourlyWeather]:
    return [h for h in hours if start < h.time <= end]


def build_day_features(hours: list[HourlyWeather], day: date) -> DayFeatures | None:
    """Compute features for ``day``, or None if the commute window has no data."""
    if not hours:
        return None
    tz = hours[0].time.tzinfo
    commute_start = datetime.combine(day, COMMUTE_START, tz)
    commute_end = datetime.combine(day, COMMUTE_END, tz)
    overnight_start = datetime.combine(day - timedelta(days=1), OVERNIGHT_START, tz)

    commute = [h for h in hours if commute_start <= h.time <= commute_end]
    if not commute:
        return None
    # Accumulations are "preceding hour" sums, so a reading stamped 7:00 covers 6:00-7:00.
    overnight = _window(hours, overnight_start, commute_end)
    prior_day = _window(hours, overnight_start - timedelta(hours=24), overnight_start)

    return DayFeatures(
        snow_overnight=round(sum(h.snow for h in overnight), 2),
        precip_overnight=round(sum(h.precipitation for h in overnight), 2),
        freezing_precip=_freezing_precip(overnight),
        snow_prior_day=round(sum(h.snow for h in prior_day), 2),
        min_temp_commute=round(min(h.temperature for h in commute), 1),
        max_wind_commute=round(max(h.wind_speed for h in commute), 1),
        precip_near_freezing=round(sum(h.precipitation for h in overnight if h.temperature <= NEAR_FREEZING_F), 2),
    )
