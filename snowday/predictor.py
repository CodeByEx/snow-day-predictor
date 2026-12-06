"""Builds day-by-day snow day predictions from an hourly forecast."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from snowday.features import COMMUTE_END, COMMUTE_START, DayFeatures, build_day_features
from snowday.models import ProbabilityModel
from snowday.weather import HourlyWeather

# Below this, listing "key factors" would overstate a non-event.
MIN_PROBABILITY_FOR_FACTORS = 15


@dataclass(frozen=True)
class Prediction:
    date: date
    features: DayFeatures
    min_visibility: float
    probability: int | None  # percent; None when school is not in session
    source: str
    factors: list[str]

    @property
    def label(self) -> str:
        if self.probability is None:
            return "No school (weekend)"
        return interpret_probability(self.probability)


def interpret_probability(probability: float) -> str:
    if probability <= 30:
        return "Little to no chance"
    if probability <= 50:
        return "Small chance, possible delay"
    if probability <= 70:
        return "Uncertain, conditions vary"
    if probability <= 90:
        return "High chance of delay or closure"
    return "Very high chance of a snow day"


def predict(hours: list[HourlyWeather], model: ProbabilityModel, days: int = 3) -> list[Prediction]:
    """Score the first ``days`` calendar days whose morning commute is covered by the forecast."""
    predictions: list[Prediction] = []
    for day in sorted({h.time.date() for h in hours}):
        features = build_day_features(hours, day)
        if features is None:
            continue
        probability = None if day.weekday() >= 5 else round(model.predict(features) * 100)
        commute = [h for h in hours if h.time.date() == day and COMMUTE_START <= h.time.time() <= COMMUTE_END]
        predictions.append(
            Prediction(
                date=day,
                features=features,
                min_visibility=min(h.visibility for h in commute),
                probability=probability,
                source=model.source,
                factors=model.explain(features) if (probability or 0) >= MIN_PROBABILITY_FOR_FACTORS else [],
            )
        )
        if len(predictions) == days:
            break
    return predictions
