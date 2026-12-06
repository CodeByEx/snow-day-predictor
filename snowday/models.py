"""Probability models: a trained scikit-learn classifier with a rule-based fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import joblib

from snowday.features import FEATURE_LABELS, FEATURE_NAMES, DayFeatures

logger = logging.getLogger(__name__)


class ProbabilityModel(Protocol):
    source: str

    def predict(self, features: DayFeatures) -> float:
        """Return the probability (0-1) of a closure or delay."""

    def explain(self, features: DayFeatures) -> list[str]:
        """Return human-readable reasons behind the prediction, most important first."""


@dataclass
class TrainedModel:
    """Wraps a fitted scikit-learn pipeline (StandardScaler -> LogisticRegression)."""

    pipeline: object
    metadata: dict = field(default_factory=dict)
    source: str = "ml"

    def predict(self, features: DayFeatures) -> float:
        return float(self.pipeline.predict_proba([features.as_vector()])[0][1])

    def explain(self, features: DayFeatures, top_n: int = 3) -> list[str]:
        # For a linear model, coefficient * standardized value is each feature's push on the log-odds.
        scaler, classifier = self.pipeline[0], self.pipeline[-1]
        scaled = scaler.transform([features.as_vector()])[0]
        contributions = sorted(
            zip(FEATURE_NAMES, classifier.coef_[0] * scaled, strict=True), key=lambda item: item[1], reverse=True
        )
        return [FEATURE_LABELS[name] for name, value in contributions[:top_n] if value > 0.25]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "metadata": self.metadata}, path)


def load_trained_model(path: Path) -> TrainedModel | None:
    if not path.exists():
        logger.warning("No trained model at %s; using rule-based fallback. Run `python -m snowday.train`.", path)
        return None
    bundle = joblib.load(path)
    if tuple(bundle["metadata"].get("features", ())) != FEATURE_NAMES:
        logger.error("Model at %s was trained on different features; using rule-based fallback.", path)
        return None
    return TrainedModel(bundle["pipeline"], bundle["metadata"])


class RuleBasedModel:
    """Hand-tuned scoring: the baseline the trained model is measured against, and the fallback without one."""

    source = "rules"

    def _scores(self, f: DayFeatures) -> dict[str, int]:
        scores = {name: 0 for name in FEATURE_NAMES}
        if f.snow_overnight >= 6:
            scores["snow_overnight"] = 50
        elif f.snow_overnight >= 3:
            scores["snow_overnight"] = 35
        elif f.snow_overnight >= 1:
            scores["snow_overnight"] = 15
        if f.freezing_precip >= 0.05:
            scores["freezing_precip"] = 30
        elif f.freezing_precip >= 0.01:
            scores["freezing_precip"] = 10
        if f.snow_prior_day >= 4:
            scores["snow_prior_day"] = 10
        if f.min_temp_commute <= 0:
            scores["min_temp_commute"] = 15
        if f.max_wind_commute >= 25 and f.snow_overnight > 0:
            scores["max_wind_commute"] = 10
        return scores

    def predict(self, features: DayFeatures) -> float:
        return min(sum(self._scores(features).values()), 95) / 100

    def explain(self, features: DayFeatures) -> list[str]:
        scores = sorted(self._scores(features).items(), key=lambda item: item[1], reverse=True)
        return [FEATURE_LABELS[name] for name, score in scores if score > 0][:3]
