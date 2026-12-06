"""Train the snow day model.

Usage:
    python -m snowday.train                 # train from data/closures.csv
    python -m snowday.train --refresh       # re-download weather history first

Pipeline:
    1. Read labeled school days from the closures file (closed / delayed / no_school).
    2. Download hourly weather for each labeled winter from the Open-Meteo archive (cached).
    3. Build the same per-day features the live app uses.
    4. Cross-validate (leave-one-out) a logistic regression and compare it to the rule-based baseline.
    5. Fit on all data and save the model plus a metrics report.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from snowday.config import Config
from snowday.features import FEATURE_NAMES, DayFeatures, build_day_features
from snowday.models import RuleBasedModel, TrainedModel
from snowday.weather import HourlyWeather, fetch_history

logger = logging.getLogger("snowday.train")

POSITIVE_EVENTS = {"closed", "delayed"}
EXCLUDED_EVENTS = {"no_school", "early_dismissal"}  # early dismissals depend on midday weather
MIN_POSITIVE_EXAMPLES = 5

# School-year winter: mid-November through March, minus holidays every district takes.
SEASON_START = (11, 15)
SEASON_END = (3, 31)
WINTER_BREAK = ((12, 24), (1, 1))


@dataclass(frozen=True)
class Dataset:
    days: list[date]
    features: list[DayFeatures]
    labels: list[int]

    @property
    def X(self) -> np.ndarray:  # noqa: N802 - conventional ML naming
        return np.array([f.as_vector() for f in self.features])

    @property
    def y(self) -> np.ndarray:
        return np.array(self.labels)


def read_labels(path: Path) -> dict[date, str]:
    """Read ``date,event`` rows; lines starting with '#' are comments."""
    with path.open(encoding="utf-8") as handle:
        lines = (line for line in handle if line.strip() and not line.lstrip().startswith("#"))
        labels = {}
        for row in csv.DictReader(lines):
            event = row["event"].strip().lower()
            if event not in POSITIVE_EVENTS | EXCLUDED_EVENTS:
                raise ValueError(
                    f"Unknown event {event!r} on {row['date']}; expected one of "
                    f"{sorted(POSITIVE_EVENTS | EXCLUDED_EVENTS)}"
                )
            labels[date.fromisoformat(row["date"].strip())] = event
    return labels


def season_of(day: date) -> int:
    """Winters are named by the year they start in (Jan 2023 belongs to the 2022 season)."""
    return day.year if day.month >= 7 else day.year - 1


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def school_holidays(season: int) -> set[date]:
    """Holidays every New York district takes during the winter season."""
    thanksgiving = _nth_weekday(season, 11, 3, 4)
    holidays = {
        thanksgiving,
        thanksgiving + timedelta(days=1),
        _nth_weekday(season + 1, 1, 0, 3),  # Martin Luther King Jr. Day
        _nth_weekday(season + 1, 2, 0, 3),  # Presidents' Day
    }
    day = date(season, *WINTER_BREAK[0])
    while day <= date(season + 1, *WINTER_BREAK[1]):
        holidays.add(day)
        day += timedelta(days=1)
    return holidays


def season_school_days(season: int) -> Iterator[date]:
    day, end = date(season, *SEASON_START), date(season + 1, *SEASON_END)
    holidays = school_holidays(season)
    while day <= end:
        if day.weekday() < 5 and day not in holidays:
            yield day
        day += timedelta(days=1)


def load_weather(config: Config, seasons: list[int], cache: Path, refresh: bool) -> list[HourlyWeather]:
    """Return hourly history for the given seasons, using a CSV cache to avoid re-downloading."""
    tz = ZoneInfo(config.timezone)
    cached = {} if refresh else _read_weather_cache(cache, tz)
    cached_seasons = {season_of(h.time.date()) for h in cached.values()}

    for season in seasons:
        if season in cached_seasons:
            continue
        start, end = date(season, *SEASON_START) - timedelta(days=3), date(season + 1, *SEASON_END)
        logger.info("Downloading weather history for the %d-%d winter", season, season + 1)
        for hour in fetch_history(config.latitude, config.longitude, config.timezone, start, end):
            cached[hour.time] = hour

    _write_weather_cache(cache, cached.values())
    return sorted(cached.values(), key=lambda h: h.time)


def _read_weather_cache(path: Path, tz: ZoneInfo) -> dict[datetime, HourlyWeather]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        hours = (
            HourlyWeather(
                time=datetime.fromisoformat(r["time_utc"]).astimezone(tz),
                temperature=float(r["temperature_f"]),
                precipitation=float(r["precipitation_in"]),
                snow=float(r["snow_in"]),
                wind_speed=float(r["wind_mph"]),
            )
            for r in rows
        )
        return {h.time: h for h in hours}


def _write_weather_cache(path: Path, hours) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_utc", "temperature_f", "precipitation_in", "snow_in", "wind_mph"])
        for h in sorted(hours, key=lambda h: h.time):
            writer.writerow([h.time.astimezone(UTC).isoformat(), h.temperature, h.precipitation, h.snow, h.wind_speed])


def build_dataset(weather: list[HourlyWeather], labels: dict[date, str], seasons: list[int]) -> Dataset:
    days, features, targets = [], [], []
    for season in seasons:
        for day in season_school_days(season):
            event = labels.get(day)
            if event in EXCLUDED_EVENTS:
                continue
            day_features = build_day_features(weather, day)
            if day_features is None:
                continue
            days.append(day)
            features.append(day_features)
            targets.append(int(event in POSITIVE_EVENTS))
    return Dataset(days, features, targets)


def make_model() -> Pipeline:
    # A regularized linear model: robust on small datasets, gives calibrated probabilities,
    # and its coefficients explain each prediction.
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))


def evaluate(dataset: Dataset) -> dict:
    """Cross-validated metrics for the model, alongside the rule-based baseline.

    Accuracy is left out on purpose: with ~3% positive days, always guessing "open" scores 97%.
    """
    # Leave-one-out: deterministic, and uses as much data as possible when closures are rare.
    probabilities = cross_val_predict(make_model(), dataset.X, dataset.y, cv=LeaveOneOut(), method="predict_proba")[
        :, 1
    ]
    baseline = np.array([RuleBasedModel().predict(f) for f in dataset.features])

    def scores(p: np.ndarray) -> dict:
        return {
            "roc_auc": round(float(roc_auc_score(dataset.y, p)), 3),
            "brier_score": round(float(brier_score_loss(dataset.y, p)), 4),
        }

    return {
        "model": scores(probabilities),
        "rule_based_baseline": scores(baseline),
    }


def train(dataset: Dataset, seasons: list[int]) -> tuple[TrainedModel, dict]:
    n_positive = int(dataset.y.sum())
    if n_positive < MIN_POSITIVE_EXAMPLES:
        raise ValueError(
            f"Need at least {MIN_POSITIVE_EXAMPLES} closed/delayed days to train; found {n_positive}. "
            "Add more dates to the closures file."
        )
    metrics = evaluate(dataset)
    pipeline = make_model().fit(dataset.X, dataset.y)
    coefficients = dict(zip(FEATURE_NAMES, np.round(pipeline[-1].coef_[0], 3).tolist(), strict=True))
    metadata = {
        "features": list(FEATURE_NAMES),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seasons": seasons,
        "n_samples": len(dataset.y),
        "n_positive": n_positive,
        "metrics": metrics,
        "coefficients": coefficients,
    }
    return TrainedModel(pipeline, metadata), metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the snow day closure model.")
    parser.add_argument("--labels", type=Path, default=Path("data/closures.csv"))
    parser.add_argument("--weather-cache", type=Path, default=Path("data/weather_history.csv"))
    parser.add_argument("--output", type=Path, default=None, help="Defaults to MODEL_PATH from the environment.")
    parser.add_argument("--seasons", type=int, nargs="*", help="Winters to train on, by start year (e.g. 2022).")
    parser.add_argument("--refresh", action="store_true", help="Ignore the weather cache and re-download.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = Config.from_env()
    labels = read_labels(args.labels)
    # Only train on winters that were labeled, otherwise unlabeled snow days would count as normal days.
    seasons = sorted(args.seasons or {season_of(d) for d in labels})
    if not seasons:
        logger.error("No labeled dates in %s. Add closure/delay dates and try again.", args.labels)
        return 1

    weather = load_weather(config, seasons, args.weather_cache, args.refresh)
    dataset = build_dataset(weather, labels, seasons)
    try:
        model, metadata = train(dataset, seasons)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1

    output = args.output or config.model_path
    model.save(output)
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved model to %s", output)
    print(json.dumps({k: metadata[k] for k in ("n_samples", "n_positive", "metrics", "coefficients")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
