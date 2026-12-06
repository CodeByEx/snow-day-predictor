import random
from datetime import date

import pytest

from snowday.features import build_day_features
from snowday.models import load_trained_model
from snowday.train import build_dataset, read_labels, season_of, season_school_days, train
from tests.conftest import make_hours


def synthetic_winter(season: int, seed: int = 0):
    """Fake weather where heavy overnight snow is what causes closures."""
    rng = random.Random(seed)
    weather, labels = [], {}
    for day in season_school_days(season):
        snowy = rng.random() < 0.15
        rate = rng.uniform(0.3, 0.6) if snowy else rng.uniform(0, 0.03)
        weather.extend(make_hours(day, snow_per_hour=rate, temp=rng.uniform(10, 30)))
        if snowy:
            labels[day] = "closed"
    return weather, labels


def test_season_helpers():
    assert season_of(date(2023, 1, 15)) == 2022
    assert season_of(date(2022, 12, 1)) == 2022
    days = list(season_school_days(2022))
    assert all(d.weekday() < 5 for d in days)
    assert date(2022, 12, 27) not in days  # winter break
    assert date(2023, 1, 16) not in days  # MLK Day
    assert date(2023, 2, 20) not in days  # Presidents' Day
    assert date(2022, 11, 24) not in days  # Thanksgiving
    assert date(2022, 11, 15) in days


def test_read_labels_skips_comments_and_validates(tmp_path):
    path = tmp_path / "closures.csv"
    path.write_text("# comment\ndate,event\n2023-01-23,Closed\n2023-02-20,no_school\n", encoding="utf-8")
    assert read_labels(path) == {date(2023, 1, 23): "closed", date(2023, 2, 20): "no_school"}

    path.write_text("date,event\n2023-01-23,snowed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown event"):
        read_labels(path)


def test_training_learns_that_snow_causes_closures(tmp_path):
    weather, labels = synthetic_winter(2022)
    dataset = build_dataset(weather, labels, [2022])
    model, metadata = train(dataset, [2022])

    assert metadata["metrics"]["model"]["roc_auc"] > 0.9
    assert metadata["coefficients"]["snow_overnight"] > 0

    stormy = build_day_features(make_hours(date(2025, 12, 1), snow_per_hour=0.5, temp=20), date(2025, 12, 1))
    calm = build_day_features(make_hours(date(2025, 12, 1)), date(2025, 12, 1))
    assert model.predict(stormy) > 0.8 > 0.2 > model.predict(calm)
    assert "Overnight snowfall" in model.explain(stormy)

    path = tmp_path / "model.joblib"
    model.save(path)
    reloaded = load_trained_model(path)
    assert reloaded.predict(stormy) == pytest.approx(model.predict(stormy))


def test_training_requires_enough_closures():
    weather, _ = synthetic_winter(2022)
    dataset = build_dataset(weather, {date(2022, 12, 5): "closed"}, [2022])
    with pytest.raises(ValueError, match="at least"):
        train(dataset, [2022])
