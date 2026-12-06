from datetime import date

import pytest

from snowday.features import build_day_features
from snowday.models import RuleBasedModel, load_trained_model
from snowday.predictor import interpret_probability, predict
from tests.conftest import make_hours

MONDAY = date(2025, 12, 1)


def test_rules_score_clear_day_as_zero():
    features = build_day_features(make_hours(MONDAY), MONDAY)
    assert RuleBasedModel().predict(features) == 0
    assert RuleBasedModel().explain(features) == []


def test_rules_score_big_storm_high():
    features = build_day_features(make_hours(MONDAY, snow_per_hour=0.6, temp=20, wind=30), MONDAY)
    model = RuleBasedModel()
    assert model.predict(features) >= 0.6
    assert model.explain(features)[0] == "Overnight snowfall"


def test_predict_marks_weekends_and_limits_days():
    hours = [h for d in range(1, 8) for h in make_hours(date(2025, 12, d), snow_per_hour=0.5, temp=20)]
    predictions = predict(hours, RuleBasedModel(), days=7)
    by_day = {p.date.weekday(): p for p in predictions}
    assert by_day[5].probability is None and by_day[5].label == "No school (weekend)"
    assert by_day[0].probability > 0
    assert len(predict(hours, RuleBasedModel(), days=3)) == 3


def test_missing_model_file_returns_none(tmp_path):
    assert load_trained_model(tmp_path / "missing.joblib") is None


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0, "Little to no chance"),
        (30.5, "Small chance, possible delay"),
        (50, "Small chance, possible delay"),
        (65, "Uncertain, conditions vary"),
        (85, "High chance of delay or closure"),
        (100, "Very high chance of a snow day"),
    ],
)
def test_interpret_probability_has_no_gaps(probability, expected):
    assert interpret_probability(probability) == expected
