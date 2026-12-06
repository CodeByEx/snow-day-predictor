from datetime import date

from snowday.features import FEATURE_NAMES, build_day_features
from tests.conftest import make_hours

MONDAY = date(2025, 12, 1)


def test_overnight_snow_is_summed_from_6pm_to_830am():
    # Window (6 PM, 8:30 AM] contains hourly readings stamped 7 PM through 8 AM: 14 hours.
    features = build_day_features(make_hours(MONDAY, snow_per_hour=0.5, temp=25), MONDAY)
    assert features.snow_overnight == 7.0
    assert features.precip_overnight == 0.7


def test_freezing_rain_is_detected_when_cold_and_not_snow():
    features = build_day_features(make_hours(MONDAY, temp=30, precip=0.02), MONDAY)
    assert features.freezing_precip == 0.28
    assert features.snow_overnight == 0


def test_rain_above_freezing_is_not_ice():
    features = build_day_features(make_hours(MONDAY, temp=40, precip=0.02), MONDAY)
    assert features.freezing_precip == 0


def test_commute_stats_use_6_to_830_window():
    features = build_day_features(make_hours(MONDAY, temp=12, wind=18), MONDAY)
    assert features.min_temp_commute == 12
    assert features.max_wind_commute == 18


def test_missing_commute_window_returns_none():
    assert build_day_features(make_hours(MONDAY), date(2025, 12, 5)) is None
    assert build_day_features([], MONDAY) is None


def test_vector_matches_feature_names():
    features = build_day_features(make_hours(MONDAY), MONDAY)
    assert len(features.as_vector()) == len(FEATURE_NAMES)


def test_marginal_rain_near_freezing_is_tracked_separately():
    features = build_day_features(make_hours(MONDAY, temp=34, precip=0.03), MONDAY)
    assert features.freezing_precip == 0
    assert features.precip_near_freezing == 0.42
    warm = build_day_features(make_hours(MONDAY, temp=40, precip=0.03), MONDAY)
    assert warm.precip_near_freezing == 0
