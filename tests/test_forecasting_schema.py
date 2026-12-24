import math
from dataclasses import fields

import pytest

from moex_ml.forecasting import (
    FEATURE_FIELDS,
    ForecastFeatures,
    InvalidFeaturesError,
)
from moex_ml.forecasting.schema import FORBIDDEN_FIELDS
from moex_ml.knn_features import EXTENDED_FEATURES

GOOD = {
    "ret_1d": 0.004,
    "ret_5d": -0.01,
    "ret_21d": 0.03,
    "vol_5d": 0.012,
    "vol_21d": 0.015,
    "vol_63d": 0.017,
    "range_vol_21d": 0.016,
    "drawdown_21d": -0.05,
    "turnover_21d": 2.5e9,
    "turnover_ratio_5_63": 1.1,
    "imoex_ret_1d": 0.001,
    "imoex_vol_21d": 0.009,
}


def test_fields_match_schema_and_knn_features() -> None:
    assert tuple(f.name for f in fields(ForecastFeatures)) == FEATURE_FIELDS
    assert list(FEATURE_FIELDS) == EXTENDED_FEATURES
    assert len(FEATURE_FIELDS) == 12


def test_no_target_or_future_fields_in_schema() -> None:
    assert not FORBIDDEN_FIELDS & set(FEATURE_FIELDS)


def test_from_mapping_ignores_key_order() -> None:
    forward = ForecastFeatures.from_mapping(GOOD)
    backward = ForecastFeatures.from_mapping(dict(reversed(list(GOOD.items()))))
    assert forward == backward
    assert forward.validated_values() == [GOOD[name] for name in FEATURE_FIELDS]


def test_from_mapping_rejects_unknown_and_missing_keys() -> None:
    with pytest.raises(InvalidFeaturesError, match="target_vol_21d"):
        ForecastFeatures.from_mapping({**GOOD, "target_vol_21d": -4.0})
    reduced = {k: v for k, v in GOOD.items() if k != "vol_63d"}
    with pytest.raises(InvalidFeaturesError, match="vol_63d"):
        ForecastFeatures.from_mapping(reduced)


def test_from_mapping_rejects_non_numbers() -> None:
    for bad in ("0.01", True, [0.01]):
        with pytest.raises(InvalidFeaturesError) as info:
            ForecastFeatures.from_mapping({**GOOD, "vol_5d": bad})
        assert info.value.fields == ["vol_5d"]


def test_missing_value_is_an_error_not_zero() -> None:
    features = ForecastFeatures.from_mapping({**GOOD, "vol_63d": None})
    with pytest.raises(InvalidFeaturesError) as info:
        features.validated_values()
    assert info.value.fields == ["vol_63d"]
    assert info.value.code == "invalid_features"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_not_finite_values_are_rejected(bad: float) -> None:
    features = ForecastFeatures.from_mapping({**GOOD, "ret_5d": bad})
    with pytest.raises(InvalidFeaturesError, match="ret_5d"):
        features.validated_values()


@pytest.mark.parametrize(
    "name", ["vol_5d", "vol_21d", "vol_63d", "range_vol_21d", "imoex_vol_21d"]
)
def test_volatility_must_be_positive(name: str) -> None:
    features = ForecastFeatures.from_mapping({**GOOD, name: 0.0})
    with pytest.raises(InvalidFeaturesError, match=name):
        features.validated_values()


def test_negative_turnover_is_rejected() -> None:
    features = ForecastFeatures.from_mapping({**GOOD, "turnover_21d": -1.0})
    with pytest.raises(InvalidFeaturesError, match="turnover_21d"):
        features.validated_values()


def test_ints_are_accepted_as_numbers() -> None:
    features = ForecastFeatures.from_mapping({**GOOD, "turnover_21d": 3_000_000_000})
    assert features.turnover_21d == 3e9
