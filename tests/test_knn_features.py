import numpy as np
import pandas as pd
import pytest

from moex_ml.knn_features import (
    BASE_FEATURES,
    EXTENDED_FEATURES,
    LOG_FLOOR,
    build_features,
)


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ret_1d": [0.01, -0.02],
            "ret_5d": [0.03, -0.01],
            "ret_21d": [0.05, 0.02],
            "vol_5d": [0.02, 0.0],
            "vol_21d": [0.04, 1e-10],
            "vol_63d": [0.08, 0.05],
            "range_vol_21d": [0.03, 0.06],
            "drawdown_21d": [-0.05, -0.10],
            "turnover_21d": [0.0, 100.0],
            "turnover_ratio_5_63": [1.5, 0.0],
            "imoex_ret_1d": [0.005, -0.004],
            "imoex_vol_21d": [0.015, 0.025],
            "future_target": [0.1, 0.2],
        },
        index=pd.Index([10, 20], name="row_id"),
    )


def test_build_features_volatility_default_and_copy() -> None:
    frame = _sample_frame()
    original = frame.copy()

    result = build_features(frame)

    assert list(result.columns) == BASE_FEATURES
    assert result.index.equals(frame.index)
    pd.testing.assert_frame_equal(result, frame[BASE_FEATURES])

    result.iloc[0, 0] = 999.0
    pd.testing.assert_frame_equal(frame, original)


def test_build_features_extended_mode() -> None:
    frame = _sample_frame()
    result = build_features(frame, mode="extended")

    assert list(result.columns) == EXTENDED_FEATURES
    assert "future_target" not in result.columns
    pd.testing.assert_frame_equal(result, frame[EXTENDED_FEATURES])


def test_build_features_engineered_mode_transforms_and_clips() -> None:
    frame = _sample_frame()
    original = frame.copy()

    result = build_features(frame, mode="engineered")

    expected_cols = EXTENDED_FEATURES + ["vol_ratio_5_21", "vol_ratio_21_63"]
    assert list(result.columns) == expected_cols
    assert result.index.equals(frame.index)

    # Values below LOG_FLOOR (0.0 and 1e-10) are clipped before log
    assert result.loc[10, "vol_5d"] == pytest.approx(np.log(0.02))
    assert result.loc[20, "vol_5d"] == pytest.approx(np.log(LOG_FLOOR))
    assert result.loc[20, "vol_21d"] == pytest.approx(np.log(LOG_FLOOR))

    # Turnover features use log1p
    assert result.loc[10, "turnover_21d"] == pytest.approx(0.0)
    assert result.loc[20, "turnover_21d"] == pytest.approx(np.log1p(100.0))
    assert result.loc[10, "turnover_ratio_5_63"] == pytest.approx(np.log1p(1.5))

    # Volatility ratios use unclipped numerator and clipped denominator
    assert result.loc[10, "vol_ratio_5_21"] == pytest.approx(0.02 / 0.04)
    assert result.loc[20, "vol_ratio_5_21"] == pytest.approx(0.0 / LOG_FLOOR)
    assert result.loc[20, "vol_ratio_21_63"] == pytest.approx(1e-10 / 0.05)

    # Input DataFrame is not mutated
    pd.testing.assert_frame_equal(frame, original)


def test_build_features_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Неизвестный набор признаков"):
        build_features(_sample_frame(), mode="unknown")


@pytest.mark.parametrize("col", ["turnover_21d", "turnover_ratio_5_63"])
def test_build_features_rejects_negative_turnover_in_engineered_mode(col: str) -> None:
    frame = _sample_frame()
    frame.loc[10, col] = -0.01

    with pytest.raises(ValueError, match=f"Отрицательные значения в {col}"):
        build_features(frame, mode="engineered")


def test_build_features_missing_column_raises_key_error() -> None:
    frame = _sample_frame().drop(columns=["vol_63d"])
    with pytest.raises(KeyError):
        build_features(frame, mode="volatility")
