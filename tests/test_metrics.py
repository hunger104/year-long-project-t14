import numpy as np
import pandas as pd
import pytest

from moex_ml.metrics import (
    compare_predictions,
    evaluate_forecasts,
    qlike_log_vol,
    rmse_log_vol,
    volatility_to_log,
)


def _pred_df(
    rows: list[tuple[str, str, str, float, float]],
    *,
    extra_col: bool = False,
) -> pd.DataFrame:
    df = pd.DataFrame(
        rows,
        columns=["trade_date", "secid", "split", "y_true_log", "y_pred_log"],
    )
    if extra_col:
        df["extra"] = 1
    return df


def test_volatility_to_log_valid() -> None:
    vols = [0.01, 0.02, 1.0]
    result = volatility_to_log(vols)
    np.testing.assert_allclose(result, np.log(vols))


@pytest.mark.parametrize(
    "bad_vols",
    [
        [],
        [[0.1, 0.2]],
        [0.0, 0.1],
        [-0.01, 0.1],
        [np.nan, 0.1],
        [np.inf, 0.1],
    ],
)
def test_volatility_to_log_rejects_invalid(bad_vols: object) -> None:
    with pytest.raises(ValueError):
        volatility_to_log(bad_vols)


def test_qlike_and_rmse_exact_values() -> None:
    assert qlike_log_vol([0.5, -1.0], [0.5, -1.0]) == pytest.approx(0.0)
    assert rmse_log_vol([0.5, -1.0], [0.5, -1.0]) == pytest.approx(0.0)

    # v / v_pred = exp(2 * ln(2)) = 4 => qlike = 4 - ln(4) - 1 = 3 - 2*ln(2)
    assert qlike_log_vol([np.log(2.0)], [0.0]) == pytest.approx(3.0 - 2.0 * np.log(2.0))
    assert rmse_log_vol([1.0, 5.0], [1.0, 2.0]) == pytest.approx(np.sqrt(4.5))


def test_evaluate_forecasts_matches_individual_metrics() -> None:
    y_true = [0.1, -0.4, 0.8]
    y_pred = [0.2, -0.1, 0.5]
    scores = evaluate_forecasts(y_true, y_pred)
    assert scores == {
        "qlike": pytest.approx(qlike_log_vol(y_true, y_pred)),
        "rmse_log": pytest.approx(rmse_log_vol(y_true, y_pred)),
    }


def test_series_index_alignment() -> None:
    y_true = pd.Series([0.1, 0.2], index=["a", "b"])
    y_pred_same = pd.Series([0.1, 0.3], index=["a", "b"])
    y_pred_reordered = pd.Series([0.3, 0.1], index=["b", "a"])

    assert rmse_log_vol(y_true, y_pred_same) == pytest.approx(np.sqrt(0.005))
    with pytest.raises(ValueError, match="индексов"):
        qlike_log_vol(y_true, y_pred_reordered)


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        ([], []),
        ([0.1], [0.1, 0.2]),
        ([[0.1]], [[0.1]]),
        ([np.nan], [0.1]),
        ([0.1], [np.inf]),
        ([0.1], [-np.inf]),
    ],
)
def test_metrics_reject_invalid_pairs(y_true: object, y_pred: object) -> None:
    with pytest.raises(ValueError):
        qlike_log_vol(y_true, y_pred)
    with pytest.raises(ValueError):
        rmse_log_vol(y_true, y_pred)


def test_metrics_raise_on_overflow() -> None:
    with pytest.raises(ValueError, match="Переполнение QLIKE"):
        qlike_log_vol([500.0], [0.0])
    with pytest.raises(ValueError, match="Переполнение RMSE"):
        rmse_log_vol([1e200], [-1e200])


def test_compare_predictions_sorts_and_handles_reordered_rows() -> None:
    base_rows = [
        ("2025-01-10", "SBER", "val", -3.0, -3.0),
        ("2025-01-11", "GAZP", "val", -2.5, -2.5),
    ]
    reordered_worse = [
        ("2025-01-11", "GAZP", "val", -2.5 + 5e-13, -2.0),
        ("2025-01-10", "SBER", "val", -3.0, -2.5),
    ]

    result = compare_predictions(
        {
            "b_tie": _pred_df(base_rows, extra_col=True),
            "worse": _pred_df(reordered_worse),
            "a_tie": _pred_df(base_rows),
        }
    )

    assert list(result["model"]) == ["a_tie", "b_tie", "worse"]
    assert list(result["split"]) == ["val", "val", "val"]
    assert list(result["n_rows"]) == [2, 2, 2]
    assert result.loc[0, "qlike"] == pytest.approx(0.0)
    assert result.loc[0, "rmse_log"] == pytest.approx(0.0)


def test_compare_predictions_validation_errors() -> None:
    with pytest.raises(ValueError, match="Нет прогнозов"):
        compare_predictions({})

    valid = _pred_df([("2025-01-10", "SBER", "test", -3.0, -2.9)])

    with pytest.raises(ValueError, match="отсутствуют столбцы"):
        compare_predictions({"m": valid.drop(columns=["y_pred_log"])})

    with pytest.raises(ValueError):
        compare_predictions(
            {"m": _pred_df([("10.01.2025", "SBER", "val", -3.0, -2.9)])}
        )

    with pytest.raises(ValueError, match="пустая таблица"):
        compare_predictions({"m": valid.iloc[0:0]})

    with pytest.raises(ValueError, match="пропущенные ключи"):
        compare_predictions(
            {"m": _pred_df([("2025-01-10", None, "val", -3.0, -2.9)])}  # type: ignore[list-item]
        )

    with pytest.raises(ValueError, match="дубли"):
        compare_predictions(
            {
                "m": _pred_df(
                    [
                        ("2025-01-10", "SBER", "val", -3.0, -2.9),
                        ("2025-01-10", "SBER", "val", -3.0, -2.8),
                    ]
                )
            }
        )

    with pytest.raises(ValueError, match="val и test"):
        compare_predictions(
            {"m": _pred_df([("2025-01-10", "SBER", "train", -3.0, -2.9)])}
        )

    with pytest.raises(ValueError, match="val и test"):
        compare_predictions(
            {
                "m": _pred_df(
                    [
                        ("2025-01-10", "SBER", "val", -3.0, -2.9),
                        ("2025-01-11", "SBER", "test", -3.0, -2.9),
                    ]
                )
            }
        )

    with pytest.raises(ValueError, match="набор наблюдений"):
        compare_predictions(
            {
                "m1": valid,
                "m2": _pred_df([("2025-01-10", "GAZP", "test", -3.0, -2.9)]),
            }
        )

    with pytest.raises(ValueError, match="значения таргета"):
        compare_predictions(
            {
                "m1": valid,
                "m2": _pred_df([("2025-01-10", "SBER", "test", -3.0 + 1e-9, -2.9)]),
            }
        )
