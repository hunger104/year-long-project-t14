"""Общие метрики команды для таргета y = ln(RMS будущих доходностей).

QLIKE считается по квадратам волатильности, но получает логарифмы:
v / v_pred = exp(2 * (y_true - y_pred)). Меньше обе метрики — лучше.
"""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


def _paired(
    y_true_log: ArrayLike, y_pred_log: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if (
        isinstance(y_true_log, pd.Series)
        and isinstance(y_pred_log, pd.Series)
        and not y_true_log.index.equals(y_pred_log.index)
    ):
        raise ValueError("У фактов и прогнозов разный порядок индексов.")
    actual = np.asarray(y_true_log, dtype=float)
    predicted = np.asarray(y_pred_log, dtype=float)
    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Нужны одномерные списки фактов и прогнозов.")
    if actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("Факты и прогнозы должны иметь одинаковую ненулевую длину.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError(
            "В фактах или прогнозах есть NaN/inf; проверьте общую выборку."
        )
    return actual, predicted


def volatility_to_log(volatility: ArrayLike) -> NDArray[np.float64]:
    """Для коллег, чьи модели выдают RMS, а не ln(RMS). Без годового масштаба."""
    values = np.asarray(volatility, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Нужен непустой одномерный список волатильностей.")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Волатильности должны быть конечными и строго положительными.")
    return np.log(values)


def qlike_log_vol(y_true_log: ArrayLike, y_pred_log: ArrayLike) -> float:
    """Средняя QLIKE = mean(v/v_pred - ln(v/v_pred) - 1), v = RMS**2.

    expm1(z) - z — та же формула, точнее около нулевой ошибки.
    Слишком большие ошибки не обрезаются и строки не удаляются молча.
    """
    actual, predicted = _paired(y_true_log, y_pred_log)
    try:
        with np.errstate(over="raise", invalid="raise"):
            log_ratio = 2 * (actual - predicted)
            score = float(np.mean(np.expm1(log_ratio) - log_ratio))
    except FloatingPointError as exc:
        raise ValueError(
            "Переполнение QLIKE: проверьте шкалу прогнозов и таргета."
        ) from exc
    if not np.isfinite(score):
        raise ValueError("QLIKE не конечна: проверьте прогнозы.")
    return score


def rmse_log_vol(y_true_log: ArrayLike, y_pred_log: ArrayLike) -> float:
    """RMSE непосредственно на логарифмах волатильности."""
    actual, predicted = _paired(y_true_log, y_pred_log)
    try:
        with np.errstate(over="raise", invalid="raise"):
            return float(np.sqrt(np.mean((actual - predicted) ** 2)))
    except FloatingPointError as exc:
        raise ValueError("Переполнение RMSE: проверьте шкалу прогнозов.") from exc


def evaluate_forecasts(
    y_true_log: ArrayLike, y_pred_log: ArrayLike
) -> dict[str, float]:
    """Одна и та же оценка для KNN, линейных моделей, HAR и EWMA."""
    return {
        "qlike": qlike_log_vol(y_true_log, y_pred_log),
        "rmse_log": rmse_log_vol(y_true_log, y_pred_log),
    }


def compare_predictions(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Сравнить {имя_модели: DataFrame} на строго одинаковых наблюдениях.

    Столбцы: trade_date, secid, split, y_true_log, y_pred_log.
    Одна таблица сравнения относится к одному split (val либо test).
    Разный порядок строк разрешён; разные ключи или факты — ошибка.
    Для таргета разрешена погрешность 1e-12 при сохранении CSV.
    """
    if not predictions:
        raise ValueError("Нет прогнозов для сравнения.")
    keys = ["trade_date", "secid", "split"]
    required = keys + ["y_true_log", "y_pred_log"]
    reference = None
    results = []
    for model_name, frame in predictions.items():
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f"{model_name}: отсутствуют столбцы {sorted(missing)}.")
        table = frame[required].copy()
        table["trade_date"] = pd.to_datetime(
            table["trade_date"], format="ISO8601", errors="raise"
        )
        if table.empty or table[keys].isna().any().any():
            raise ValueError(f"{model_name}: пустая таблица или пропущенные ключи.")
        if table.duplicated(keys).any():
            raise ValueError(f"{model_name}: дубли ключа дата + акция + split.")
        if table["split"].nunique() != 1 or table["split"].iloc[0] not in {
            "val",
            "test",
        }:
            raise ValueError(
                "Сравнивайте val и test отдельно; обучение не оцениваем здесь."
            )
        table = table.set_index(keys).sort_index()
        actual = table["y_true_log"].to_numpy(dtype=float)
        if reference is None:
            reference = table
        elif not table.index.equals(reference.index):
            raise ValueError(
                f"{model_name}: набор наблюдений отличается; сравнение нечестное."
            )
        elif not np.allclose(
            actual,
            reference["y_true_log"].to_numpy(dtype=float),
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError(
                f"{model_name}: значения таргета отличаются от общей таблицы."
            )
        results.append(
            {
                "model": model_name,
                "split": table.index.get_level_values("split")[0],
                "n_rows": len(table),
                **evaluate_forecasts(actual, table["y_pred_log"].to_numpy(dtype=float)),
            }
        )
    return (
        pd.DataFrame(results)
        .sort_values(["qlike", "rmse_log", "model"])
        .reset_index(drop=True)
    )
