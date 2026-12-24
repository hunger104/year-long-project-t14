"""Независимый пересчет признаков из очищенных цен.

Нужен для проверки файла признаков: формулы здесь написаны отдельно от кода
подготовки данных (на окнах numpy, а не на groupby-rolling), а ``features_as_of``
считает признаки только по строкам до даты включительно и этим показывает,
что будущие данные на признаки не влияют.

Ожидаемые столбцы цен: trade_date, secid, high, low, close, value, is_halted,
imoex_close и div (дивиденд, попавший на дату экс-отсечки).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from moex_ml.forecasting.schema import FEATURE_FIELDS

_Array = NDArray[np.float64]
_PRICE_COLUMNS = (
    "trade_date",
    "secid",
    "high",
    "low",
    "close",
    "value",
    "is_halted",
    "imoex_close",
    "div",
)


def _rolling(values: _Array, window: int, func: Callable[..., _Array]) -> _Array:
    """Статистика по последним ``window`` значениям; NaN, пока окно не накоплено."""
    out = np.full(len(values), np.nan)
    if len(values) >= window:
        out[window - 1 :] = func(sliding_window_view(values, window), axis=1)
    return out


def _ticker_features(frame: pd.DataFrame) -> pd.DataFrame:
    close = frame["close"].to_numpy(dtype=float)
    high = frame["high"].to_numpy(dtype=float)
    low = frame["low"].to_numpy(dtype=float)
    value = frame["value"].to_numpy(dtype=float)
    dividend = frame["div"].to_numpy(dtype=float)
    halted = frame["is_halted"].to_numpy(dtype=int) == 1

    previous = np.concatenate([[np.nan], close[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.log((close + dividend) / previous)
        ret = np.where(~np.isnan(previous) & halted, 0.0, raw)
        squared = ret**2
        parkinson = np.log(high / low) ** 2 / (4.0 * math.log(2.0))
        mean5 = _rolling(value, 5, np.mean)
        mean63 = _rolling(value, 63, np.mean)
        ratio = np.where(mean63 == 0.0, np.nan, mean5 / mean63)
        ratio = np.where(np.isfinite(ratio), ratio, np.nan)
        result = pd.DataFrame(
            {
                "secid": frame["secid"].to_numpy(),
                "trade_date": frame["trade_date"].to_numpy(),
                "ret_1d": ret,
                "ret_5d": _rolling(ret, 5, np.sum),
                "ret_21d": _rolling(ret, 21, np.sum),
                "vol_5d": np.sqrt(_rolling(squared, 5, np.mean)),
                "vol_21d": np.sqrt(_rolling(squared, 21, np.mean)),
                "vol_63d": np.sqrt(_rolling(squared, 63, np.mean)),
                "range_vol_21d": np.sqrt(_rolling(parkinson, 21, np.mean)),
                "drawdown_21d": close / _rolling(close, 21, np.max) - 1.0,
                "turnover_21d": _rolling(value, 21, np.mean),
                "turnover_ratio_5_63": ratio,
            }
        )
    return result


def _imoex_features(prices: pd.DataFrame) -> pd.DataFrame:
    index = prices.drop_duplicates("trade_date").sort_values("trade_date")[
        ["trade_date", "imoex_close"]
    ]
    level = index["imoex_close"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.log(level / np.concatenate([[np.nan], level[:-1]]))
        vol = np.sqrt(_rolling(ret**2, 21, np.mean))
    return pd.DataFrame(
        {
            "trade_date": index["trade_date"].to_numpy(),
            "imoex_ret_1d": ret,
            "imoex_vol_21d": vol,
        }
    )


def recompute_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Пересчитать 12 признаков для всех акций и дат; ключ (secid, trade_date)."""
    missing = [c for c in _PRICE_COLUMNS if c not in prices.columns]
    if missing:
        raise ValueError(f"В ценах нет столбцов: {missing}")
    ordered = prices.sort_values(["secid", "trade_date"]).reset_index(drop=True)
    parts = [
        _ticker_features(group) for _, group in ordered.groupby("secid", sort=True)
    ]
    combined = pd.concat(parts, ignore_index=True)
    combined = combined.merge(_imoex_features(ordered), on="trade_date", how="left")
    return combined[["secid", "trade_date", *FEATURE_FIELDS]]


def features_as_of(prices: pd.DataFrame, secid: str, as_of: pd.Timestamp) -> pd.Series:
    """Признаки на дату ``as_of`` по строкам не позже этой даты."""
    known = prices[prices["trade_date"] <= as_of]
    table = recompute_features(known[known["secid"] == secid])
    row = table[table["trade_date"] == as_of]
    if len(row) != 1:
        raise ValueError(f"Нет строки {secid} на {as_of.date()}")
    return row.iloc[0]


def compare_tables(
    expected: pd.DataFrame,
    recomputed: pd.DataFrame,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> dict[str, object]:
    """Сравнить файл признаков с пересчетом: NaN в тех же местах, значения в допуске."""
    keys = ["secid", "trade_date"]
    left = expected[[*keys, *FEATURE_FIELDS]].sort_values(keys).reset_index(drop=True)
    right = (
        recomputed[[*keys, *FEATURE_FIELDS]].sort_values(keys).reset_index(drop=True)
    )
    if len(left) != len(right) or not left[keys].equals(right[keys]):
        raise ValueError("Ключи (secid, trade_date) в таблицах не совпадают.")
    report: dict[str, object] = {"rows": len(left)}
    per_field: dict[str, dict[str, float | int]] = {}
    for name in FEATURE_FIELDS:
        a = left[name].to_numpy(dtype=float)
        b = right[name].to_numpy(dtype=float)
        nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
        both = ~np.isnan(a) & ~np.isnan(b)
        diff = np.abs(a[both] - b[both])
        bad = int((diff > atol + rtol * np.abs(b[both])).sum())
        per_field[name] = {
            "max_abs_diff": float(diff.max()) if diff.size else 0.0,
            "nan_mismatch": nan_mismatch,
            "out_of_tolerance": bad,
        }
    report["per_field"] = per_field
    report["ok"] = all(
        v["nan_mismatch"] == 0 and v["out_of_tolerance"] == 0
        for v in per_field.values()
    )
    return report


def truncation_check(
    prices: pd.DataFrame,
    expected: pd.DataFrame,
    samples: Iterable[tuple[str, pd.Timestamp]],
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> dict[str, object]:
    """Для выбранных (акция, дата) проверить, что без будущих данных признаки те же."""
    indexed = expected.set_index(["secid", "trade_date"])
    checked = 0
    failures: list[str] = []
    for secid, as_of in samples:
        got = features_as_of(prices, secid, as_of)
        want = indexed.loc[(secid, as_of)]
        for name in FEATURE_FIELDS:
            a, b = float(got[name]), float(want[name])
            same = (math.isnan(a) and math.isnan(b)) or abs(a - b) <= atol + rtol * abs(
                b
            )
            if not same:
                failures.append(f"{secid} {as_of.date()} {name}: {a} против {b}")
        checked += 1
    return {"checked_points": checked, "failures": failures[:20], "ok": not failures}
