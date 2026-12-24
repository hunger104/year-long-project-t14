"""Проверка независимого пересчета признаков на маленьких синтетических данных."""

import math

import numpy as np
import pandas as pd
import pytest

from moex_ml.forecasting import FEATURE_FIELDS
from moex_ml.forecasting.feature_audit import (
    compare_tables,
    features_as_of,
    recompute_features,
    truncation_check,
)

N_DAYS = 90


def make_prices() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-01", periods=N_DAYS)
    index_level = 3000 * np.exp(np.cumsum(rng.normal(0, 0.008, N_DAYS)))
    frames = []
    for secid, flat in (("AAA", False), ("BBB", True)):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, N_DAYS)))
        high = close * (1 + rng.uniform(0.001, 0.02, N_DAYS))
        low = close * (1 - rng.uniform(0.001, 0.02, N_DAYS))
        value = rng.uniform(1e8, 5e8, N_DAYS)
        halted = np.zeros(N_DAYS, dtype=int)
        dividend = np.zeros(N_DAYS)
        if flat:  # остановка торгов: цена стоит, оборота нет
            close[40:45] = close[39]
            high[40:45] = low[40:45] = close[39]
            high[40:45] *= 1.0001
            value[40:45] = 0.0
            halted[40:45] = 1
        else:
            dividend[50] = 2.0
        frames.append(
            pd.DataFrame(
                {
                    "trade_date": dates,
                    "secid": secid,
                    "high": high,
                    "low": low,
                    "close": close,
                    "value": value,
                    "is_halted": halted,
                    "imoex_close": index_level,
                    "div": dividend,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def naive_features(prices: pd.DataFrame, secid: str, i: int) -> dict[str, float]:
    """Те же формулы обычными циклами Python для строки с номером i."""
    t = prices[prices["secid"] == secid].reset_index(drop=True)
    close, dividend, halted = t["close"], t["div"], t["is_halted"]

    def ret(k: int) -> float:
        if halted[k] == 1:
            return 0.0
        return math.log((close[k] + dividend[k]) / close[k - 1])

    def rms(k: int, w: int) -> float:
        return math.sqrt(sum(ret(j) ** 2 for j in range(k - w + 1, k + 1)) / w)

    park = [
        math.log(t["high"][j] / t["low"][j]) ** 2 / (4 * math.log(2))
        for j in range(len(t))
    ]
    level = t["imoex_close"]
    ix_ret = lambda k: math.log(level[k] / level[k - 1])  # noqa: E731
    mean_value = lambda a, b: sum(t["value"][a : b + 1]) / (b - a + 1)  # noqa: E731
    return {
        "ret_1d": ret(i),
        "ret_5d": sum(ret(j) for j in range(i - 4, i + 1)),
        "ret_21d": sum(ret(j) for j in range(i - 20, i + 1)),
        "vol_5d": rms(i, 5),
        "vol_21d": rms(i, 21),
        "vol_63d": rms(i, 63),
        "range_vol_21d": math.sqrt(sum(park[i - 20 : i + 1]) / 21),
        "drawdown_21d": close[i] / max(close[i - 20 : i + 1]) - 1.0,
        "turnover_21d": mean_value(i - 20, i),
        "turnover_ratio_5_63": mean_value(i - 4, i) / mean_value(i - 62, i),
        "imoex_ret_1d": ix_ret(i),
        "imoex_vol_21d": math.sqrt(
            sum(ix_ret(j) ** 2 for j in range(i - 20, i + 1)) / 21
        ),
    }


def test_recompute_matches_naive_loops() -> None:
    prices = make_prices()
    table = recompute_features(prices)
    assert list(table.columns) == ["secid", "trade_date", *FEATURE_FIELDS]
    for secid in ("AAA", "BBB"):
        rows = table[table["secid"] == secid].reset_index(drop=True)
        for i in (63, 70, 85, N_DAYS - 1):  # включая окна с остановкой и дивидендом
            want = naive_features(prices, secid, i)
            for name in FEATURE_FIELDS:
                assert rows.loc[i, name] == pytest.approx(
                    want[name], rel=1e-10, abs=1e-14
                ), (secid, i, name)


def test_window_is_nan_until_enough_history() -> None:
    table = recompute_features(make_prices())
    rows = table[table["secid"] == "AAA"].reset_index(drop=True)
    assert rows["ret_1d"].isna().sum() == 1
    assert rows["vol_5d"].isna().sum() == 5
    assert rows["vol_21d"].isna().sum() == 21
    assert rows["vol_63d"].isna().sum() == 63
    assert rows["imoex_vol_21d"].isna().sum() == 21


def test_features_do_not_depend_on_future_rows() -> None:
    prices = make_prices()
    date = prices["trade_date"].unique()[70]
    before = features_as_of(prices, "AAA", pd.Timestamp(date))
    changed = prices.copy()
    future = changed["trade_date"] > date
    changed.loc[future, ["close", "high", "low", "value", "imoex_close"]] *= 5.0
    after = features_as_of(changed, "AAA", pd.Timestamp(date))
    assert before[list(FEATURE_FIELDS)].equals(after[list(FEATURE_FIELDS)])
    # а изменение прошлого признаки меняет (проверка не пустая)
    past = prices.copy()
    mask = (past["secid"] == "AAA") & (
        past["trade_date"] == prices["trade_date"].unique()[68]
    )
    past.loc[mask, "close"] *= 1.2
    moved = features_as_of(past, "AAA", pd.Timestamp(date))
    assert moved["ret_5d"] != before["ret_5d"]


def test_truncation_check_and_compare_tables_detect_problems() -> None:
    prices = make_prices()
    table = recompute_features(prices)
    points = [
        ("AAA", table["trade_date"].iloc[80]),
        ("BBB", table["trade_date"].iloc[85]),
    ]
    assert compare_tables(table, table.copy())["ok"]
    assert truncation_check(prices, table, points)["ok"]

    broken = table.copy()
    broken.loc[(broken["secid"] == "AAA") & broken["vol_21d"].notna(), "vol_21d"] *= (
        1.01
    )
    assert not compare_tables(table, broken)["ok"]
    nan_shift = table.copy()
    nan_shift.loc[100, "vol_5d"] = np.nan
    assert not compare_tables(table, nan_shift)["ok"]
    wrong = table.set_index(["secid", "trade_date"])
    wrong.loc[("AAA", points[0][1]), "ret_5d"] += 1.0
    assert not truncation_check(prices, wrong.reset_index(), points)["ok"]
