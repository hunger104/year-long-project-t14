"""Tests for MOEX data cleaning, gap filling, ticker stitching, and ML prep."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from moex_ml.data_prep import (
    CONVERSION_FACTORS,
    MODEL_FEATURES,
    build_model_dataset,
    build_trading_calendar,
    prepare_clean_prices,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_row(
    trade_date: str,
    secid: str,
    close: float | None,
    volume: float = 1000.0,
) -> dict[str, object]:
    if close is None:
        return {
            "trade_date": trade_date,
            "boardid": "TQBR",
            "secid": secid,
            "open": np.nan,
            "high": np.nan,
            "low": np.nan,
            "close": np.nan,
            "volume": 0,
            "value": 0.0,
            "numtrades": 0,
        }
    return {
        "trade_date": trade_date,
        "boardid": "TQBR",
        "secid": secid,
        "open": close * 0.99,
        "high": close * 1.01,
        "low": close * 0.98,
        "close": close,
        "volume": volume,
        "value": close * volume,
        "numtrades": 100,
    }


def test_calendar_excludes_exchange_holidays_and_tracks_2022_pause() -> None:
    dates = ["2022-01-06", "2022-01-07", "2022-02-25", "2022-03-24", "2022-03-25"]
    imoex = pd.DataFrame(
        {"trade_date": dates, "index_code": "IMOEX", "close": [3750.0] * len(dates)}
    )
    prices = pd.DataFrame(
        [
            _make_row("2022-01-06", "SBER", 290.0),
            _make_row("2022-01-07", "SBER", None),
            _make_row("2022-02-25", "SBER", 130.0),
            # Exchange closure dates present in raw prices_daily.csv but not imoex.
            _make_row("2022-02-28", "SBER", None),
            _make_row("2022-03-01", "SBER", None),
            _make_row("2022-03-24", "SBER", 136.0),
            _make_row("2022-03-25", "SBER", 132.0),
        ]
    )
    cal = build_trading_calendar(imoex=imoex, prices=prices)
    assert pd.Timestamp("2022-01-07") not in set(cal["trade_date"])
    assert len(cal) == 4
    reopen_row = cal.loc[cal["trade_date"] == pd.Timestamp("2022-03-24")].iloc[0]
    assert reopen_row["market_gap_days"] == 2


def test_ipo_trimming_and_redomiciliation_stitch_with_conversion() -> None:
    cal_dates = [
        d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-11-28", periods=8)
    ]
    imoex = pd.DataFrame(
        {
            "trade_date": cal_dates,
            "index_code": "IMOEX",
            "close": np.linspace(2600.0, 2700.0, len(cal_dates)),
        }
    )
    universe = pd.DataFrame(
        [
            {"secid": "ENPG", "sector": "металлы", "is_pref": 0},
            {"secid": "RAGR", "sector": "потреб", "is_pref": 0},
        ]
    )
    # ENPG has 2 pre-IPO empty rows before first trade on day index 2.
    # RAGR starts trading only on day index 5; days 3..4 have NO rows in either file.
    prices = pd.DataFrame(
        [
            _make_row(cal_dates[0], "ENPG", None),
            _make_row(cal_dates[1], "ENPG", None),
            *[_make_row(d, "ENPG", 400.0 + i) for i, d in enumerate(cal_dates[2:])],
            *[_make_row(d, "RAGR", 216.34 + i) for i, d in enumerate(cal_dates[5:])],
        ]
    )
    # AGRO trades on days 0..2, then has trailing NaN rows that stop before RAGR.
    old_prices = pd.DataFrame(
        [
            _make_row(cal_dates[0], "AGRO", 1080.0, volume=100.0),
            _make_row(cal_dates[1], "AGRO", 1082.0, volume=100.0),
            _make_row(cal_dates[2], "AGRO", 1083.8, volume=100.0),
            _make_row(cal_dates[3], "AGRO", None),
        ]
    )
    splits = pd.DataFrame(columns=["tradedate", "secid", "before", "after"])

    clean = prepare_clean_prices(
        universe=universe,
        imoex=imoex,
        prices=prices,
        splits=splits,
        old_prices=old_prices,
    )

    assert not clean.isna().any().any()

    enpg = clean[clean["secid"] == "ENPG"].reset_index(drop=True)
    assert enpg["trade_date"].iloc[0] == pd.Timestamp(cal_dates[2])
    assert len(enpg) == len(cal_dates) - 2

    ragr = clean[clean["secid"] == "RAGR"].reset_index(drop=True)
    assert len(ragr) == len(cal_dates)
    k = CONVERSION_FACTORS["AGRO"]
    assert np.isclose(ragr.loc[2, "close"], 1083.8 * k)
    assert np.isclose(ragr.loc[2, "volume"], 100.0 / k)
    assert ragr.loc[2, "is_old_ticker"] == 1
    assert ragr.loc[2, "source_secid"] == "AGRO"
    # Days 3 and 4 were reindexed & flat-filled as redomiciliation halt.
    for halt_idx in (3, 4):
        assert ragr.loc[halt_idx, "is_halted"] == 1
        assert ragr.loc[halt_idx, "halt_reason"] == "redomiciliation"
        assert np.isclose(ragr.loc[halt_idx, "close"], 1083.8 * k)
        assert np.isclose(ragr.loc[halt_idx, "open"], ragr.loc[halt_idx, "close"])
        assert ragr.loc[halt_idx, "volume"] == 0.0
    # Day 5 is reopening day bridging 2 halted days.
    assert ragr.loc[5, "is_reopen"] == 1
    assert ragr.loc[5, "halt_span_days"] == 2
    assert ragr.loc[5, "is_old_ticker"] == 0


def test_overlapping_old_and_new_valid_trades_raise() -> None:
    dates = ["2024-07-08", "2024-07-09"]
    imoex = pd.DataFrame(
        {"trade_date": dates, "index_code": "IMOEX", "close": [3000.0, 3010.0]}
    )
    universe = pd.DataFrame([{"secid": "YDEX", "sector": "it", "is_pref": 0}])
    prices = pd.DataFrame([_make_row("2024-07-08", "YDEX", 4100.0)])
    old_prices = pd.DataFrame([_make_row("2024-07-09", "YNDX", 4050.0)])
    splits = pd.DataFrame(columns=["tradedate", "secid", "before", "after"])

    with pytest.raises(ValueError, match="overlaps"):
        prepare_clean_prices(
            universe=universe,
            imoex=imoex,
            prices=prices,
            splits=splits,
            old_prices=old_prices,
        )


def test_split_adjustment_and_model_dataset_no_leakage() -> None:
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-10-02", periods=140)]
    imoex = pd.DataFrame(
        {
            "trade_date": dates,
            "index_code": "IMOEX",
            "close": 3000.0 * np.exp(np.cumsum(np.full(len(dates), 0.001))),
        }
    )
    universe = pd.DataFrame(
        [
            {"secid": "SBER", "sector": "финансы", "is_pref": 0},
            {"secid": "TRNFP", "sector": "нефть", "is_pref": 1},
        ]
    )

    # 100:1 split on index 75, preceded by 2-day split halt at indices 73, 74.
    rows = [_make_row(d, "SBER", 250.0 * (1.001**i)) for i, d in enumerate(dates)]
    for i, d in enumerate(dates):
        if i in (73, 74):
            rows.append(_make_row(d, "TRNFP", None))
        elif i < 73:
            rows.append(_make_row(d, "TRNFP", 150000.0 * (1.002**i)))
        else:
            pre_price = 150000.0 * (1.002**72)
            post_price = (pre_price / 100.0) * (1.002 ** (i - 74))
            rows.append(_make_row(d, "TRNFP", post_price))
    prices = pd.DataFrame(rows)
    splits = pd.DataFrame(
        [{"tradedate": dates[75], "secid": "TRNFP", "before": 1, "after": 100}]
    )
    dividends = pd.DataFrame(
        [
            {
                "secid": "TRNFP",
                "registry_close_date": dates[50],
                "is_forecast": 0,
                "div": 100.0,
            }
        ]
    )

    clean = prepare_clean_prices(
        universe=universe, imoex=imoex, prices=prices, splits=splits
    )
    trnfp = clean[clean["secid"] == "TRNFP"].reset_index(drop=True)
    assert trnfp.loc[73, "halt_reason"] == "split"
    assert trnfp.loc[74, "halt_reason"] == "split"
    assert trnfp.loc[75, "is_reopen"] == 1
    assert trnfp.loc[75, "halt_span_days"] == 2

    model_df = build_model_dataset(
        clean_prices=clean,
        dividends=dividends,
        horizon=21,
        train_end=dates[90],
        val_end=dates[115],
    )
    m_trnfp = model_df[model_df["secid"] == "TRNFP"].reset_index(drop=True)
    # No fake -99% split crash on day 75.
    assert abs(m_trnfp.loc[75, "ret_1d"]) < 0.05
    # Dividend mapped on ex-date under T+1 (>= 2023-09-01), i.e., dates[50] itself.
    assert m_trnfp.loc[50, "div"] == 100.0
    # Halted days, halt-crossing target windows, and gap rows are excluded.
    assert m_trnfp.loc[72, "is_trainable"] == 0
    assert m_trnfp.loc[73, "is_trainable"] == 0
    assert m_trnfp.loc[74, "is_trainable"] == 0
    assert m_trnfp.loc[75, "reopen_in_past_21d"] == 1
    assert m_trnfp.loc[75, "is_clean_window"] == 0
    assert (model_df.loc[model_df["split"] == "gap", "is_trainable"] == 0).all()

    trainable = model_df[model_df["is_trainable"] == 1]
    assert not trainable.empty
    assert (trainable["halt_days_in_target_21d"] == 0).all()
    assert (trainable["reopen_in_target_21d"] == 0).all()
    assert np.isfinite(trainable[MODEL_FEATURES]).all().all()
    assert np.isfinite(trainable["target_vol_21d"]).all()


def test_real_repository_dataset_invariants() -> None:
    raw_dir = ROOT / "data" / "raw"
    req = [
        raw_dir / "imoex_daily.csv",
        raw_dir / "prices_daily.csv",
        raw_dir / "prices_old_tickers.csv",
        raw_dir / "splits.csv",
        raw_dir / "dividends.csv",
        ROOT / "config" / "universe.csv",
    ]
    if not all(p.exists() for p in req):
        pytest.skip("Raw MOEX CSV files are not present in data/raw.")

    clean = prepare_clean_prices(
        universe=pd.read_csv(ROOT / "config" / "universe.csv"),
        imoex=pd.read_csv(raw_dir / "imoex_daily.csv"),
        prices=pd.read_csv(raw_dir / "prices_daily.csv"),
        splits=pd.read_csv(raw_dir / "splits.csv"),
        old_prices=pd.read_csv(raw_dir / "prices_old_tickers.csv"),
    )
    assert not clean.isna().any().any()
    assert clean["secid"].nunique() == 44
    assert pd.Timestamp("2022-01-07") not in set(clean["trade_date"])

    model_df = build_model_dataset(
        clean_prices=clean,
        dividends=pd.read_csv(raw_dir / "dividends.csv"),
    )
    trainable = model_df[model_df["is_trainable"] == 1]
    clean_win = model_df[model_df["is_clean_window"] == 1]
    assert np.isfinite(trainable[MODEL_FEATURES]).all().all()
    assert np.isfinite(trainable["target_vol_21d"]).all()
    assert (trainable["halt_days_in_target_21d"] == 0).all()
    assert (trainable["reopen_in_target_21d"] == 0).all()
    assert (clean_win["halt_days_in_past_21d"] == 0).all()
    assert (clean_win["reopen_in_past_21d"] == 0).all()
    assert set(trainable["split"].unique()) == {"train", "val", "test"}
