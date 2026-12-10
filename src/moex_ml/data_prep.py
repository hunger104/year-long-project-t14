"""Data cleaning, calendar alignment, ticker stitching, and gap filling."""

from __future__ import annotations

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

OLD_TO_NEW_TICKER: dict[str, str] = {
    "YNDX": "YDEX",
    "TCSG": "T",
    "FIVE": "X5",
    "HHRU": "HEAD",
    "AGRO": "RAGR",
    "MAIL": "VKCO",
    "CIAN": "CNRU",
}

# Multiplier to convert old-ticker prices into new-ticker share units.
# AGRO GDRs converted to RAGR ordinary shares at 1 GDR = 7.0135 shares.
CONVERSION_FACTORS: dict[str, float] = {
    "AGRO": 1.0 / 7.0135,
}

HALT_2022_START = pd.Timestamp("2022-02-28")
HALT_2022_END = pd.Timestamp("2022-03-23")
MARKET_CLOSURE_2022_DAYS = 16
T1_SETTLEMENT_FROM = pd.Timestamp("2023-09-01")

# Known same-ticker redomiciliation / restructuring halts (inclusive bounds).
KNOWN_REDOMICILIATION_HALTS: list[tuple[str, str, str]] = [
    ("RUAL", "2020-09-22", "2020-09-25"),
    ("VKCO", "2023-09-19", "2023-10-19"),
    ("T", "2024-02-16", "2024-03-15"),
    ("MDMG", "2024-05-23", "2024-06-14"),
    ("OZON", "2025-09-23", "2025-11-10"),
]

# Known regulatory / exchange-imposed suspensions (inclusive bounds).
KNOWN_REGULATORY_HALTS: list[tuple[str, str, str]] = [
    ("UGLD", "2025-07-07", "2025-07-11"),
]

MODEL_FEATURES: list[str] = [
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "vol_5d",
    "vol_21d",
    "vol_63d",
    "range_vol_21d",
    "drawdown_21d",
    "turnover_21d",
    "turnover_ratio_5_63",
    "imoex_ret_1d",
    "imoex_vol_21d",
]


def _normalize_dates(df: pd.DataFrame, col: str) -> pd.DataFrame:
    out = df.copy()
    out[col] = pd.to_datetime(out[col])
    return out


def build_trading_calendar(
    imoex: pd.DataFrame,
    prices: pd.DataFrame,
    old_prices: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the active TQBR equity trading calendar aligned with IMOEX.

    Excludes dates where IMOEX was closed (e.g. 2022-02-28..2022-03-23) as well as
    exchange-wide equity holidays where zero stocks traded (2022-01-07).
    """
    ix = _normalize_dates(imoex, "trade_date")[["trade_date", "close"]].rename(
        columns={"close": "imoex_close"}
    )
    if ix["trade_date"].duplicated().any():
        raise ValueError("Duplicate trade_date values found in imoex.")

    px = _normalize_dates(prices, "trade_date")
    frames = [px]
    if old_prices is not None and not old_prices.empty:
        frames.append(_normalize_dates(old_prices, "trade_date"))
    combined = pd.concat(frames, ignore_index=True)

    active_dates = set(
        combined.loc[
            combined["close"].notna() & (combined["volume"] > 0), "trade_date"
        ]
    )
    cal = ix[ix["trade_date"].isin(active_dates)].sort_values("trade_date")
    cal = cal.reset_index(drop=True)
    if cal.empty:
        raise ValueError("No overlapping active trading dates in imoex and prices.")

    # Count closed market weekdays bridged by the Feb-Mar 2022 trading suspension.
    raw_halt_dates = sorted(
        {
            d
            for d in combined["trade_date"].unique()
            if HALT_2022_START <= d <= HALT_2022_END
        }
    )
    closure_days = len(raw_halt_dates) if raw_halt_dates else MARKET_CLOSURE_2022_DAYS

    prev_dates = cal["trade_date"].shift(1)
    crosses_2022_halt = (prev_dates < HALT_2022_START) & (
        cal["trade_date"] > HALT_2022_END
    )
    cal["market_gap_days"] = np.where(crosses_2022_halt, closure_days, 0).astype(int)
    return cal


def _classify_halt_reason(
    secid: str,
    block_dates: pd.Series,
    reopen_date: pd.Timestamp | None,
    split_dates: set[pd.Timestamp],
    crosses_ticker_switch: bool,
) -> str:
    block_start = block_dates.min()
    block_end = block_dates.max()

    if block_start == pd.Timestamp("2022-03-24"):
        return "halt_2022_reopen"
    if reopen_date is not None and reopen_date in split_dates:
        return "split"
    if crosses_ticker_switch:
        return "redomiciliation"
    for r_secid, r_start, r_end in KNOWN_REDOMICILIATION_HALTS:
        if (
            secid == r_secid
            and block_start >= pd.Timestamp(r_start)
            and block_end <= pd.Timestamp(r_end)
        ):
            return "redomiciliation"
    for r_secid, r_start, r_end in KNOWN_REGULATORY_HALTS:
        if (
            secid == r_secid
            and block_start >= pd.Timestamp(r_start)
            and block_end <= pd.Timestamp(r_end)
        ):
            return "regulatory_halt"
    return "trading_halt"


def _prepare_single_ticker(
    secid: str,
    sector: str,
    is_pref: int,
    cur_prices: pd.DataFrame,
    old_prices: pd.DataFrame | None,
    old_ticker: str | None,
    ticker_splits: pd.DataFrame,
    cal: pd.DataFrame,
) -> pd.DataFrame:
    cal_dates = cal["trade_date"]
    active_set = set(cal_dates)

    cur = cur_prices[cur_prices["trade_date"].isin(active_set)].copy()
    cur["source_secid"] = secid
    cur["is_old_ticker"] = 0
    cur["conv_factor"] = 1.0

    valid_cur = cur[cur["close"].notna() & (cur["volume"] > 0)]
    if valid_cur.empty:
        raise ValueError(f"No valid trading rows found for ticker {secid}.")
    first_cur_valid = valid_cur["trade_date"].min()

    if old_prices is not None and old_ticker is not None and not old_prices.empty:
        g_old = old_prices[
            (old_prices["secid"] == old_ticker)
            & old_prices["trade_date"].isin(active_set)
            & old_prices["close"].notna()
            & (old_prices["volume"] > 0)
        ].copy()
        if not g_old.empty:
            if g_old["trade_date"].max() >= first_cur_valid:
                raise ValueError(
                    f"Old ticker {old_ticker} overlaps {secid} on or after "
                    f"{first_cur_valid.date()}."
                )
            g_old["source_secid"] = old_ticker
            g_old["is_old_ticker"] = 1
            g_old["conv_factor"] = CONVERSION_FACTORS.get(old_ticker, 1.0)
            cur_active = cur[cur["trade_date"] >= first_cur_valid].copy()
            combined = pd.concat([g_old, cur_active], ignore_index=True)
        else:
            combined = cur[cur["trade_date"] >= first_cur_valid].copy()
    else:
        combined = cur[cur["trade_date"] >= first_cur_valid].copy()

    combined = combined.sort_values("trade_date").reset_index(drop=True)
    first_trade = combined.loc[
        combined["close"].notna() & (combined["volume"] > 0), "trade_date"
    ].min()
    combined = combined[combined["trade_date"] >= first_trade].copy()

    # Apply official splits (before -> after) and conversion factors to prices/volume.
    combined["split_factor"] = 1.0
    for split_row in ticker_splits.itertuples():
        mask = combined["trade_date"] < split_row.tradedate
        combined.loc[mask, "split_factor"] *= split_row.before / split_row.after

    combined["adj_factor"] = combined["conv_factor"] * combined["split_factor"]
    for col in ("open", "high", "low", "close"):
        combined[col] = combined[col] * combined["adj_factor"]
    combined["volume"] = combined["volume"] / combined["adj_factor"]

    # Reindex to a contiguous trading calendar from first_trade to calendar end.
    sub_cal = cal_dates[cal_dates >= first_trade]
    panel = (
        combined.set_index("trade_date")
        .reindex(sub_cal)
        .reset_index()
        .rename(columns={"index": "trade_date"})
    )

    is_halted = (panel["close"].isna() | (panel["volume"].fillna(0) == 0)).astype(int)
    panel["is_halted"] = is_halted
    panel["secid"] = secid
    panel["boardid"] = "TQBR"
    panel["sector"] = sector
    panel["is_pref"] = int(is_pref)

    panel["volume"] = np.where(is_halted == 1, 0.0, panel["volume"].fillna(0.0))
    panel["value"] = np.where(is_halted == 1, 0.0, panel["value"].fillna(0.0))
    panel["numtrades"] = np.where(
        is_halted == 1, 0, panel["numtrades"].fillna(0)
    ).astype(int)

    # Preserve provenance and adjustment factor across filled halt days.
    panel["source_secid"] = panel["source_secid"].ffill()
    panel["is_old_ticker"] = (panel["source_secid"] != secid).astype(int)
    panel["adj_factor"] = panel["adj_factor"].ffill()

    # Flat-fill OHLC prices on halted days using the last adjusted close.
    panel["close"] = panel["close"].ffill()
    for col in ("open", "high", "low"):
        panel[col] = np.where(is_halted == 1, panel["close"], panel[col])

    # Compute halt metadata: halt_reason, is_reopen, halt_span_days, halt_2022.
    panel = panel.merge(
        cal[["trade_date", "imoex_close", "market_gap_days"]],
        on="trade_date",
        how="left",
    )
    panel["halt_reason"] = "none"
    panel["is_reopen"] = 0
    panel["halt_span_days"] = 0

    split_dates = set(ticker_splits["tradedate"])
    halt_mask = panel["is_halted"] == 1
    if halt_mask.any():
        block_ids = (halt_mask != halt_mask.shift(fill_value=False)).cumsum()
        for _, grp in panel[halt_mask].groupby(block_ids[halt_mask]):
            last_idx = int(grp.index[-1])
            next_idx = last_idx + 1
            reopen_dt: pd.Timestamp | None = None
            crosses_switch = False
            if next_idx < len(panel):
                reopen_dt = panel.loc[next_idx, "trade_date"]
                prev_src = panel.loc[grp.index[0], "source_secid"]
                next_src = panel.loc[next_idx, "source_secid"]
                crosses_switch = prev_src != next_src
            reason = _classify_halt_reason(
                secid=secid,
                block_dates=grp["trade_date"],
                reopen_date=reopen_dt,
                split_dates=split_dates,
                crosses_ticker_switch=crosses_switch,
            )
            panel.loc[grp.index, "halt_reason"] = reason
            if next_idx < len(panel) and panel.loc[next_idx, "is_halted"] == 0:
                gap_extra = int(panel.loc[grp.index[0], "market_gap_days"])
                panel.loc[next_idx, "is_reopen"] = 1
                panel.loc[next_idx, "halt_span_days"] = len(grp) + gap_extra

    # Also mark reopening on the first trading day after the 2022 market-wide closure.
    m22_reopen = (panel["market_gap_days"] > 0) & (panel["is_halted"] == 0)
    panel.loc[m22_reopen, "is_reopen"] = 1
    panel.loc[m22_reopen, "halt_span_days"] = (
        panel.loc[m22_reopen, "halt_span_days"]
        + panel.loc[m22_reopen, "market_gap_days"]
    )

    # Set halt_2022 flag from 2022-03-24 through first active trade after 2022-03-23.
    panel["halt_2022"] = 0
    if first_trade < HALT_2022_START:
        after_2022 = panel.loc[
            (panel["trade_date"] > HALT_2022_END) & (panel["is_halted"] == 0),
            "trade_date",
        ]
        if not after_2022.empty:
            first_after_2022 = after_2022.min()
            panel["halt_2022"] = (
                (panel["trade_date"] > HALT_2022_END)
                & (panel["trade_date"] <= first_after_2022)
            ).astype(int)

    cols = [
        "trade_date",
        "secid",
        "source_secid",
        "boardid",
        "sector",
        "is_pref",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "value",
        "numtrades",
        "imoex_close",
        "adj_factor",
        "is_old_ticker",
        "is_halted",
        "halt_reason",
        "is_reopen",
        "halt_span_days",
        "halt_2022",
    ]
    return panel[cols]


def prepare_clean_prices(
    universe: pd.DataFrame,
    imoex: pd.DataFrame,
    prices: pd.DataFrame,
    splits: pd.DataFrame,
    old_prices: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Create a gap-filled, split-adjusted, stitched panel dataset for all tickers."""
    cal = build_trading_calendar(imoex=imoex, prices=prices, old_prices=old_prices)
    px = _normalize_dates(prices, "trade_date")
    sp = _normalize_dates(splits, "tradedate")
    old_px = (
        _normalize_dates(old_prices, "trade_date")
        if old_prices is not None and not old_prices.empty
        else None
    )

    new_to_old = {v: k for k, v in OLD_TO_NEW_TICKER.items()}
    cal_start, cal_end = cal["trade_date"].min(), cal["trade_date"].max()

    frames: list[pd.DataFrame] = []
    for urow in universe.sort_values("secid").itertuples():
        secid = str(urow.secid)
        old_ticker = new_to_old.get(secid)
        match_secids = [secid, old_ticker] if old_ticker else [secid]
        cur_px = px[px["secid"] == secid]
        ticker_sp = sp[
            sp["secid"].isin(match_secids) & sp["tradedate"].between(cal_start, cal_end)
        ]
        frames.append(
            _prepare_single_ticker(
                secid=secid,
                sector=str(urow.sector),
                is_pref=int(urow.is_pref),
                cur_prices=cur_px,
                old_prices=old_px,
                old_ticker=old_ticker,
                ticker_splits=ticker_sp,
                cal=cal,
            )
        )

    result = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["secid", "trade_date"])
        .reset_index(drop=True)
    )
    _validate_clean_prices(result, cal)
    return result


def _validate_clean_prices(df: pd.DataFrame, cal: pd.DataFrame) -> None:
    if df.isna().any().any():
        bad = df.isna().sum()
        raise ValueError(f"Nulls remain in clean prices: {bad[bad > 0].to_dict()}")
    if df.duplicated(subset=["trade_date", "secid"]).any():
        raise ValueError("Duplicate (trade_date, secid) rows in clean prices.")
    if (df["close"] <= 0).any() or (df["imoex_close"] <= 0).any():
        raise ValueError("Non-positive close or imoex_close found.")
    ohlc_ok = (
        (df["low"] <= df["open"]).all()
        and (df["open"] <= df["high"]).all()
        and (df["low"] <= df["close"]).all()
        and (df["close"] <= df["high"]).all()
    )
    if not ohlc_ok:
        raise ValueError("OHLC consistency check failed (low <= open/close <= high).")

    cal_idx = {d: i for i, d in enumerate(cal["trade_date"])}
    max_idx = len(cal) - 1
    for secid, grp in df.groupby("secid", sort=False):
        first_idx = cal_idx[grp["trade_date"].iloc[0]]
        expected_len = max_idx - first_idx + 1
        if len(grp) != expected_len:
            raise ValueError(
                f"Contiguity check failed for {secid}: "
                f"expected {expected_len} rows, got {len(grp)}."
            )


def _map_dividends(
    clean_prices: pd.DataFrame,
    dividends: pd.DataFrame | None,
) -> pd.Series:
    if dividends is None or dividends.empty:
        return pd.Series(0.0, index=clean_prices.index)

    dv = dividends.copy()
    dv["registry_close_date"] = pd.to_datetime(dv["registry_close_date"])
    if "is_forecast" in dv.columns:
        dv = dv[dv["is_forecast"] == 0]
    dv = dv.groupby(["secid", "registry_close_date"], as_index=False)["div"].sum()

    cal = np.sort(clean_prices["trade_date"].unique())
    dv = dv[
        (dv["registry_close_date"] >= cal[0]) & (dv["registry_close_date"] <= cal[-1])
    ].copy()
    if dv.empty:
        return pd.Series(0.0, index=clean_prices.index)

    pos = np.searchsorted(cal, dv["registry_close_date"].to_numpy(), side="right") - 1
    pos = np.where(dv["registry_close_date"] >= T1_SETTLEMENT_FROM, pos, pos - 1)
    valid_pos = pos >= 0
    dv = dv.loc[valid_pos].copy()
    dv["ex_date"] = cal[pos[valid_pos]]

    dv_ex = dv.groupby(["secid", "ex_date"])["div"].sum()
    idx = pd.MultiIndex.from_frame(clean_prices[["secid", "trade_date"]])
    mapped = dv_ex.reindex(idx).fillna(0.0).to_numpy()
    return pd.Series(mapped, index=clean_prices.index)


def build_model_dataset(
    clean_prices: pd.DataFrame,
    dividends: pd.DataFrame | None = None,
    horizon: int = 21,
    train_end: str = "2023-12-31",
    val_end: str = "2024-12-31",
) -> pd.DataFrame:
    """Build ML-ready features, dividend-adjusted returns, targets, and time splits."""
    d = _normalize_dates(clean_prices, "trade_date")
    d = d.sort_values(["secid", "trade_date"]).reset_index(drop=True)
    d["div"] = _map_dividends(d, dividends)

    by = d["secid"]

    def _lag(s: pd.Series, k: int) -> pd.Series:
        return s.groupby(by, sort=False).shift(k)

    def _roll(s: pd.Series, window: int, fn: str) -> pd.Series:
        rolled = getattr(
            s.groupby(by, sort=False).rolling(window, min_periods=window), fn
        )()
        return rolled.droplevel(0)

    prev_close = _lag(d["close"], 1)
    raw_ret = np.log((d["close"] + d["div"]) / prev_close)
    # On halted days close == prev_close and div == 0; force exact 0.0 after day 0.
    d["ret_1d"] = np.where(
        prev_close.notna() & (d["is_halted"] == 1), 0.0, raw_ret
    )
    d["ret_5d"] = _roll(d["ret_1d"], 5, "sum")
    d["ret_21d"] = _roll(d["ret_1d"], 21, "sum")

    sq = d["ret_1d"] ** 2
    for w in (5, 21, 63):
        d[f"vol_{w}d"] = np.sqrt(_roll(sq, w, "mean"))

    park = np.log(d["high"] / d["low"]) ** 2 / (4.0 * np.log(2.0))
    d["range_vol_21d"] = np.sqrt(_roll(park, 21, "mean"))
    d["drawdown_21d"] = d["close"] / _roll(d["close"], 21, "max") - 1.0
    d["turnover_21d"] = _roll(d["value"], 21, "mean")

    val_5 = _roll(d["value"], 5, "mean")
    val_63 = _roll(d["value"], 63, "mean")
    d["turnover_ratio_5_63"] = (val_5 / val_63.replace(0.0, np.nan)).replace(
        [np.inf, -np.inf], np.nan
    )

    ix = (
        d.drop_duplicates("trade_date")
        .set_index("trade_date")["imoex_close"]
        .sort_index()
    )
    ix_ret = np.log(ix / ix.shift(1))
    ix_vol = np.sqrt((ix_ret**2).rolling(21, min_periods=21).mean())
    d["imoex_ret_1d"] = d["trade_date"].map(ix_ret)
    d["imoex_vol_21d"] = d["trade_date"].map(ix_vol)
    d["big_move"] = (d["ret_1d"].abs() > 0.2).astype(int)

    # Future horizon targets: t+1 .. t+horizon strictly within each ticker.
    ms_fwd = _roll(sq, horizon, "mean").groupby(by, sort=False).shift(-horizon)
    rms_fwd = np.sqrt(ms_fwd)
    d["target_vol_21d"] = np.log(rms_fwd.where(rms_fwd > 0))
    d["target_vol_21d_std_ann"] = (
        _roll(d["ret_1d"], horizon, "std").groupby(by, sort=False).shift(-horizon)
        * np.sqrt(252.0)
    )

    # Window quality metadata so training can filter out halted or reopening windows.
    d["halt_days_in_past_21d"] = _roll(d["is_halted"].astype(float), 21, "sum")
    reopen_cnt_past = (
        d["is_reopen"]
        .astype(float)
        .groupby(by, sort=False)
        .rolling(21, min_periods=1)
        .sum()
        .droplevel(0)
    )
    d["reopen_in_past_21d"] = (reopen_cnt_past > 0).astype(int)
    d["halt_days_in_target_21d"] = (
        _roll(d["is_halted"].astype(float), horizon, "sum")
        .groupby(by, sort=False)
        .shift(-horizon)
    )
    reopen_cnt_fwd = (
        _roll(d["is_reopen"].astype(float), horizon, "sum")
        .groupby(by, sort=False)
        .shift(-horizon)
    )
    d["reopen_in_target_21d"] = (reopen_cnt_fwd > 0).astype(int)

    # Time split with gap purge when t+horizon crosses period boundary or dataset end.
    train_ts, val_ts = pd.Timestamp(train_end), pd.Timestamp(val_end)
    cal = pd.DataFrame({"trade_date": np.sort(d["trade_date"].unique())})
    cal["period"] = np.where(
        cal["trade_date"] <= train_ts,
        "train",
        np.where(cal["trade_date"] <= val_ts, "val", "test"),
    )
    cal["period_fwd"] = cal["period"].shift(-horizon)
    cal["split"] = np.where(cal["period"] == cal["period_fwd"], cal["period"], "gap")
    d["split"] = d["trade_date"].map(cal.set_index("trade_date")["split"])

    features_ok = np.isfinite(d[MODEL_FEATURES]).all(axis=1)
    d["is_trainable"] = (
        d["split"].isin(["train", "val", "test"])
        & (d["is_halted"] == 0)
        & d["target_vol_21d"].notna()
        & features_ok
        & (d["halt_days_in_target_21d"] == 0)
        & (d["reopen_in_target_21d"] == 0)
    ).astype(int)
    d["is_clean_window"] = (
        (d["is_trainable"] == 1)
        & (d["halt_days_in_past_21d"] == 0)
        & (d["reopen_in_past_21d"] == 0)
    ).astype(int)

    cols = [
        "trade_date",
        "secid",
        "source_secid",
        "sector",
        "is_pref",
        *MODEL_FEATURES,
        "div",
        "is_old_ticker",
        "is_halted",
        "halt_reason",
        "is_reopen",
        "halt_span_days",
        "halt_2022",
        "big_move",
        "halt_days_in_past_21d",
        "reopen_in_past_21d",
        "halt_days_in_target_21d",
        "reopen_in_target_21d",
        "split",
        "is_trainable",
        "is_clean_window",
        "target_vol_21d",
        "target_vol_21d_std_ann",
    ]
    return d[cols]
