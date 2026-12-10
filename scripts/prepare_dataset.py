"""Build gap-filled clean prices and ML-ready dataset from raw MOEX data."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from moex_ml.data_prep import build_model_dataset, prepare_clean_prices

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare gap-filled clean prices and ML model dataset "
            "accounting for IPOs, trading halts, splits, and redomiciliations."
        )
    )
    parser.add_argument(
        "--skip-model-dataset",
        action="store_true",
        help="Only generate data/processed/prices_clean.csv.",
    )
    args = parser.parse_args()

    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    universe = pd.read_csv(ROOT / "config" / "universe.csv")
    imoex = pd.read_csv(raw_dir / "imoex_daily.csv")
    prices = pd.read_csv(raw_dir / "prices_daily.csv")
    splits = pd.read_csv(raw_dir / "splits.csv")

    old_path = raw_dir / "prices_old_tickers.csv"
    old_prices = pd.read_csv(old_path) if old_path.exists() else None

    clean = prepare_clean_prices(
        universe=universe,
        imoex=imoex,
        prices=prices,
        splits=splits,
        old_prices=old_prices,
    )
    clean_out = proc_dir / "prices_clean.csv"
    clean.to_csv(clean_out, index=False, encoding="utf-8")

    halted = clean[clean["is_halted"] == 1]
    print(f"Saved {clean_out}: {clean.shape[0]:,} rows x {clean.shape[1]} cols")
    print(
        f"Tickers: {clean['secid'].nunique()}, "
        f"dates: {clean['trade_date'].min().date()} .. "
        f"{clean['trade_date'].max().date()} "
        f"({clean['trade_date'].nunique():,} trading days)"
    )
    print(f"Remaining NaNs in prices_clean.csv: {int(clean.isna().sum().sum())}")
    print(
        f"Stitched old-ticker rows: {int((clean['is_old_ticker'] == 1).sum()):,} | "
        f"Halted filled rows: {len(halted):,} | "
        f"Reopening rows: {int((clean['is_reopen'] == 1).sum()):,}"
    )
    print("Halt reasons breakdown:")
    print(halted["halt_reason"].value_counts().to_string())

    if args.skip_model_dataset:
        return

    div_path = raw_dir / "dividends.csv"
    dividends = pd.read_csv(div_path) if div_path.exists() else None

    model_df = build_model_dataset(clean_prices=clean, dividends=dividends)
    model_out = proc_dir / "model_dataset.csv"
    model_df.to_csv(model_out, index=False, encoding="utf-8")

    trainable = model_df[model_df["is_trainable"] == 1]
    clean_win = model_df[model_df["is_clean_window"] == 1]
    print(f"\nSaved {model_out}: {model_df.shape[0]:,} rows x {model_df.shape[1]} cols")
    print(
        f"Trainable rows (clean target, complete features, non-gap split): "
        f"{len(trainable):,} / {len(model_df):,} "
        f"({len(trainable) / len(model_df) * 100:.1f}%)"
    )
    print(
        f"Clean-window rows (also zero halts/reopens in past 21d): "
        f"{len(clean_win):,} / {len(model_df):,} "
        f"({len(clean_win) / len(model_df) * 100:.1f}%)"
    )
    print("Trainable rows by split:")
    counts = trainable["split"].value_counts().reindex(["train", "val", "test"])
    print(counts.to_string())


if __name__ == "__main__":
    main()
