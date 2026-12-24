"""Целостность файла признаков и примеров в репозитории."""

import gzip
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from moex_ml.forecasting import FEATURE_FIELDS
from moex_ml.forecasting.schema import FEATURE_SCHEMA_VERSION, FORBIDDEN_FIELDS

ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = ROOT / "artifacts" / "features"
KEY = ["secid", "trade_date", "dataset_version"]


@pytest.fixture(scope="module")
def meta() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(
        (FEATURES_DIR / "features_v1.meta.json").read_text(encoding="utf-8")
    )
    return loaded


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return pd.read_csv(
        FEATURES_DIR / "features_v1.csv.gz", float_precision="round_trip"
    )


def test_checksums_match(meta: dict[str, Any]) -> None:
    packed = (FEATURES_DIR / meta["file"]).read_bytes()
    assert hashlib.sha256(packed).hexdigest() == meta["sha256"]
    manifest = json.loads(
        (ROOT / "artifacts" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["features_file"]["sha256"] == meta["sha256"]
    raw = gzip.GzipFile(fileobj=io.BytesIO(packed)).read()
    assert hashlib.sha256(raw).hexdigest() == meta["sha256_uncompressed_csv"]


def test_columns_key_and_versions(table: pd.DataFrame, meta: dict[str, Any]) -> None:
    assert list(table.columns) == [
        "secid",
        "trade_date",
        "dataset_version",
        "feature_schema_version",
        *FEATURE_FIELDS,
    ]
    assert not FORBIDDEN_FIELDS & set(table.columns)
    assert not table.duplicated(KEY).any()
    assert table["dataset_version"].eq("moex-prepped-v1").all()
    assert table["feature_schema_version"].astype(str).eq(FEATURE_SCHEMA_VERSION).all()
    assert len(table) == meta["rows"] == 85374
    assert table["secid"].nunique() == meta["secids"] == 44
    pd.to_datetime(table["trade_date"], format="%Y-%m-%d", errors="raise")


def test_missing_values_stay_missing_and_no_inf(
    table: pd.DataFrame, meta: dict[str, Any]
) -> None:
    values = table[list(FEATURE_FIELDS)].to_numpy(dtype=float)
    assert not np.isinf(values).any()
    counted = {c["name"]: c["missing"] for c in meta["columns"] if "missing" in c}
    for name in FEATURE_FIELDS:
        assert int(table[name].isna().sum()) == counted[name]
    assert counted["vol_63d"] > 0  # первые 63 наблюдения по акции пусты, а не нулевые
    first = table.sort_values(["secid", "trade_date"]).groupby("secid").head(1)
    assert first["ret_1d"].isna().all()


def test_audit_passed(meta: dict[str, Any]) -> None:
    audit = meta["audit"]
    assert (
        audit["full_recompute"]["ok"]
        and audit["full_recompute"]["rows"] == meta["rows"]
    )
    assert (
        audit["truncation_check"]["ok"]
        and audit["truncation_check"]["checked_points"] >= 100
    )


def test_examples_are_real_rows_of_the_features_file(table: pd.DataFrame) -> None:
    examples = json.loads(
        (ROOT / "examples" / "forecast_examples.json").read_text("utf-8")
    )
    keyed = table.set_index(["secid", "trade_date"])
    for example in examples["examples"]:
        row = keyed.loc[(example["secid"], example["as_of"])]
        for name in FEATURE_FIELDS:
            assert float(row[name]) == example["features"][name], name
