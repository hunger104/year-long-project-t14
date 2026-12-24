"""Тесты загрузки признаков из CSV.GZ в PostgreSQL."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy.dialects import postgresql

from moex_ml.forecasting.schema import FEATURE_FIELDS
from moex_ml.scripts.load_features import (
    EXPECTED_COLUMNS,
    FEATURES_UNIQUE_CONSTRAINT,
    iter_feature_batches,
    load_features_into_db,
    verify_features_checksum,
)


def _write_csv_gz(
    path: Path,
    rows: list[dict[str, str]],
    columns: tuple[str, ...] = EXPECTED_COLUMNS,
) -> None:
    with gzip.open(path, mode="wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _sample_row(
    secid: str = "SBER",
    trade_date: str = "2026-10-01",
    *,
    empty_vol: bool = False,
) -> dict[str, str]:
    row = {
        "secid": secid,
        "trade_date": trade_date,
        "dataset_version": "moex-prepped-v1",
        "feature_schema_version": "1",
    }
    for idx, field in enumerate(FEATURE_FIELDS, start=1):
        row[field] = "" if (empty_vol and field == "vol_63d") else f"{0.01 * idx:.4f}"
    return row


def test_iter_feature_batches_parses_nulls_and_splits_batches(tmp_path: Path) -> None:
    csv_path = tmp_path / "features.csv.gz"
    _write_csv_gz(
        csv_path,
        [
            _sample_row("SBER", "2026-10-01", empty_vol=True),
            _sample_row("GAZP", "2026-10-01"),
            _sample_row("LKOH", "2026-10-01"),
        ],
    )

    batches = list(iter_feature_batches(csv_path, batch_size=2))
    assert [len(b) for b in batches] == [2, 1]

    first = batches[0][0]
    assert first["secid"] == "SBER"
    assert first["trade_date"] == date(2026, 10, 1)
    assert first["vol_63d"] is None
    assert first["ret_1d"] == pytest.approx(0.01)


def test_iter_feature_batches_rejects_bad_input(tmp_path: Path) -> None:
    bad_cols = tmp_path / "bad_cols.csv.gz"
    _write_csv_gz(bad_cols, [], columns=("secid", "trade_date"))
    with pytest.raises(ValueError, match="отсутствуют колонки"):
        list(iter_feature_batches(bad_cols))

    bad_val = tmp_path / "bad_val.csv.gz"
    row = _sample_row()
    row["ret_1d"] = "nan"
    _write_csv_gz(bad_val, [row])
    with pytest.raises(ValueError, match="неконечное"):
        list(iter_feature_batches(bad_val))


def test_verify_features_checksum(tmp_path: Path) -> None:
    csv_path = tmp_path / "features_v1.csv.gz"
    meta_path = tmp_path / "features_v1.meta.json"
    _write_csv_gz(csv_path, [_sample_row()])
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    meta_path.write_text(json.dumps({"sha256": digest}), encoding="utf-8")
    verify_features_checksum(csv_path, meta_path)

    meta_path.write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        verify_features_checksum(csv_path, meta_path)


def test_load_features_into_db_uses_on_conflict_do_nothing(tmp_path: Path) -> None:
    csv_path = tmp_path / "features.csv.gz"
    _write_csv_gz(
        csv_path,
        [_sample_row("SBER"), _sample_row("GAZP"), _sample_row("LKOH")],
    )

    executed_sql: list[str] = []
    counts = iter([0, 2])

    class _FakeResult:
        def scalar_one(self) -> int:
            return next(counts)

    class _FakeSession:
        def execute(self, stmt):
            sql = str(stmt.compile(dialect=postgresql.dialect()))
            if sql.startswith("INSERT"):
                executed_sql.append(sql)
            return _FakeResult()

    processed, inserted = load_features_into_db(
        _FakeSession(),  # type: ignore[arg-type]
        csv_path,
        batch_size=2,
    )

    assert processed == 3
    assert inserted == 2
    assert len(executed_sql) == 2
    expected_clause = (
        f"ON CONFLICT ON CONSTRAINT {FEATURES_UNIQUE_CONSTRAINT} DO NOTHING"
    )
    for sql in executed_sql:
        assert expected_clause in sql
