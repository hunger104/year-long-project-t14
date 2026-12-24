"""Загрузка исторических признаков из artifacts в таблицу features."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import date
from pathlib import Path
from typing import TextIO

from dotenv import load_dotenv
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from moex_ml.db.models import Feature
from moex_ml.forecasting.registry import default_artifacts_dir, file_sha256
from moex_ml.forecasting.schema import FEATURE_FIELDS, FEATURE_SCHEMA_VERSION

KEY_FIELDS: tuple[str, ...] = (
    "secid",
    "trade_date",
    "dataset_version",
    "feature_schema_version",
)
EXPECTED_COLUMNS: tuple[str, ...] = (*KEY_FIELDS, *FEATURE_FIELDS)
FEATURES_FILENAME = "features_v1.csv.gz"
META_FILENAME = "features_v1.meta.json"
FEATURES_UNIQUE_CONSTRAINT = "uq_features_secid_date_version"

# PostgreSQL ограничивает число bind-параметров в одном запросе (65 535);
# при 16 полях 2000 строк дают 32 000 параметров.
DEFAULT_BATCH_SIZE = 2000


def default_features_path() -> Path:
    """Путь к файлу признаков по умолчанию."""
    return default_artifacts_dir() / "features" / FEATURES_FILENAME


def verify_features_checksum(features_path: Path, meta_path: Path) -> None:
    """Проверить SHA-256 файла признаков по метаданным."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = str(meta["sha256"])
    actual = file_sha256(features_path)
    if actual != expected:
        raise ValueError(
            f"Контрольная сумма {features_path} не совпадает с {meta_path}: "
            f"ожидалось {expected}, получено {actual}"
        )


def _open_csv_text(path: Path) -> AbstractContextManager[TextIO]:
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return path.open(mode="r", encoding="utf-8", newline="")


def _parse_optional_float(raw: str, field: str) -> float | None:
    if raw == "":
        return None
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Поле {field} содержит неконечное значение: {raw!r}")
    return value


def parse_feature_row(raw: Mapping[str, str]) -> dict[str, object]:
    """Преобразовать строку CSV в словарь колонок ORM-модели Feature."""
    secid = raw["secid"].strip()
    dataset_version = raw["dataset_version"].strip()
    feature_schema_version = raw["feature_schema_version"].strip()
    if (
        dataset_version != "moex-prepped-v1"
        or feature_schema_version != FEATURE_SCHEMA_VERSION
    ):
        raise ValueError("Snapshot version mismatch")
    if not secid or not dataset_version or not feature_schema_version:
        raise ValueError(f"Пустые ключевые поля в строке: {dict(raw)!r}")

    record: dict[str, object] = {
        "secid": secid,
        "trade_date": date.fromisoformat(raw["trade_date"].strip()),
        "dataset_version": dataset_version,
        "feature_schema_version": feature_schema_version,
    }
    for field in FEATURE_FIELDS:
        record[field] = _parse_optional_float(raw[field], field)
    return record


def iter_feature_batches(
    features_path: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Iterator[list[dict[str, object]]]:
    """Читать CSV батчами с проверкой заголовка и типов."""
    if batch_size <= 0:
        raise ValueError("batch_size должен быть положительным")

    with _open_csv_text(features_path) as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [col for col in EXPECTED_COLUMNS if col not in fieldnames]
        if missing:
            raise ValueError(
                f"В файле {features_path} отсутствуют колонки: {', '.join(missing)}"
            )

        extra = set(fieldnames) - set(EXPECTED_COLUMNS)
        if extra:
            raise ValueError(f"Unexpected columns: {sorted(extra)}")
        seen: set[tuple[object, object, object]] = set()
        batch: list[dict[str, object]] = []
        for raw_row in reader:
            record = parse_feature_row(raw_row)
            key = (record["secid"], record["trade_date"], record["dataset_version"])
            if key in seen:
                raise ValueError("Duplicate snapshot key")
            seen.add(key)
            batch.append(record)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


def load_features_into_db(
    session: Session,
    features_path: Path,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[int, int]:
    """Идемпотентно загрузить признаки в таблицу features.

    Возвращает кортеж ``(processed_rows, inserted_rows)``.
    """
    before = int(session.execute(select(func.count(Feature.id))).scalar_one())
    processed = 0
    for batch in iter_feature_batches(features_path, batch_size=batch_size):
        stmt = (
            insert(Feature)
            .values(batch)
            .on_conflict_do_nothing(constraint=FEATURES_UNIQUE_CONSTRAINT)
        )
        session.execute(stmt)
        processed += len(batch)
    after = int(session.execute(select(func.count(Feature.id))).scalar_one())
    return processed, max(0, after - before)


def load_features(directory: Path) -> int:
    """Verify the complete versioned snapshot and load it in one transaction."""
    from moex_ml.db.session import SessionLocal

    meta_path = directory / META_FILENAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    path = directory / FEATURES_FILENAME
    verify_features_checksum(path, meta_path)
    if (
        meta["dataset_version"] != "moex-prepped-v1"
        or meta["feature_schema_version"] != FEATURE_SCHEMA_VERSION
    ):
        raise ValueError("Snapshot metadata version mismatch")
    with SessionLocal.begin() as session:
        processed, _ = load_features_into_db(session, path)
        if processed != meta["rows"]:
            raise ValueError("Snapshot row count mismatch")
    return processed


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Загрузка признаков MOEX в таблицу PostgreSQL features."
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=None,
        help="Путь к CSV.GZ признаков (по умолчанию features_v1.csv.gz).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Размер батча для INSERT (по умолчанию {DEFAULT_BATCH_SIZE}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Точка входа CLI для загрузки признаков."""
    load_dotenv()
    args = _parse_args(argv)

    default_path = default_features_path()
    if args.path is None:
        print(
            f"Snapshot verified and loaded: {load_features(default_path.parent)} rows"
        )
        return
    features_path: Path = args.path if args.path is not None else default_path
    if not features_path.is_file():
        raise FileNotFoundError(f"Файл признаков не найден: {features_path}")

    meta_path = features_path.with_name(META_FILENAME)
    if args.path is None or meta_path.is_file():
        verify_features_checksum(features_path, meta_path)

    from moex_ml.db.session import SessionLocal

    with SessionLocal.begin() as session:
        processed, inserted = load_features_into_db(
            session,
            features_path,
            batch_size=args.batch_size,
        )

    print(f"Признаки загружены: обработано {processed}, добавлено новых {inserted}")


if __name__ == "__main__":
    main()
