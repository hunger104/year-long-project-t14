"""Load the checked-in snapshot atomically; repeating the command is safe."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from datetime import date
from pathlib import Path

from sqlalchemy.dialects.postgresql import insert

from moex_ml.db.models import Feature
from moex_ml.db.session import SessionLocal
from moex_ml.forecasting import FEATURE_FIELDS, FEATURE_SCHEMA_VERSION


def load_features(directory: Path) -> int:
    meta = json.loads((directory / "features_v1.meta.json").read_text())
    path = directory / meta["file"]
    if path.parent.resolve() != directory.resolve():
        raise ValueError("Invalid snapshot path")
    with path.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    if checksum != meta["sha256"]:
        raise ValueError("Snapshot checksum mismatch")
    columns = [
        "secid",
        "trade_date",
        "dataset_version",
        "feature_schema_version",
        *FEATURE_FIELDS,
    ]
    seen: set[tuple[str, date]] = set()
    count = 0
    with SessionLocal.begin() as session, gzip.open(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != columns:
            raise ValueError("Snapshot columns do not match the feature schema")
        batch: list[dict[str, object]] = []
        for row in reader:
            if (
                row["dataset_version"] != meta["dataset_version"]
                or row["feature_schema_version"] != FEATURE_SCHEMA_VERSION
            ):
                raise ValueError("Snapshot version mismatch")
            day = date.fromisoformat(row["trade_date"])
            key = (row["secid"], day)
            if key in seen:
                raise ValueError("Duplicate snapshot key")
            seen.add(key)
            values: dict[str, object] = dict(row)
            values["trade_date"] = day
            for name in FEATURE_FIELDS:
                value = float(row[name]) if row[name] else None
                if value is not None and not math.isfinite(value):
                    raise ValueError(f"Non-finite {name}")
                values[name] = value
            batch.append(values)
            count += 1
            if len(batch) == 1000:
                session.execute(
                    insert(Feature)
                    .values(batch)
                    .on_conflict_do_nothing(constraint="uq_features_secid_date_version")
                )
                batch.clear()
        if batch:
            session.execute(
                insert(Feature)
                .values(batch)
                .on_conflict_do_nothing(constraint="uq_features_secid_date_version")
            )
        if count != meta["rows"]:
            raise ValueError("Snapshot row count mismatch")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("artifacts/features"))
    args = parser.parse_args()
    print(f"Snapshot verified and loaded: {load_features(args.directory)} rows")


if __name__ == "__main__":
    main()
