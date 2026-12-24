"""Idempotent data and account initialization after Alembic migrations."""

from pathlib import Path

from moex_ml.scripts.create_users import main as create_users
from moex_ml.scripts.load_features import load_features


def main() -> None:
    count = load_features(Path("artifacts/features"))
    create_users()
    print(f"Seed complete: {count} feature rows verified")


if __name__ == "__main__":
    main()
