"""Idempotent data and account initialization after Alembic migrations."""

from moex_ml.scripts.create_users import main as create_users
from moex_ml.scripts.load_features import default_features_path, load_features


def main() -> None:
    count = load_features(default_features_path().parent)
    create_users()
    print(f"Seed complete: {count} feature rows verified")


if __name__ == "__main__":
    main()
