"""Real PostgreSQL/JWT tests; run only against a disposable *_test database."""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.skipif(
    os.getenv("MOEX_INTEGRATION") != "1", reason="requires disposable PostgreSQL"
)
ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def integrated():
    if not os.environ["POSTGRES_DB"].endswith("_test"):
        pytest.fail("Integration tests require a disposable *_test database")
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, check=True
    )
    from sqlalchemy import text

    from moex_ml.backend import DatabaseBackend
    from moex_ml.db.session import SessionLocal
    from moex_ml.scripts.load_features import load_features
    from moex_ml.service.api import create_app

    with SessionLocal.begin() as session:
        session.execute(
            text(
                "TRUNCATE predictions, events, features, users RESTART IDENTITY CASCADE"
            )
        )
    directory = ROOT / "artifacts/features"
    assert load_features(directory) == 85374
    assert load_features(directory) == 85374
    from moex_ml.repositories.users import create_user

    with SessionLocal.begin() as session:
        for username, role in [
            ("integration-user", "user"),
            ("other-user", "user"),
            ("integration-admin", "admin"),
        ]:
            create_user(session, username, "test-only-pass", role)
    with TestClient(create_app(DatabaseBackend())) as client:
        yield client


def login(client, username):
    response = client.post(
        "/auth/token", data={"username": username, "password": "test-only-pass"}
    )
    assert response.status_code == 200, response.text
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def test_real_database_scenario(integrated):
    client = integrated
    user = login(client, "integration-user")
    other = login(client, "other-user")
    admin = login(client, "integration-admin")
    assert client.get("/health").status_code == 200
    assert len(client.get("/assets").json()) == 44
    example = json.loads((ROOT / "examples/forecast_examples.json").read_text())[
        "examples"
    ][1]
    for model in ["linear-v1", "knn-v1"]:
        response = client.post(
            "/forward",
            headers=user,
            json={
                "secid": example["secid"],
                "as_of": example["as_of"],
                "model_id": model,
            },
        )
        assert response.status_code == 201, response.text
        expected = example["expected"][model]["notebook_log_rms"]
        assert response.json()["log_rms"] == pytest.approx(expected, abs=1e-8)
    assert client.get("/history", headers=user).json()["total"] == 2
    assert client.get("/history?limit=1&offset=1", headers=user).json()["items"]
    assert client.get("/history?model_id=knn-v1", headers=user).json()["total"] == 1
    assert client.get("/history", headers=other).json()["total"] == 0
    assert (
        client.delete("/history?scope=all&confirm=true", headers=user).status_code
        == 403
    )
    assert client.get("/stats", headers=user).status_code == 403
    assert (
        client.post(
            "/forward",
            json={"secid": "SBER", "as_of": "2025-06-16", "model_id": "linear-v1"},
        ).status_code
        == 401
    )
    stats = client.get("/stats", headers=admin).json()
    assert stats["total"] == 3 and stats["success"] == 2 and stats["errors"] == 1
    assert stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"]
    # A new application/connection sees persisted predictions.
    from moex_ml.backend import DatabaseBackend
    from moex_ml.service.api import create_app

    with TestClient(create_app(DatabaseBackend())) as restarted:
        assert restarted.get("/history", headers=user).json()["total"] == 2
    assert (
        client.delete("/history?confirm=true", headers=user).json()["deleted_count"]
        == 2
    )
    assert client.get("/history", headers=user).json()["total"] == 0


def test_jwt_expiry_and_disabled_user(integrated):
    import jwt
    from sqlalchemy import update

    from moex_ml.db.models import User
    from moex_ml.db.session import SessionLocal

    client = integrated
    headers = login(client, "other-user")
    token = headers["Authorization"].split()[1]
    payload = jwt.decode(token, os.environ["JWT_SECRET"], algorithms=["HS256"])
    payload["iat"] = datetime.now(UTC) - timedelta(hours=2)
    payload["exp"] = datetime.now(UTC) - timedelta(hours=1)
    expired = jwt.encode(payload, os.environ["JWT_SECRET"], algorithm="HS256")
    assert (
        client.get(
            "/history", headers={"Authorization": "Bearer " + expired}
        ).status_code
        == 401
    )
    assert (
        client.get("/history", headers={"Authorization": "Bearer corrupt"}).status_code
        == 401
    )
    with SessionLocal.begin() as session:
        session.execute(
            update(User).where(User.username == "other-user").values(is_active=False)
        )
    assert client.get("/history", headers=headers).status_code == 401
    assert (
        client.post(
            "/auth/token", data={"username": "other-user", "password": "test-only-pass"}
        ).status_code
        == 401
    )


def test_postgres_percentiles_and_snapshot_integrity(integrated, tmp_path):
    import shutil

    from sqlalchemy import func, select

    from moex_ml.backend import DatabaseBackend
    from moex_ml.db.models import Event as DBEvent
    from moex_ml.db.models import Feature
    from moex_ml.db.session import SessionLocal
    from moex_ml.scripts.load_features import load_features
    from moex_ml.service.contracts import Event

    backend = DatabaseBackend()
    start = datetime(2030, 1, 1, tzinfo=UTC)
    for status, duration in [(201, 10), (201, 20), (401, 30), (500, 40)]:
        backend.record_event(
            Event(
                request_id=f"known-{duration}",
                status_code=status,
                duration_ms=duration,
                created_at=start,
            )
        )
    stats = backend.stats(start, start + timedelta(seconds=1))
    assert stats.total == 4 and stats.success == 2 and stats.success_rate == 0.5
    assert stats.p50_ms == 25 and stats.p95_ms == pytest.approx(38.5)
    assert stats.p99_ms == pytest.approx(39.7)
    empty = backend.stats(start + timedelta(days=1), None)
    assert empty.total == 0 and empty.p95_ms is None
    shutil.copytree(ROOT / "artifacts/features", tmp_path / "snapshot")
    path = tmp_path / "snapshot/features_v1.csv.gz"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="сумма|checksum"):
        load_features(path.parent)
    with SessionLocal() as session:
        assert session.scalar(select(func.count()).select_from(Feature)) == 85374
        assert session.scalar(select(func.count()).select_from(DBEvent)) >= 4


def test_database_outage_returns_503(integrated, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import moex_ml.backend as backend_module
    import moex_ml.db.session as session_module

    engine = create_engine(
        "postgresql+psycopg://localhost:1/unreachable?connect_timeout=1"
    )
    monkeypatch.setattr(backend_module, "SessionLocal", sessionmaker(engine))
    monkeypatch.setattr(session_module, "SessionLocal", sessionmaker(engine))
    response = integrated.post("/auth/token", data={"username": "x", "password": "y"})
    assert response.status_code == 503
    assert integrated.get("/health").status_code == 503
    engine.dispose()
