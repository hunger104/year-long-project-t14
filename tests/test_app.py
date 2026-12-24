"""HTTP integration tests: real models, explicitly test-only storage/auth adapter."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from moex_ml.forecasting import ForecastFeatures, load_models
from moex_ml.service.api import create_app
from moex_ml.service.contracts import (
    FeatureRow,
    History,
    Prediction,
    ServiceError,
    Stats,
    User,
)

EXAMPLE = json.loads(
    (Path(__file__).parents[1] / "examples/forecast_examples.json").read_text()
)["examples"][1]
INPUT = {"secid": "SBER", "as_of": EXAMPLE["as_of"], "model_id": "linear-v1"}
HEADERS = {"Authorization": "Bearer user"}
ADMIN = {"Authorization": "Bearer admin"}


class TestBackend:
    """No JWT simulation in production: these opaque tokens only test HTTP wiring."""

    __test__ = False

    def __init__(self):
        self.rows = []
        self.events = []
        self.fail_save = False
        self.fail_telemetry = False
        self.available = True
        self.row = FeatureRow(
            features=ForecastFeatures.from_mapping(EXAMPLE["features"]),
            dataset_version="moex-prepped-v1",
            feature_schema_version="1",
        )

    def ready(self):
        return self.available

    def login(self, username, password):
        if username == "test-user" and password == "test-only-password":
            return "user"
        raise ServiceError(401, "unauthorized", "Invalid credentials")

    def current_user(self, token):
        if token not in {"user", "other", "admin"}:
            raise ServiceError(401, "unauthorized", "Invalid token")
        return User(
            id={"user": 1, "other": 2, "admin": 3}[token],
            role="admin" if token == "admin" else "user",
        )

    def features(self, secid, as_of):
        if secid != "SBER" or as_of != date.fromisoformat(EXAMPLE["as_of"]):
            raise ServiceError(404, "not_found", "No snapshot")
        return self.row

    def save(self, user, prediction, row, model_version, log_rms, daily_rms, outside):
        if self.fail_save:
            raise ServiceError(503, "storage_unavailable", "Storage unavailable")
        record = Prediction(
            **prediction.model_dump(),
            prediction_id=len(self.rows) + 1,
            model_version=model_version,
            dataset_version=row.dataset_version,
            feature_schema_version=row.feature_schema_version,
            created_at=datetime.now(UTC),
            log_rms=log_rms,
            daily_rms=daily_rms,
            out_of_training_period=outside,
        )
        self.rows.append((user.id, record))
        return record

    def history(self, user, query):
        rows = [r for uid, r in self.rows if uid == user.id]
        if query.secid:
            rows = [r for r in rows if r.secid == query.secid]
        return History(
            items=rows[query.offset : query.offset + query.limit],
            total=len(rows),
            limit=query.limit,
            offset=query.offset,
        )

    def delete(self, user, all_users):
        before = len(self.rows)
        self.rows = [] if all_users else [(u, r) for u, r in self.rows if u != user.id]
        return before - len(self.rows)

    def assets(self):
        return []

    def record_event(self, event):
        if self.fail_telemetry:
            raise RuntimeError("telemetry down")
        self.events.append(event)

    def stats(self, date_from, date_to):
        return Stats(
            date_from=date_from,
            date_to=date_to,
            total=0,
            success=0,
            errors=0,
            success_rate=None,
            p50_ms=None,
            p95_ms=None,
            p99_ms=None,
        )


@pytest.fixture(scope="module")
def registry():
    return load_models()


@pytest.fixture
def setup(registry):
    backend = TestBackend()
    with TestClient(create_app(backend, lambda: registry)) as client:
        yield client, backend


def test_public_and_schema(setup):
    client, _ = setup
    assert client.get("/info").json()["horizon_observations"] == 21
    assert client.get("/health").status_code == 200
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert len(client.get("/models").json()) == 2
    assert schema["paths"]["/forward"]["post"]["security"]
    assert (
        "application/x-www-form-urlencoded"
        in (schema["paths"]["/auth/token"]["post"]["requestBody"]["content"])
    )


@pytest.mark.parametrize("model_id", ["linear-v1", "knn-v1"])
def test_real_forecast_and_history(setup, model_id):
    client, backend = setup
    response = client.post(
        "/forward", json={**INPUT, "model_id": model_id}, headers=HEADERS
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert (
        abs(result["log_rms"] - EXAMPLE["expected"][model_id]["notebook_log_rms"])
        < 1e-8
    )
    assert result["daily_rms"] > 0
    assert result["out_of_training_period"] is True
    assert client.get("/history", headers=HEADERS).json()["total"] == 1
    assert (
        client.get("/history", headers={"Authorization": "Bearer other"}).json()[
            "total"
        ]
        == 0
    )
    assert backend.events[0].status_code == 201
    assert backend.events[0].request_id == response.headers["X-Request-ID"]
    assert backend.events[0].duration_ms >= 0


@pytest.mark.parametrize("token", [None, "invalid", "expired"])
def test_unauthorized(setup, token):
    client, backend = setup
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    response = client.post("/forward", json=INPUT, headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert not backend.rows
    assert backend.events[-1].status_code == 401


@pytest.mark.parametrize(
    "change",
    [
        {"as_of": "nonsense"},
        {"secid": "sber"},
        {"extra": 1},
        {"model_id": ""},
    ],
)
def test_validation(setup, change):
    client, backend = setup
    response = client.post("/forward", json={**INPUT, **change}, headers=HEADERS)
    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert not backend.rows


@pytest.mark.parametrize(
    "change", [{"model_id": "unknown"}, {"secid": "UNKNOWN"}, {"as_of": "2020-01-01"}]
)
def test_missing_resource(setup, change):
    client, _ = setup
    assert (
        client.post("/forward", json={**INPUT, **change}, headers=HEADERS).status_code
        == 404
    )


def test_bad_features_and_versions(setup):
    client, backend = setup
    backend.row.features = ForecastFeatures.from_mapping(
        {**EXAMPLE["features"], "vol_21d": None}
    )
    assert client.post("/forward", json=INPUT, headers=HEADERS).status_code == 400
    backend.row.dataset_version = "wrong"
    assert client.post("/forward", json=INPUT, headers=HEADERS).status_code == 503
    assert not backend.rows


def test_storage_and_telemetry_failure(setup):
    client, backend = setup
    backend.fail_save = True
    assert client.post("/forward", json=INPUT, headers=HEADERS).status_code == 503
    assert not backend.rows
    backend.fail_save = False
    backend.fail_telemetry = True
    assert client.post("/forward", json=INPUT, headers=HEADERS).status_code == 201
    assert len(backend.rows) == 1


def test_history_delete_rights_and_filters(setup):
    client, _ = setup
    client.post("/forward", json=INPUT, headers=HEADERS)
    assert client.delete("/history", headers=HEADERS).status_code == 400
    assert (
        client.delete("/history?scope=all&confirm=true", headers=HEADERS).status_code
        == 403
    )
    assert client.get("/history?limit=101", headers=HEADERS).status_code == 422
    assert (
        client.get(
            "/history?date_from=2025-01-01&date_to=2024-01-01", headers=HEADERS
        ).status_code
        == 400
    )
    assert client.get("/history?secid=GAZP", headers=HEADERS).json()["total"] == 0
    assert (
        client.delete("/history?confirm=true", headers=HEADERS).json()["deleted_count"]
        == 1
    )


def test_stats_and_readiness(setup):
    client, backend = setup
    assert client.get("/stats", headers=HEADERS).status_code == 403
    assert client.get("/stats", headers=ADMIN).json()["p95_ms"] is None
    assert (
        client.get("/stats?date_from=2025-01-01T00:00:00", headers=ADMIN).status_code
        == 422
    )
    assert (
        client.get(
            "/stats?date_from=2026-01-01T00:00:00Z&date_to=2025-01-01T00:00:00Z",
            headers=ADMIN,
        ).status_code
        == 400
    )
    backend.available = False
    assert client.get("/health").status_code == 503


def test_token_form_and_credentials_not_echoed(setup):
    client, _ = setup
    response = client.post(
        "/auth/token", data={"username": "test-user", "password": "test-only-password"}
    )
    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"
    assert (
        client.post(
            "/auth/token", data={"username": "wrong", "password": "bad"}
        ).status_code
        == 401
    )
    secret = "x" * 1025
    response = client.post(
        "/auth/token", data={"username": "test-user", "password": secret}
    )
    assert response.status_code == 422
    assert secret not in response.text


def test_no_backend_is_not_ready(registry, monkeypatch):
    monkeypatch.delenv("MOEX_BACKEND_FACTORY", raising=False)
    with TestClient(create_app(registry_loader=lambda: registry)) as client:
        assert client.get("/info").status_code == 200
        assert client.get("/health").status_code == 503
        assert client.get("/assets").status_code == 503
        assert client.get("/history").status_code == 401


def test_unexpected_error_is_sanitized(setup, monkeypatch):
    client, backend = setup

    def broken(*args):
        raise RuntimeError("secret-database-url")

    monkeypatch.setattr(backend, "save", broken)
    response = client.post("/forward", json=INPUT, headers=HEADERS)
    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert "secret-database-url" not in response.text
    assert backend.events[-1].status_code == 500
    assert not backend.rows
