from fastapi.testclient import TestClient

import moex_ml.app as app


def test_ping() -> None:
    res = TestClient(app.demo_app).get("/health")
    assert res.status_code == 200 and res.json() == {"status": "OK"}
