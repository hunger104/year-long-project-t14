"""Exercise real HTTP/JWT/storage; intended for disposable CI/demo accounts."""

import json
import os
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE = os.getenv("MOEX_API_URL", "http://127.0.0.1:8000")


def call(path, *, method="GET", body=None, token=None, form=False, expected=200):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        data = (urlencode(body) if form else json.dumps(body)).encode()
        headers["Content-Type"] = (
            "application/x-www-form-urlencoded" if form else "application/json"
        )
    request = Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=30) as response:
            status, payload = response.status, response.read()
    except HTTPError as error:
        status, payload = error.code, error.read()
    if status != expected:
        raise RuntimeError(f"{method} {path}: expected {expected}, got {status}")
    return json.loads(payload)


def main():
    call("/health")
    tokens = []
    for role in ["USER", "ADMIN"]:
        result = call(
            "/auth/token",
            method="POST",
            form=True,
            body={
                "username": os.environ[f"APP_{role}_USERNAME"],
                "password": os.environ[f"APP_{role}_PASSWORD"],
            },
        )
        tokens.append(result["access_token"])
    user, admin = tokens
    before = call("/history", token=user)["total"]
    if os.getenv("MOEX_EXPECT_HISTORY") == "1":
        assert before >= 2, "History lost across restart"
    for model in ["linear-v1", "knn-v1"]:
        result = call(
            "/forward",
            method="POST",
            token=user,
            expected=201,
            body={"secid": "SBER", "as_of": "2025-06-16", "model_id": model},
        )
        assert result["daily_rms"] > 0
    assert call("/history", token=user)["total"] == before + 2
    call("/stats", token=user, expected=403)
    assert call("/stats", token=admin)["success"] >= 2
    call("/history", expected=401)
    print("HTTP smoke passed: real login, both models, persistence, stats, permissions")


if __name__ == "__main__":
    main()
