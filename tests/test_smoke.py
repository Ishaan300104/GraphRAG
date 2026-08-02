"""Smoke tests that run without model downloads or external services."""

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_health() -> None:
    """The /health endpoint returns ok. Input: none. Output: asserts 200 + {'status': 'ok'}."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
