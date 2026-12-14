from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_reports_models_and_version():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["models_loaded"] == ["delay", "demand", "noshow", "price"]
    assert body["version"]
