from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_routes_lists_all_ten():
    routes = client.get("/routes").json()
    assert len(routes) == 10
    assert {r["route"] for r in routes} >= {"DAC-CGP", "DAC-KUL"}
    assert all(r["base_fare_bdt"] > 0 and r["seats"] > 0 for r in routes)


def test_metrics_endpoint():
    body = client.get("/metrics").json()
    assert body["demand"]["mae_passengers"] < 20
    assert body["no_show"]["roc_auc"] > 0.65
