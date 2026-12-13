import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_demo_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Airline Ticket Intelligence" in r.text


def test_predict_demand(client):
    r = client.post("/predict/demand", json={
        "route": "DAC-CXB", "departure_date": "2026-12-25",
        "avg_lead_days": 21, "price_ratio": 1.0, "promo_flag": 0})
    assert r.status_code == 200
    body = r.json()
    assert 0 < body["predicted_passengers"] <= body["seats"] * 1.15
    assert body["predicted_load_factor"] > 0


def test_predict_price_with_adjustments(client):
    r = client.post("/predict/price", json={
        "route": "DAC-CGP", "departure_date": "2026-12-25",
        "seats_sold": 155, "avg_lead_days": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["suggested_price_bdt"] > 0
    assert body["suggested_price_bdt"] <= body["base_fare_bdt"] * 1.80
    assert any("scarcity" in a for a in body["adjustments"])


def test_predict_no_show(client):
    r = client.post("/predict/no-show", json={
        "route": "DAC-CGP", "fare_class": "economy_saver", "channel": "agent",
        "lead_days": 60, "group_size": 1, "price_ratio": 0.7, "day_of_week": 4})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["no_show_probability"] <= 1
    assert body["risk_band"] in ("low", "medium", "high")

    # Business/refundable late booking should be lower risk than the saver above.
    r2 = client.post("/predict/no-show", json={
        "route": "DAC-BKK", "fare_class": "business", "channel": "website",
        "lead_days": 3, "group_size": 2, "price_ratio": 1.4, "day_of_week": 1})
    assert r2.json()["no_show_probability"] < body["no_show_probability"]


def test_invalid_route_rejected(client):
    r = client.post("/predict/demand", json={
        "route": "XXX-YYY", "departure_date": "2026-12-25"})
    assert r.status_code == 422
