from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_price_respects_floor_and_cap():
    for sold in (0, 90, 164, 300):
        body = client.post("/predict/price", json={
            "route": "DAC-CGP", "departure_date": "2026-11-12",
            "seats_sold": sold}).json()
        assert body["base_fare_bdt"] * 0.70 <= body["suggested_price_bdt"]
        assert body["suggested_price_bdt"] <= body["base_fare_bdt"] * 1.80


def test_load_adjustments_reported():
    empty = client.post("/predict/price", json={
        "route": "DAC-CGP", "departure_date": "2026-11-12", "seats_sold": 10}).json()
    full = client.post("/predict/price", json={
        "route": "DAC-CGP", "departure_date": "2026-11-12", "seats_sold": 160}).json()
    assert any("stimulation" in a for a in empty["adjustments"])
    assert any("scarcity" in a for a in full["adjustments"])
