from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_demand_holiday_beats_normal_day():
    holiday = client.post("/predict/demand", json={
        "route": "DAC-CXB", "departure_date": "2026-12-25"}).json()
    normal = client.post("/predict/demand", json={
        "route": "DAC-CXB", "departure_date": "2026-11-10"}).json()
    assert holiday["predicted_passengers"] > normal["predicted_passengers"]


def test_demand_promo_lifts_forecast():
    base = {"route": "DAC-CGP", "departure_date": "2026-11-12"}
    plain = client.post("/predict/demand", json=base).json()
    promo = client.post("/predict/demand", json={**base, "promo_flag": 1}).json()
    assert promo["predicted_passengers"] >= plain["predicted_passengers"]
