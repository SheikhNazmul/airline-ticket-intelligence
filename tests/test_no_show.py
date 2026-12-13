from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_saver_agent_booking_is_riskier():
    risky = client.post("/predict/no-show", json={
        "route": "DAC-CGP", "fare_class": "economy_saver", "channel": "agent",
        "lead_days": 90, "day_of_week": 4}).json()
    safe = client.post("/predict/no-show", json={
        "route": "DAC-BKK", "fare_class": "business", "channel": "website",
        "lead_days": 2, "group_size": 3, "price_ratio": 1.5,
        "day_of_week": 1}).json()
    assert risky["no_show_probability"] > safe["no_show_probability"]
    assert risky["recommendation"] and safe["recommendation"]
