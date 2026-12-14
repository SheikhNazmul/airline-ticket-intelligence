from fastapi.testclient import TestClient

from app.main import app
from src.data_gen import WEATHER, generate_delay_frame

client = TestClient(app)


def test_delay_frame_shape_and_rate():
    df = generate_delay_frame(n=20000)
    assert len(df) == 20000
    assert set(df.weather) == set(WEATHER)
    assert 0.10 < df.delayed.mean() < 0.35
    # Delayed label means strictly more than 30 minutes.
    assert (df[df.delayed == 1].delay_minutes > 30).all()
    assert (df[df.delayed == 0].delay_minutes <= 30).all()


def test_delay_weather_and_evening_effects():
    df = generate_delay_frame(n=40000)
    storm = df[df.weather == "storm"].delayed.mean()
    clear = df[df.weather == "clear"].delayed.mean()
    assert storm > clear  # storms disrupt departures
    evening = df[df.departure_hour >= 17].delayed.mean()
    morning = df[df.departure_hour < 12].delayed.mean()
    assert evening > morning  # delays accumulate through the day


def test_delay_generation_is_seeded():
    a = generate_delay_frame(seed=3, n=500)
    b = generate_delay_frame(seed=3, n=500)
    assert a.equals(b)


def test_delay_endpoint_high_vs_low_risk():
    high = client.post("/predict/delay", json={
        "route": "DAC-CXB", "departure_date": "2026-12-25",
        "departure_hour": 7, "weather": "fog",
        "turnaround_minutes": 35}).json()
    low = client.post("/predict/delay", json={
        "route": "DAC-CGP", "departure_date": "2026-03-10",
        "departure_hour": 9, "weather": "clear",
        "turnaround_minutes": 120}).json()
    for body in (high, low):
        assert 0.0 <= body["delay_probability"] <= 1.0
        assert body["risk_band"] in ("low", "medium", "high")
        assert body["recommendation"]
        assert body["reasons"]
    assert high["delay_probability"] > low["delay_probability"]
    assert any("fog" in r.lower() for r in high["reasons"])


def test_demo_page_has_delay_tab():
    html = client.get("/").text
    assert "Flight Delay" in html
    assert "/predict/delay" in html
