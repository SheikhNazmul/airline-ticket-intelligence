from app.risk import risk_band


def test_bands():
    assert risk_band(0.02)[0] == "low"
    assert risk_band(0.12)[0] == "medium"
    assert risk_band(0.40)[0] == "high"
    assert all(risk_band(p)[1] for p in (0.02, 0.12, 0.40))
