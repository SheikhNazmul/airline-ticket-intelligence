from app.pricing import apply_pricing_rules


def test_scarcity_premium():
    price, adj = apply_pricing_rules(5000, 5200, load=0.9,
                                     avg_lead_days=21, is_holiday=False)
    assert price == 5500 and any("scarcity" in a for a in adj)


def test_floor_and_cap_clamps():
    low, adj = apply_pricing_rules(1000, 5200, 0.5, 21, False)
    assert low == 5200 * 0.70 and any("floor" in a for a in adj)
    high, adj = apply_pricing_rules(20000, 5200, 0.5, 21, False)
    assert high == 5200 * 1.80 and any("cap" in a for a in adj)
