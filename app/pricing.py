"""Transparent business rules applied on top of the fare model."""
from __future__ import annotations


def apply_pricing_rules(model_price: float, base_fare: float, load: float,
                        avg_lead_days: float, is_holiday: bool):
    """Return (suggested_price, adjustments) — every rule is reported."""
    price, adjustments = model_price, []
    if load >= 0.85:
        price *= 1.10; adjustments.append("load >= 85%: +10% scarcity premium")
    elif load <= 0.40:
        price *= 0.93; adjustments.append("load <= 40%: -7% stimulation discount")
    if avg_lead_days < 3:
        price *= 1.08; adjustments.append("departure < 3 days: +8% late-booking premium")
    elif avg_lead_days > 45:
        price *= 0.95; adjustments.append("booked > 45 days ahead: -5% early-bird discount")
    if is_holiday:
        price *= 1.06; adjustments.append("holiday window: +6% peak premium")
    floor, cap = base_fare * 0.70, base_fare * 1.80
    if price < floor:
        price = floor; adjustments.append("clamped to floor 0.70x base fare")
    if price > cap:
        price = cap; adjustments.append("clamped to cap 1.80x base fare")
    return price, adjustments
