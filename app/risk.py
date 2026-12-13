"""No-show risk bands and operational recommendations."""
from __future__ import annotations


def risk_band(probability: float) -> tuple[str, str]:
    """Map a no-show probability to (band, recommendation)."""
    if probability < 0.08:
        return "low", "Standard handling; no overbooking allowance needed for this booking."
    if probability < 0.18:
        return "medium", "Send a reminder/confirmation message before departure."
    return "high", ("High no-show risk: request reconfirmation and count this "
                    "seat toward the flight's overbooking allowance.")
