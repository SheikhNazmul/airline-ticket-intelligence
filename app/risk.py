"""Risk bands, recommendations and plain-English delay reasons."""
from __future__ import annotations


def risk_band(probability: float) -> tuple[str, str]:
    """Map a no-show probability to (band, recommendation)."""
    if probability < 0.08:
        return "low", "Standard handling; no overbooking allowance needed for this booking."
    if probability < 0.18:
        return "medium", "Send a reminder/confirmation message before departure."
    return "high", ("High no-show risk: request reconfirmation and count this "
                    "seat toward the flight's overbooking allowance.")


def delay_risk_band(probability: float) -> tuple[str, str]:
    """Map a delay probability to (band, recommendation)."""
    if probability < 0.15:
        return "low", "Normal operations; no special preparation needed."
    if probability < 0.35:
        return "medium", ("Watch this flight: protect connections and keep "
                          "passengers informed early.")
    return "high", ("High delay risk: warn passengers in advance, protect "
                    "connections and prepare rebooking options.")


def delay_reasons(month: int, departure_hour: int, weather: str,
                  turnaround_minutes: float, is_holiday: bool,
                  is_weekend: bool) -> list[str]:
    """Plain-English delay factors, derived transparently from the inputs."""
    reasons = []
    if weather == "storm":
        reasons.append("Storm weather: departures are often held for safety")
    elif weather == "fog":
        reasons.append("Fog: low visibility slows take-offs and landings")
    elif weather == "rain":
        reasons.append("Rain: wet runways and slower ground handling")
    if month in (12, 1) and departure_hour < 10:
        reasons.append("Winter morning fog season at Dhaka")
    if month in (6, 7, 8):
        reasons.append("Monsoon season: frequent rain disruption")
    if departure_hour >= 17:
        reasons.append("Evening departure: delays accumulate through the day")
    if is_holiday:
        reasons.append("Holiday window: airport and airspace are busier")
    elif is_weekend:
        reasons.append("Weekend: busier airport operations")
    if turnaround_minutes < 45:
        reasons.append("Short turnaround: little buffer to recover from "
                       "an earlier delay")
    if not reasons:
        reasons.append("No major delay factors: clear conditions and a "
                       "comfortable turnaround")
    return reasons
