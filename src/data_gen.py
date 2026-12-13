"""Synthetic (model) data generation for Airline Ticket Intelligence.

Real airline booking data is not public, so this project generates realistic
synthetic data with a seeded RNG: Bangladesh domestic + regional routes,
weekly seasonality, holiday peaks (Eid, Pohela Boishakh, Victory Day, etc.),
lead-time effects and fare-class behaviour. The relationships are designed to
mirror how airline demand, pricing and no-show behaviour actually work, so the
models trained on it demonstrate the full ML pipeline honestly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# route -> (base_daily_demand_per_flight, base_fare_bdt, seats, flights_per_day)
ROUTES = {
    "DAC-CGP": (118, 5200, 164, 4),   # Dhaka - Chattogram
    "DAC-CXB": (132, 6100, 164, 3),   # Dhaka - Cox's Bazar
    "DAC-ZYL": (96, 4800, 164, 3),    # Dhaka - Sylhet
    "DAC-JSR": (84, 4500, 72, 2),     # Dhaka - Jashore
    "DAC-BZL": (78, 4300, 72, 2),     # Dhaka - Barishal
    "DAC-RJH": (88, 4600, 72, 2),     # Dhaka - Rajshahi
    "DAC-CCU": (124, 9800, 164, 2),   # Dhaka - Kolkata
    "DAC-KTM": (102, 14500, 164, 1),  # Dhaka - Kathmandu
    "DAC-BKK": (138, 19800, 189, 2),  # Dhaka - Bangkok
    "DAC-KUL": (142, 22400, 189, 2),  # Dhaka - Kuala Lumpur
}

# Approximate holiday windows (month, day, span_days, demand_multiplier)
HOLIDAYS = [
    (3, 28, 7, 1.55),    # Eid-ul-Fitr window (approx)
    (6, 5, 7, 1.50),     # Eid-ul-Adha window (approx)
    (4, 14, 3, 1.30),    # Pohela Boishakh
    (12, 16, 3, 1.25),   # Victory Day
    (12, 25, 5, 1.35),   # Christmas / year-end
    (2, 21, 2, 1.15),    # Language Martyrs' Day
    (8, 15, 2, 1.12),    # National Mourning Day
]


def _holiday_multiplier(dates: pd.DatetimeIndex) -> np.ndarray:
    mult = np.ones(len(dates))
    for month, day, span, m in HOLIDAYS:
        for year in np.unique(dates.year):
            start = pd.Timestamp(year=year, month=month, day=day)
            mask = (dates >= start) & (dates < start + pd.Timedelta(days=span))
            mult[mask] = np.maximum(mult[mask], m)
    return mult


def generate_demand_frame(seed: int = 42, start: str = "2024-01-01",
                          end: str = "2026-12-31") -> pd.DataFrame:
    """One row per flight-date with booked-passenger demand and realised fare."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    holiday_mult = _holiday_multiplier(dates)
    rows = []
    for route, (base_demand, base_fare, seats, flights) in ROUTES.items():
        for i, date in enumerate(dates):
            dow = date.day_of_week
            month = date.month
            # Weekly seasonality: Thu/Fri departures peak in Bangladesh.
            dow_mult = [0.92, 0.90, 0.95, 1.12, 1.18, 1.05, 0.98][dow]
            # Yearly seasonality: winter peak, monsoon dip.
            month_mult = 1.0 + 0.16 * np.cos((month - 12) / 12 * 2 * np.pi) \
                - (0.10 if month in (6, 7, 8) else 0.0)
            promo = int(rng.random() < 0.12)
            avg_lead = float(np.clip(rng.normal(21, 9), 1, 90))
            price_ratio = float(np.clip(rng.normal(1.0, 0.14), 0.65, 1.6))
            expected = (base_demand * dow_mult * month_mult * holiday_mult[i]
                        * (1.14 if promo else 1.0)
                        * price_ratio ** -0.85)  # price elasticity
            for _ in range(flights):
                booked = int(np.clip(rng.normal(expected, expected * 0.09), 5, seats))
                load = booked / seats
                # Realised average fare rises with load and short lead time.
                fare = base_fare * price_ratio * (0.82 + 0.45 * load) \
                    * (1.0 + max(0.0, (14 - avg_lead)) * 0.012) \
                    * float(rng.normal(1.0, 0.03))
                rows.append({
                    "route": route, "date": date, "day_of_week": dow,
                    "month": month, "is_weekend": int(dow >= 4),
                    "holiday_mult": float(holiday_mult[i]),
                    "is_holiday": int(holiday_mult[i] > 1.0),
                    "promo_flag": promo, "avg_lead_days": round(avg_lead, 1),
                    "price_ratio": round(price_ratio, 3),
                    "base_fare_bdt": base_fare, "seats": seats,
                    "passengers_booked": booked,
                    "load_factor": round(load, 3),
                    "avg_fare_bdt": round(fare, 0),
                })
    return pd.DataFrame(rows)


FARE_CLASSES = ["economy_saver", "economy_flex", "business"]
CHANNELS = ["website", "app", "agent", "ota"]


def generate_booking_frame(seed: int = 7, n: int = 60000) -> pd.DataFrame:
    """Passenger-level bookings with a no-show label."""
    rng = np.random.default_rng(seed)
    routes = list(ROUTES)
    route = rng.choice(routes, size=n,
                       p=np.array([4, 3, 3, 2, 2, 2, 2, 1, 2, 2]) / 23)
    fare_class = rng.choice(FARE_CLASSES, size=n, p=[0.62, 0.28, 0.10])
    channel = rng.choice(CHANNELS, size=n, p=[0.34, 0.30, 0.20, 0.16])
    lead_days = np.clip(rng.gamma(2.2, 11, size=n), 0, 120).round(0)
    group_size = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.48, 0.30, 0.12, 0.06, 0.04])
    refundable = (fare_class != "economy_saver").astype(int)
    price_ratio = np.clip(rng.normal(1.0, 0.18, size=n), 0.55, 1.9)
    dow = rng.integers(0, 7, size=n)
    is_international = np.array([r not in
                                 ("DAC-CGP", "DAC-CXB", "DAC-ZYL", "DAC-JSR",
                                  "DAC-BZL", "DAC-RJH") for r in route]).astype(int)
    # Logistic no-show propensity: cheap saver fares, long lead, agent/OTA
    # channels and solo travellers no-show more; business/refundable less.
    logit = (-2.55
             + 0.85 * (fare_class == "economy_saver")
             - 0.75 * (fare_class == "business")
             - 0.55 * refundable
             + 0.011 * lead_days
             + 0.38 * (channel == "agent") + 0.30 * (channel == "ota")
             - 0.16 * (group_size - 1)
             - 0.85 * (price_ratio - 1.0)
             - 0.35 * is_international
             + 0.12 * (dow >= 4))
    p = 1 / (1 + np.exp(-logit))
    no_show = (rng.random(n) < p).astype(int)
    return pd.DataFrame({
        "route": route, "fare_class": fare_class, "channel": channel,
        "lead_days": lead_days, "group_size": group_size,
        "refundable": refundable, "price_ratio": price_ratio.round(3),
        "day_of_week": dow, "is_international": is_international,
        "no_show": no_show,
    })


if __name__ == "__main__":
    d = generate_demand_frame()
    b = generate_booking_frame()
    print(f"demand rows={len(d)}  mean booked={d.passengers_booked.mean():.1f}  "
          f"mean load={d.load_factor.mean():.2f}")
    print(f"booking rows={len(b)}  no-show rate={b.no_show.mean():.3f}")

DOMESTIC_ROUTES = ["DAC-CGP", "DAC-CXB", "DAC-ZYL", "DAC-JSR", "DAC-BZL", "DAC-RJH"]
INTERNATIONAL_ROUTES = [r for r in ROUTES if r not in DOMESTIC_ROUTES]


def is_international(route: str) -> bool:
    """True for routes leaving Bangladesh."""
    return route in INTERNATIONAL_ROUTES
