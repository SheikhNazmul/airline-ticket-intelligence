"""Train all four models and save artifacts + metrics.json.

Run:  python train.py
Artifacts land in models/ (git-ignored; this script reproduces them).
Metrics are computed on a held-out split and written to metrics.json —
the README quotes only these real numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data_gen import (generate_booking_frame, generate_delay_frame,
                          generate_demand_frame)

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

DEMAND_FEATURES = ["route", "day_of_week", "month", "is_weekend", "is_holiday",
                   "holiday_mult", "promo_flag", "avg_lead_days", "price_ratio",
                   "base_fare_bdt", "seats"]
PRICE_FEATURES = ["route", "day_of_week", "month", "is_weekend", "is_holiday",
                  "promo_flag", "avg_lead_days", "load_factor", "base_fare_bdt", "seats"]
NOSHOW_FEATURES = ["route", "fare_class", "channel", "lead_days", "group_size",
                   "refundable", "price_ratio", "day_of_week", "is_international"]
DELAY_FEATURES = ["route", "month", "day_of_week", "is_weekend", "is_holiday",
                  "departure_hour", "weather", "turnaround_minutes",
                  "is_international"]
CAT = {"route", "fare_class", "channel", "weather"}


def _pipeline(features, estimator):
    cat = [f for f in features if f in CAT]
    num = [f for f in features if f not in CAT]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", "passthrough", num),
    ])
    return Pipeline([("pre", pre), ("model", estimator)])


def train_all(models_dir: Path = MODELS, seed: int = 42) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict = {}

    demand = generate_demand_frame(seed=seed)
    # Time-based split for demand/pricing: train on past, test on future.
    cutoff = demand["date"].quantile(0.8)
    tr, te = demand[demand.date <= cutoff], demand[demand.date > cutoff]

    # 1) Demand forecasting (regression)
    m = _pipeline(DEMAND_FEATURES, HistGradientBoostingRegressor(random_state=42))
    m.fit(tr[DEMAND_FEATURES], tr["passengers_booked"])
    pred = m.predict(te[DEMAND_FEATURES])
    metrics["demand"] = {
        "mae_passengers": round(float(mean_absolute_error(te.passengers_booked, pred)), 2),
        "rmse_passengers": round(float(np.sqrt(mean_squared_error(te.passengers_booked, pred))), 2),
        "mean_booked_test": round(float(te.passengers_booked.mean()), 1),
        "test_rows": int(len(te)),
    }
    joblib.dump(m, models_dir / "demand_model.joblib")

    # 2) Dynamic pricing (fare regression; transparent rules applied in the API)
    m = _pipeline(PRICE_FEATURES, HistGradientBoostingRegressor(random_state=42))
    m.fit(tr[PRICE_FEATURES], tr["avg_fare_bdt"])
    pred = m.predict(te[PRICE_FEATURES])
    metrics["pricing"] = {
        "mae_bdt": round(float(mean_absolute_error(te.avg_fare_bdt, pred)), 0),
        "rmse_bdt": round(float(np.sqrt(mean_squared_error(te.avg_fare_bdt, pred))), 0),
        "mean_fare_test_bdt": round(float(te.avg_fare_bdt.mean()), 0),
        "test_rows": int(len(te)),
    }
    joblib.dump(m, models_dir / "price_model.joblib")

    # 3) No-show prediction (classification)
    bookings = generate_booking_frame(seed=seed + 1 - 36) if seed == 42 else generate_booking_frame(seed=seed)
    X_tr, X_te, y_tr, y_te = train_test_split(
        bookings[NOSHOW_FEATURES], bookings["no_show"],
        test_size=0.2, random_state=42, stratify=bookings["no_show"])
    m = _pipeline(NOSHOW_FEATURES, HistGradientBoostingClassifier(random_state=42))
    m.fit(X_tr, y_tr)
    proba = m.predict_proba(X_te)[:, 1]
    metrics["no_show"] = {
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 3),
        "accuracy": round(float(accuracy_score(y_te, proba >= 0.5)), 3),
        "base_rate_test": round(float(y_te.mean()), 3),
        "test_rows": int(len(y_te)),
    }
    joblib.dump(m, models_dir / "noshow_model.joblib")

    # 4) Flight delay prediction (classification: delayed = >30 minutes)
    flights = generate_delay_frame(seed=seed + 11)
    X_tr, X_te, y_tr, y_te = train_test_split(
        flights[DELAY_FEATURES], flights["delayed"],
        test_size=0.2, random_state=42, stratify=flights["delayed"])
    m = _pipeline(DELAY_FEATURES, HistGradientBoostingClassifier(random_state=42))
    m.fit(X_tr, y_tr)
    proba = m.predict_proba(X_te)[:, 1]
    metrics["delay"] = {
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 3),
        "accuracy": round(float(accuracy_score(y_te, proba >= 0.5)), 3),
        "base_rate_test": round(float(y_te.mean()), 3),
        "test_rows": int(len(y_te)),
    }
    joblib.dump(m, models_dir / "delay_model.joblib")

    metrics["data"] = {
        "demand_rows": int(len(demand)), "booking_rows": int(len(bookings)),
        "flight_rows": int(len(flights)),
        "note": "Synthetic/model data (seeded); real airline data is not public.",
    }
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train all four models")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(train_all(seed=args.seed), indent=2))
