"""Airline Ticket Intelligence API.

Endpoints: GET /health, POST /predict/demand, POST /predict/price,
POST /predict/no-show, and a small demo page at GET /.
Models are loaded from models/; if artifacts are missing they are trained
on startup (run `python train.py` to pre-train).
"""
from __future__ import annotations

import logging
import time
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse

from app.demo import DEMO_HTML
from app.schemas import (DemandRequest, DemandResponse, NoShowRequest,
                         NoShowResponse, PriceRequest, PriceResponse)
from src.data_gen import ROUTES, _holiday_multiplier

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
INTERNATIONAL = {"DAC-CCU", "DAC-KTM", "DAC-BKK", "DAC-KUL"}

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("airline_api")

app = FastAPI(title="Airline Ticket Intelligence",
              description="Demand forecasting, dynamic pricing and no-show "
                          "prediction for airline ticketing (synthetic-data demo).",
              version="1.0.0")

_models: dict = {}


def _load_models() -> dict:
    if not _models:
        needed = {"demand": "demand_model.joblib", "price": "price_model.joblib",
                  "noshow": "noshow_model.joblib"}
        if not all((MODELS / f).exists() for f in needed.values()):
            from train import train_all
            train_all(MODELS)
        for key, fname in needed.items():
            _models[key] = joblib.load(MODELS / fname)
    return _models


def _date_features(d: date) -> dict:
    mult = float(_holiday_multiplier(pd.DatetimeIndex([pd.Timestamp(d)]))[0])
    return {"day_of_week": d.weekday(), "month": d.month,
            "is_weekend": int(d.weekday() >= 4),
            "is_holiday": int(mult > 1.0), "holiday_mult": mult}


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    logger.info("%s %s -> %s (%.0f ms)", request.method, request.url.path,
                response.status_code, (time.perf_counter() - start) * 1000)
    return response


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": sorted(_load_models())}


@app.post("/predict/demand", response_model=DemandResponse)
def predict_demand(req: DemandRequest):
    _, base_fare, seats, _ = ROUTES[req.route]
    row = {"route": req.route, **_date_features(req.departure_date),
           "promo_flag": req.promo_flag, "avg_lead_days": req.avg_lead_days,
           "price_ratio": req.price_ratio, "base_fare_bdt": base_fare,
           "seats": seats}
    pred = float(_load_models()["demand"].predict(pd.DataFrame([row]))[0])
    pred = max(0.0, min(pred, seats * 1.15))
    return DemandResponse(route=req.route, departure_date=req.departure_date,
                          predicted_passengers=round(pred, 1), seats=seats,
                          predicted_load_factor=round(pred / seats, 3))


@app.post("/predict/price", response_model=PriceResponse)
def predict_price(req: PriceRequest):
    _, base_fare, seats, _ = ROUTES[req.route]
    load = min(req.seats_sold / seats, 1.2)
    feats = _date_features(req.departure_date)
    row = {"route": req.route, "day_of_week": feats["day_of_week"],
           "month": feats["month"], "is_weekend": feats["is_weekend"],
           "is_holiday": feats["is_holiday"], "promo_flag": req.promo_flag,
           "avg_lead_days": req.avg_lead_days, "load_factor": load,
           "base_fare_bdt": base_fare, "seats": seats}
    model_price = float(_load_models()["price"].predict(pd.DataFrame([row]))[0])

    # Transparent business rules on top of the model price.
    price, adjustments = model_price, []
    if load >= 0.85:
        price *= 1.10; adjustments.append("load >= 85%: +10% scarcity premium")
    elif load <= 0.40:
        price *= 0.93; adjustments.append("load <= 40%: -7% stimulation discount")
    if req.avg_lead_days < 3:
        price *= 1.08; adjustments.append("departure < 3 days: +8% late-booking premium")
    elif req.avg_lead_days > 45:
        price *= 0.95; adjustments.append("booked > 45 days ahead: -5% early-bird discount")
    if feats["is_holiday"]:
        price *= 1.06; adjustments.append("holiday window: +6% peak premium")
    floor, cap = base_fare * 0.70, base_fare * 1.80
    if price < floor:
        price = floor; adjustments.append("clamped to floor 0.70x base fare")
    if price > cap:
        price = cap; adjustments.append("clamped to cap 1.80x base fare")

    return PriceResponse(route=req.route, departure_date=req.departure_date,
                         suggested_price_bdt=round(price, 0),
                         base_fare_bdt=base_fare, load_factor=round(load, 3),
                         model_price_bdt=round(model_price, 0),
                         adjustments=adjustments)


@app.post("/predict/no-show", response_model=NoShowResponse)
def predict_no_show(req: NoShowRequest):
    row = {"route": req.route, "fare_class": req.fare_class,
           "channel": req.channel, "lead_days": req.lead_days,
           "group_size": req.group_size,
           "refundable": int(req.fare_class != "economy_saver"),
           "price_ratio": req.price_ratio, "day_of_week": req.day_of_week,
           "is_international": int(req.route in INTERNATIONAL)}
    p = float(_load_models()["noshow"].predict_proba(pd.DataFrame([row]))[0, 1])
    if p < 0.08:
        band, rec = "low", "Standard handling; no overbooking allowance needed for this booking."
    elif p < 0.18:
        band, rec = "medium", "Send a reminder/confirmation message before departure."
    else:
        band, rec = "high", ("High no-show risk: request reconfirmation and count this "
                             "seat toward the flight's overbooking allowance.")
    return NoShowResponse(no_show_probability=round(p, 3), risk_band=band,
                          recommendation=rec)



@app.get("/", response_class=HTMLResponse)
def demo():
    return DEMO_HTML
