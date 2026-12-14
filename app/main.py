"""Airline Ticket Intelligence API.

Endpoints: GET /health, POST /predict/demand, POST /predict/price,
POST /predict/no-show, POST /predict/delay, and a demo page at GET /.
Models are loaded from models/; if artifacts are missing they are trained
on startup (run `python train.py` to pre-train).
"""
from __future__ import annotations

import json
import logging
import uuid
import time
from datetime import date

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from app.config import METRICS_PATH
from app.demo import DEMO_HTML
from app.models import load_models
from app.pricing import apply_pricing_rules
from app.risk import delay_reasons, delay_risk_band, risk_band
from app.schemas import (DelayRequest, DelayResponse, DemandRequest,
                         DemandResponse, NoShowRequest, NoShowResponse,
                         PriceRequest, PriceResponse, RouteInfo)
from src.data_gen import ROUTES, is_international
from src.features import date_features as _date_features



logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("airline_api")


app = FastAPI(title="Airline Ticket Intelligence",
              description="Demand forecasting, dynamic pricing, no-show and "
                          "flight delay prediction for airline ticketing "
                          "(synthetic-data demo).",
              version="1.2.0")



app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = uuid.uuid4().hex[:12]
    logger.info("%s %s -> %s (%.0f ms)", request.method, request.url.path,
                response.status_code, (time.perf_counter() - start) * 1000)
    return response


@app.get("/health")
def health():
    return {"status": "ok", "version": app.version,
            "models_loaded": sorted(load_models())}


@app.post("/predict/demand", response_model=DemandResponse)
def predict_demand(req: DemandRequest):
    _, base_fare, seats, _ = ROUTES[req.route]
    row = {"route": req.route, **_date_features(req.departure_date),
           "promo_flag": req.promo_flag, "avg_lead_days": req.avg_lead_days,
           "price_ratio": req.price_ratio, "base_fare_bdt": base_fare,
           "seats": seats}
    pred = float(load_models()["demand"].predict(pd.DataFrame([row]))[0])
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
    model_price = float(load_models()["price"].predict(pd.DataFrame([row]))[0])

    price, adjustments = apply_pricing_rules(
        model_price, base_fare, load, req.avg_lead_days, bool(feats["is_holiday"]))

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
           "is_international": int(is_international(req.route))}
    p = float(load_models()["noshow"].predict_proba(pd.DataFrame([row]))[0, 1])
    band, rec = risk_band(p)
    return NoShowResponse(no_show_probability=round(p, 3), risk_band=band,
                          recommendation=rec)



@app.post("/predict/delay", response_model=DelayResponse)
def predict_delay(req: DelayRequest):
    feats = _date_features(req.departure_date)
    row = {"route": req.route, "month": feats["month"],
           "day_of_week": feats["day_of_week"],
           "is_weekend": feats["is_weekend"],
           "is_holiday": feats["is_holiday"],
           "departure_hour": req.departure_hour, "weather": req.weather,
           "turnaround_minutes": req.turnaround_minutes,
           "is_international": int(is_international(req.route))}
    p = float(load_models()["delay"].predict_proba(pd.DataFrame([row]))[0, 1])
    band, rec = delay_risk_band(p)
    reasons = delay_reasons(feats["month"], req.departure_hour, req.weather,
                            req.turnaround_minutes, bool(feats["is_holiday"]),
                            bool(feats["is_weekend"]))
    return DelayResponse(route=req.route, departure_date=req.departure_date,
                         delay_probability=round(p, 3), risk_band=band,
                         recommendation=rec, reasons=reasons)


@app.get("/", response_class=HTMLResponse)
def demo():
    return DEMO_HTML

@app.get("/routes", response_model=list[RouteInfo])
def list_routes():
    """All routes the models serve, with base fare and capacity."""
    return [RouteInfo(route=r, base_fare_bdt=fare, seats=seats,
                      flights_per_day=flights, international=is_international(r))
            for r, (_, fare, seats, flights) in ROUTES.items()]

@app.get("/metrics")
def metrics():
    """Held-out evaluation metrics written by train.py."""
    path = METRICS_PATH
    return json.loads(path.read_text()) if path.exists() else {}
