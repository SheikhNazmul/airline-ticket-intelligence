"""Airline Ticket Intelligence API.

Endpoints: GET /health, POST /predict/demand, POST /predict/price,
POST /predict/no-show, and a small demo page at GET /.
Models are loaded from models/; if artifacts are missing they are trained
on startup (run `python train.py` to pre-train).
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.schemas import (DemandRequest, DemandResponse, NoShowRequest,
                         NoShowResponse, PriceRequest, PriceResponse)
from src.data_gen import ROUTES, _holiday_multiplier

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
INTERNATIONAL = {"DAC-CCU", "DAC-KTM", "DAC-BKK", "DAC-KUL"}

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


DEMO_HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>Airline Ticket Intelligence</title>
<style>body{font-family:system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 16px}
h1{color:#0B3C5D}button{background:#1D8A99;color:#fff;border:0;padding:10px 18px;border-radius:6px;cursor:pointer}
pre{background:#f4f6f8;padding:14px;border-radius:6px;overflow:auto}label{display:block;margin:10px 0 4px}
input,select{padding:8px;width:100%}</style></head><body>
<h1>✈️ Airline Ticket Intelligence</h1>
<p>Demand forecasting · Dynamic pricing · No-show prediction (synthetic-data demo)</p>
<label>Route</label><select id="route">
<option>DAC-CGP</option><option>DAC-CXB</option><option>DAC-ZYL</option><option>DAC-JSR</option>
<option>DAC-BZL</option><option>DAC-RJH</option><option>DAC-CCU</option><option>DAC-KTM</option>
<option>DAC-BKK</option><option>DAC-KUL</option></select>
<label>Departure date</label><input type="date" id="date">
<label>Seats already sold (for pricing)</label><input type="number" id="sold" value="90">
<p><button onclick="run()">Predict demand + price</button></p>
<pre id="out">Results will appear here…</pre>
<script>
document.getElementById('date').value = new Date(Date.now()+14*864e5).toISOString().slice(0,10);
async function run(){
  const route=document.getElementById('route').value, d=document.getElementById('date').value;
  const sold=+document.getElementById('sold').value;
  const post=async(u,b)=>(await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)})).json();
  const demand=await post('/predict/demand',{route,departure_date:d});
  const price=await post('/predict/price',{route,departure_date:d,seats_sold:sold});
  document.getElementById('out').textContent=JSON.stringify({demand,price},null,2);
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def demo():
    return DEMO_HTML
