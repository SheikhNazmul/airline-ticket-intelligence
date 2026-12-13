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


DEMO_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Airline Ticket Intelligence</title>
<style>
:root{--navy:#0B3C5D;--teal:#1D8A99;--bg:#eef4f7;--card:#fff;--muted:#5b7183;--line:#d8e4ea}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;background:var(--bg);color:#16303f}
header{background:linear-gradient(135deg,var(--navy),var(--teal));color:#fff;padding:44px 20px 34px;text-align:center}
header h1{margin:0 0 8px;font-size:clamp(26px,5vw,40px)}
header p{margin:0 auto;max-width:640px;opacity:.92}
.badge{display:inline-block;margin-top:16px;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.45);
  padding:5px 14px;border-radius:999px;font-size:13px}
.metrics{display:flex;flex-wrap:wrap;gap:12px;justify-content:center;max-width:980px;margin:-22px auto 0;padding:0 16px}
.metric{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 22px;text-align:center;
  box-shadow:0 6px 18px rgba(11,60,93,.10);min-width:180px;flex:1}
.metric b{display:block;font-size:24px;color:var(--navy)}
.metric span{font-size:13px;color:var(--muted)}
main{max-width:980px;margin:26px auto;padding:0 16px 10px}
.tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px}
.tabs button{flex:1;min-width:170px;padding:13px 10px;border:1px solid var(--line);background:var(--card);
  border-radius:12px;font-size:15px;font-weight:600;color:var(--navy);cursor:pointer}
.tabs button.active{background:var(--navy);color:#fff;border-color:var(--navy)}
.card{display:none;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:24px;
  box-shadow:0 6px 18px rgba(11,60,93,.08)}
.card.active{display:block}
.card h2{margin:0 0 4px;color:var(--navy)}
.card .sub{margin:0 0 18px;color:var(--muted);font-size:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px}
label{display:block;font-size:13px;font-weight:600;color:var(--navy);margin-bottom:5px}
input,select{width:100%;padding:10px;border:1px solid var(--line);border-radius:9px;font-size:15px;background:#fbfdff}
.check{display:flex;align-items:center;gap:8px;padding-top:26px;font-size:14px}
.check input{width:auto}
.run{margin-top:20px;background:var(--teal);color:#fff;border:0;padding:13px 30px;border-radius:10px;
  font-size:16px;font-weight:700;cursor:pointer}
.run:disabled{opacity:.55;cursor:wait}
.result{margin-top:20px;background:#f4f9fb;border:1px solid var(--line);border-radius:12px;padding:18px;display:none}
.result.show{display:block}
.big{font-size:34px;font-weight:800;color:var(--navy)}
.big small{font-size:15px;font-weight:600;color:var(--muted)}
.bar{height:14px;background:#e1edf2;border-radius:999px;overflow:hidden;margin:10px 0 6px}
.bar i{display:block;height:100%;background:linear-gradient(90deg,var(--teal),var(--navy));border-radius:999px;transition:width .5s}
.note{color:var(--muted);font-size:14px}
ul.adj{margin:8px 0 0;padding-left:20px;color:#33566b;font-size:14px}
.pill{display:inline-block;padding:4px 14px;border-radius:999px;color:#fff;font-weight:700;font-size:14px;text-transform:capitalize}
.pill.low{background:#2e9e5b}.pill.medium{background:#e0a100}.pill.high{background:#d64545}
.error{color:#b3261e;font-weight:600}
footer{text-align:center;color:var(--muted);font-size:14px;padding:26px 16px 40px}
footer a{color:var(--teal);font-weight:600;text-decoration:none}
</style></head><body>
<header>
  <h1>✈️ Airline Ticket Intelligence</h1>
  <p>Machine-learning tools for airline ticketing — demand forecasting, dynamic pricing and no-show prediction, served as a FastAPI service.</p>
  <span class="badge">Synthetic / model data demo — real airline data is not public</span>
</header>

<section class="metrics">
  <div class="metric"><b>6.79</b><span>Demand MAE (passengers)</span></div>
  <div class="metric"><b>৳855</b><span>Pricing MAE</span></div>
  <div class="metric"><b>0.693</b><span>No-show ROC-AUC</span></div>
</section>

<main>
  <nav class="tabs">
    <button id="tab-demand" class="active" onclick="show('demand')">📈 Demand Forecast</button>
    <button id="tab-price" onclick="show('price')">💰 Dynamic Pricing</button>
    <button id="tab-noshow" onclick="show('noshow')">🧍 No-Show Prediction</button>
  </nav>

  <section class="card active" id="card-demand">
    <h2>Demand Forecast</h2>
    <p class="sub">How many passengers will book this flight?</p>
    <div class="grid">
      <div><label>Route</label><select id="d-route"></select></div>
      <div><label>Departure date</label><input type="date" id="d-date"></div>
      <div><label>Avg. booking lead (days)</label><input type="number" id="d-lead" value="21" min="0" max="120"></div>
      <div><label>Planned fare vs base fare (×)</label><input type="number" id="d-ratio" value="1.0" step="0.05" min="0.5" max="2"></div>
      <div class="check"><input type="checkbox" id="d-promo"><span>Promo running</span></div>
    </div>
    <button class="run" id="d-btn" onclick="runDemand()">Forecast demand</button>
    <div class="result" id="d-out"></div>
  </section>

  <section class="card" id="card-price">
    <h2>Dynamic Pricing</h2>
    <p class="sub">What price should this flight sell at right now?</p>
    <div class="grid">
      <div><label>Route</label><select id="p-route"></select></div>
      <div><label>Departure date</label><input type="date" id="p-date"></div>
      <div><label>Seats already sold</label><input type="number" id="p-sold" value="90" min="0"></div>
      <div><label>Avg. booking lead (days)</label><input type="number" id="p-lead" value="21" min="0" max="120"></div>
      <div class="check"><input type="checkbox" id="p-promo"><span>Promo running</span></div>
    </div>
    <button class="run" id="p-btn" onclick="runPrice()">Suggest price</button>
    <div class="result" id="p-out"></div>
  </section>

  <section class="card" id="card-noshow">
    <h2>No-Show Prediction</h2>
    <p class="sub">How likely is this passenger to not show up?</p>
    <div class="grid">
      <div><label>Route</label><select id="n-route"></select></div>
      <div><label>Departure date</label><input type="date" id="n-date"></div>
      <div><label>Fare class</label><select id="n-class">
        <option value="economy_saver">Economy Saver</option>
        <option value="economy_flex">Economy Flex</option>
        <option value="business">Business</option></select></div>
      <div><label>Booking channel</label><select id="n-channel">
        <option value="website">Website</option><option value="app">App</option>
        <option value="agent">Agent</option><option value="ota">OTA</option></select></div>
      <div><label>Booked days before departure</label><input type="number" id="n-lead" value="30" min="0" max="365"></div>
      <div><label>Group size</label><input type="number" id="n-group" value="1" min="1" max="20"></div>
      <div><label>Fare paid vs base fare (×)</label><input type="number" id="n-ratio" value="1.0" step="0.05" min="0.3" max="3"></div>
    </div>
    <button class="run" id="n-btn" onclick="runNoShow()">Predict no-show risk</button>
    <div class="result" id="n-out"></div>
  </section>
</main>

<footer>
  Built by <b>Sheikh Nazmul Islam</b> ·
  <a href="https://github.com/SheikhNazmul/airline-ticket-intelligence">GitHub</a> ·
  <a href="/docs">API docs</a>
</footer>

<script>
const ROUTES = ["DAC-CGP","DAC-CXB","DAC-ZYL","DAC-JSR","DAC-BZL",
                "DAC-RJH","DAC-CCU","DAC-KTM","DAC-BKK","DAC-KUL"];
const NAMES = {"DAC-CGP":"Dhaka → Chattogram","DAC-CXB":"Dhaka → Cox's Bazar",
  "DAC-ZYL":"Dhaka → Sylhet","DAC-JSR":"Dhaka → Jashore","DAC-BZL":"Dhaka → Barishal",
  "DAC-RJH":"Dhaka → Rajshahi","DAC-CCU":"Dhaka → Kolkata","DAC-KTM":"Dhaka → Kathmandu",
  "DAC-BKK":"Dhaka → Bangkok","DAC-KUL":"Dhaka → Kuala Lumpur"};
for (const id of ["d-route","p-route","n-route"]) {
  const sel = document.getElementById(id);
  for (const r of ROUTES) sel.add(new Option(r + " · " + NAMES[r], r));
}
const in14 = new Date(Date.now() + 14*864e5).toISOString().slice(0,10);
for (const id of ["d-date","p-date","n-date"]) document.getElementById(id).value = in14;

function show(name) {
  for (const n of ["demand","price","noshow"]) {
    document.getElementById("card-"+n).classList.toggle("active", n === name);
    document.getElementById("tab-"+n).classList.toggle("active", n === name);
  }
}
const $ = id => document.getElementById(id);
const bdt = n => "৳" + Math.round(n).toLocaleString("en-IN");

async function post(url, body) {
  const r = await fetch(url, {method:"POST",
    headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
  if (!r.ok) throw new Error("API error " + r.status + " — please check the inputs and try again.");
  return r.json();
}
async function run(btnId, outId, label, fn) {
  const btn = $(btnId), out = $(outId);
  btn.disabled = true; btn.textContent = "Predicting…";
  out.className = "result show"; out.innerHTML = '<span class="note">Running the model…</span>';
  try { out.innerHTML = await fn(); }
  catch (e) { out.innerHTML = '<span class="error">⚠️ ' + e.message + '</span>'; }
  btn.disabled = false; btn.textContent = label;
}

function runDemand() {
  run("d-btn","d-out","Forecast demand", async () => {
    const d = await post("/predict/demand", {
      route: $("d-route").value, departure_date: $("d-date").value,
      avg_lead_days: +$("d-lead").value, price_ratio: +$("d-ratio").value,
      promo_flag: $("d-promo").checked ? 1 : 0});
    const pct = Math.min(d.predicted_load_factor * 100, 100);
    return `<div class="big">${d.predicted_passengers.toFixed(0)} <small>predicted passengers</small></div>
      <div class="bar"><i style="width:${pct}%"></i></div>
      <span class="note">Load factor ${(d.predicted_load_factor*100).toFixed(0)}% of ${d.seats} seats · ${d.route} · ${d.departure_date}</span>`;
  });
}
function runPrice() {
  run("p-btn","p-out","Suggest price", async () => {
    const p = await post("/predict/price", {
      route: $("p-route").value, departure_date: $("p-date").value,
      seats_sold: +$("p-sold").value, avg_lead_days: +$("p-lead").value,
      promo_flag: $("p-promo").checked ? 1 : 0});
    const adj = p.adjustments.length
      ? "<ul class='adj'>" + p.adjustments.map(a => "<li>" + a + "</li>").join("") + "</ul>"
      : '<div class="note">No business-rule adjustments applied.</div>';
    return `<div class="big">${bdt(p.suggested_price_bdt)} <small>suggested fare</small></div>
      <span class="note">Base fare ${bdt(p.base_fare_bdt)} · model price ${bdt(p.model_price_bdt)} ·
      current load ${(p.load_factor*100).toFixed(0)}%</span>${adj}`;
  });
}
function runNoShow() {
  run("n-btn","n-out","Predict no-show risk", async () => {
    const dow = (new Date($("n-date").value + "T00:00:00").getDay() + 6) % 7; // Mon=0
    const n = await post("/predict/no-show", {
      route: $("n-route").value, fare_class: $("n-class").value,
      channel: $("n-channel").value, lead_days: +$("n-lead").value,
      group_size: +$("n-group").value, price_ratio: +$("n-ratio").value,
      day_of_week: dow});
    const pct = (n.no_show_probability * 100).toFixed(1);
    return `<div class="big">${pct}% <small>no-show probability</small>
      <span class="pill ${n.risk_band}">${n.risk_band} risk</span></div>
      <div class="bar"><i style="width:${pct}%"></i></div>
      <span class="note">${n.recommendation}</span>`;
  });
}
</script>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
def demo():
    return DEMO_HTML
