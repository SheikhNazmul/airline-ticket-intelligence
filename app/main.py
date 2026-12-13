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
:root{--bg:#09090B;--panel:#18181B;--input:#1C1C1F;--border:#27272A;
  --text:#FAFAFA;--secondary:#A1A1AA;--muted:#71717A}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;
  background:var(--bg);color:var(--text);font-size:15px;line-height:1.55;
  -webkit-font-smoothing:antialiased}
a{color:inherit;text-decoration:none}
.topbar{position:sticky;top:0;z-index:10;background:var(--bg);
  border-bottom:1px solid var(--border)}
.topbar-inner{max-width:1100px;margin:0 auto;padding:0 24px;height:64px;
  display:flex;align-items:center;gap:32px}
.logo{font-weight:600;font-size:15px;white-space:nowrap}
.topnav{display:flex;gap:24px;margin-left:auto}
.topnav a{color:var(--secondary);font-size:14px;cursor:pointer}
.topnav a:hover{color:var(--text)}
.btn-github{background:var(--text);color:#000;font-size:14px;font-weight:500;
  padding:7px 16px;border-radius:6px;white-space:nowrap}
.btn-github:hover{background:#E4E4E7}
.container{max-width:1100px;margin:0 auto;padding:0 24px}
.hero{padding:72px 0 48px}
.eyebrow{color:var(--muted);font-size:13px;letter-spacing:.04em;
  text-transform:uppercase;margin:0 0 16px}
.hero h1{font-size:44px;font-weight:700;letter-spacing:-.02em;
  line-height:1.1;margin:0 0 16px}
.hero p{color:var(--secondary);max-width:620px;margin:0 0 12px}
.hero .honesty{color:var(--muted);font-size:13px;margin:0}
.metrics{display:flex;flex-wrap:wrap;border-top:1px solid var(--border);
  border-bottom:1px solid var(--border)}
.metric{flex:1;min-width:180px;padding:24px 24px 24px 0}
.metric+.metric{border-left:1px solid var(--border);padding-left:24px}
.metric .num{color:var(--muted);font-size:12px;margin-bottom:8px}
.metric b{display:block;font-size:28px;font-weight:600;letter-spacing:-.01em}
.metric span{color:var(--secondary);font-size:13px}
.tabs{display:flex;gap:28px;margin:56px 0 0;border-bottom:1px solid var(--border)}
.tabs button{background:none;border:0;border-bottom:2px solid transparent;
  color:var(--secondary);font-size:15px;font-family:inherit;
  padding:0 0 12px;margin-bottom:-1px;cursor:pointer}
.tabs button:hover{color:var(--text)}
.tabs button.active{color:var(--text);border-bottom-color:var(--text);font-weight:500}
.card{display:none;padding:36px 0 64px}
.card.active{display:block}
.card h2{font-size:24px;font-weight:600;letter-spacing:-.01em;margin:0 0 6px}
.card .sub{color:var(--secondary);margin:0 0 28px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px}
label{display:block;font-size:14px;color:var(--secondary);margin-bottom:6px}
input,select{width:100%;padding:9px 12px;background:var(--input);
  border:1px solid var(--border);border-radius:6px;font-size:14px;
  color:var(--text);font-family:inherit;color-scheme:dark}
input:focus,select:focus{outline:none;border-color:#52525B}
.check{display:flex;align-items:center;gap:8px;padding-top:30px;
  font-size:14px;color:var(--secondary)}
.check input{width:auto;accent-color:#FAFAFA}
.run{margin-top:28px;background:var(--text);color:#000;border:0;
  padding:10px 22px;border-radius:6px;font-size:14px;font-weight:500;
  font-family:inherit;cursor:pointer}
.run:hover{background:#E4E4E7}
.run:disabled{opacity:.5;cursor:wait}
.result{margin-top:28px;background:var(--panel);border:1px solid var(--border);
  border-radius:8px;padding:24px;display:none}
.result.show{display:block}
.big{font-size:36px;font-weight:600;letter-spacing:-.02em}
.big small{font-size:14px;font-weight:400;color:var(--secondary)}
.bar{height:6px;background:#27272A;border-radius:3px;overflow:hidden;margin:16px 0 10px}
.bar i{display:block;height:100%;background:#FAFAFA;transition:width .5s}
.note{color:var(--secondary);font-size:14px}
ul.adj{margin:12px 0 0;padding-left:18px;color:var(--secondary);font-size:14px}
.risk{font-size:14px;font-weight:600;color:var(--text)}
.error{color:#F87171;font-size:14px}
footer{border-top:1px solid var(--border)}
.footer-inner{max-width:1100px;margin:0 auto;padding:28px 24px 40px;
  color:var(--muted);font-size:13px;display:flex;gap:8px;flex-wrap:wrap}
.footer-inner a{color:var(--secondary)}
.footer-inner a:hover{color:var(--text)}
@media(max-width:640px){
  .topnav{display:none}
  .hero{padding:48px 0 36px}
  .hero h1{font-size:32px}
  .metric+.metric{border-left:0;padding-left:0}
  .tabs{gap:18px;overflow-x:auto}
  .tabs button{white-space:nowrap}
}
</style></head><body>

<div class="topbar"><div class="topbar-inner">
  <a class="logo" href="/">✈ Airline Ticket Intelligence</a>
  <nav class="topnav">
    <a onclick="show('demand')">Demand</a>
    <a onclick="show('price')">Pricing</a>
    <a onclick="show('noshow')">No-Show</a>
    <a href="/docs">API Docs</a>
  </nav>
  <a class="btn-github" href="https://github.com/SheikhNazmul/airline-ticket-intelligence">GitHub</a>
</div></div>

<div class="container">
  <section class="hero">
    <p class="eyebrow">Machine-learning tools for airline ticketing</p>
    <h1>Forecast demand. Price smarter.</h1>
    <p>Demand forecasting, dynamic pricing and no-show prediction for airline
    ticketing, served as a FastAPI service.</p>
    <p class="honesty">Synthetic / model data demo — real airline data is not public.</p>
  </section>

  <section class="metrics">
    <div class="metric"><div class="num">01</div><b>6.79</b><span>Demand MAE (passengers)</span></div>
    <div class="metric"><div class="num">02</div><b>৳855</b><span>Pricing MAE</span></div>
    <div class="metric"><div class="num">03</div><b>0.693</b><span>No-show ROC-AUC</span></div>
  </section>

  <nav class="tabs">
    <button id="tab-demand" class="active" onclick="show('demand')">Demand Forecast</button>
    <button id="tab-price" onclick="show('price')">Dynamic Pricing</button>
    <button id="tab-noshow" onclick="show('noshow')">No-Show Prediction</button>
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
    <button class="run" id="d-btn" onclick="runDemand()">Predict →</button>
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
    <button class="run" id="p-btn" onclick="runPrice()">Predict →</button>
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
    <button class="run" id="n-btn" onclick="runNoShow()">Predict →</button>
    <div class="result" id="n-out"></div>
  </section>
</div>

<footer><div class="footer-inner">
  <span>Built by Sheikh Nazmul Islam</span><span>·</span>
  <a href="https://github.com/SheikhNazmul/airline-ticket-intelligence">GitHub</a><span>·</span>
  <a href="/docs">API docs</a>
</div></footer>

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
  catch (e) { out.innerHTML = '<span class="error">' + e.message + '</span>'; }
  btn.disabled = false; btn.textContent = label;
}

function runDemand() {
  run("d-btn","d-out","Predict →", async () => {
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
  run("p-btn","p-out","Predict →", async () => {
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
  run("n-btn","n-out","Predict →", async () => {
    const dow = (new Date($("n-date").value + "T00:00:00").getDay() + 6) % 7; // Mon=0
    const n = await post("/predict/no-show", {
      route: $("n-route").value, fare_class: $("n-class").value,
      channel: $("n-channel").value, lead_days: +$("n-lead").value,
      group_size: +$("n-group").value, price_ratio: +$("n-ratio").value,
      day_of_week: dow});
    const pct = (n.no_show_probability * 100).toFixed(1);
    const band = n.risk_band.charAt(0).toUpperCase() + n.risk_band.slice(1);
    return `<div class="big">${pct}% <small>no-show probability</small></div>
      <div class="bar"><i style="width:${pct}%"></i></div>
      <span class="risk">${band} risk.</span> <span class="note">${n.recommendation}</span>`;
  });
}
</script>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
def demo():
    return DEMO_HTML
