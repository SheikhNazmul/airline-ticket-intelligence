"""Demo page HTML served at GET / (kept separate from API logic)."""

DEMO_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Airline Ticket Intelligence</title>
<style>
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;
  background:#EEF3F6;color:#1F2A33;font-size:15px;line-height:1.55}
a{text-decoration:none}
.topbar{background:#0B3C5D;color:#fff}
.topbar-inner{max-width:980px;margin:0 auto;padding:14px 20px;
  display:flex;align-items:center;gap:24px;flex-wrap:wrap}
.logo{color:#fff;font-weight:600;font-size:17px}
.topnav{display:flex;gap:20px;margin-left:auto}
.topnav a{color:#C9DCE8;font-size:14px;cursor:pointer}
.topnav a:hover{color:#fff}
.btn-github{background:#1D8A99;color:#fff;font-size:14px;font-weight:500;
  padding:7px 16px;border-radius:6px}
.btn-github:hover{background:#17707D}
.container{max-width:980px;margin:0 auto;padding:0 20px 56px}
.hero{text-align:center;padding:48px 0 28px}
.hero h1{font-size:36px;color:#0B3C5D;margin:0 0 10px;letter-spacing:-.01em}
.hero p{color:#4A5B68;max-width:640px;margin:0 auto 8px}
.hero .honesty{color:#7A8B97;font-size:13px}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));
  gap:16px;margin:24px 0 36px}
.metric{background:#fff;border:1px solid #D8E2E9;border-radius:10px;
  padding:20px;text-align:center}
.metric b{display:block;font-size:30px;color:#0B3C5D}
.metric span{color:#5B6E7C;font-size:13px}
.tabs{display:flex;justify-content:center;gap:10px;flex-wrap:wrap;margin-bottom:20px}
.tabs button{background:#fff;border:1px solid #C4D3DD;color:#0B3C5D;
  font-size:15px;font-family:inherit;font-weight:500;padding:10px 24px;
  border-radius:8px;cursor:pointer}
.tabs button:hover{border-color:#1D8A99}
.tabs button.active{background:#0B3C5D;border-color:#0B3C5D;color:#fff}
.card{display:none;background:#fff;border:1px solid #D8E2E9;border-radius:12px;
  padding:32px}
.card.active{display:block}
.card h2{font-size:22px;color:#0B3C5D;margin:0 0 4px;text-align:center}
.card .sub{color:#5B6E7C;margin:0 0 26px;text-align:center}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px}
label{display:block;font-size:14px;color:#3E4F5C;margin-bottom:6px}
input,select{width:100%;padding:9px 12px;background:#fff;
  border:1px solid #C4D3DD;border-radius:6px;font-size:14px;
  color:#1F2A33;font-family:inherit}
input:focus,select:focus{outline:none;border-color:#1D8A99}
.check{display:flex;align-items:center;gap:8px;padding-top:30px;
  font-size:14px;color:#3E4F5C}
.check input{width:auto;accent-color:#1D8A99}
.run{display:block;margin:28px auto 0;background:#1D8A99;color:#fff;border:0;
  padding:11px 34px;border-radius:8px;font-size:15px;font-weight:500;
  font-family:inherit;cursor:pointer}
.run:hover{background:#17707D}
.run:disabled{opacity:.55;cursor:wait}
.result{margin-top:26px;background:#F2F7F9;border:1px solid #D8E2E9;
  border-radius:10px;padding:24px;display:none;text-align:center}
.result.show{display:block}
.big{font-size:36px;font-weight:600;color:#0B3C5D}
.big small{font-size:14px;font-weight:400;color:#5B6E7C}
.bar{height:8px;background:#DCE7ED;border-radius:4px;overflow:hidden;
  margin:16px auto 10px;max-width:520px}
.bar i{display:block;height:100%;background:#1D8A99;transition:width .5s}
.note{color:#5B6E7C;font-size:14px}
ul.adj{margin:12px auto 0;padding-left:18px;color:#5B6E7C;font-size:14px;
  text-align:left;max-width:520px}
.risk{font-size:14px;font-weight:600;color:#0B3C5D}
.error{color:#B3261E;font-size:14px}
footer{border-top:1px solid #D8E2E9;background:#fff}
.footer-inner{max-width:980px;margin:0 auto;padding:24px 20px 32px;
  color:#7A8B97;font-size:13px;text-align:center}
.footer-inner a{color:#1D8A99}
@media(max-width:640px){
  .topnav{display:none}
  .hero h1{font-size:28px}
  .card{padding:22px 18px}
}
</style></head><body>

<div class="topbar"><div class="topbar-inner">
  <a class="logo" href="/">✈ Airline Ticket Intelligence</a>
  <nav class="topnav">
    <a onclick="show('demand')">Demand</a>
    <a onclick="show('price')">Pricing</a>
    <a onclick="show('noshow')">No-Show</a>
    <a onclick="show('delay')">Delay</a>
    <a href="/docs">API Docs</a>
  </nav>
  <a class="btn-github" href="https://github.com/SheikhNazmul/airline-ticket-intelligence">GitHub</a>
</div></div>

<div class="container">
  <section class="hero">
    <h1>Airline Ticket Intelligence</h1>
    <p>Demand forecasting, dynamic pricing, no-show and flight delay
    prediction for airline ticketing, served as a FastAPI service.</p>
    <p class="honesty">Synthetic / model data demo — real airline data is not public.</p>
  </section>

  <section class="metrics">
    <div class="metric"><b>6.79</b><span>Demand MAE (passengers)</span></div>
    <div class="metric"><b>BDT 855</b><span>Pricing MAE</span></div>
    <div class="metric"><b>0.693</b><span>No-show ROC-AUC</span></div>
    <div class="metric"><b>0.699</b><span>Delay ROC-AUC</span></div>
  </section>

  <nav class="tabs" role="tablist" aria-label="Prediction tools">
    <button id="tab-demand" class="active" onclick="show('demand')">Demand Forecast</button>
    <button id="tab-price" onclick="show('price')">Dynamic Pricing</button>
    <button id="tab-noshow" onclick="show('noshow')">No-Show Prediction</button>
    <button id="tab-delay" onclick="show('delay')">Flight Delay</button>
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
    <button class="run" id="d-btn" onclick="runDemand()">Predict</button>
    <div class="result" id="d-out" aria-live="polite"></div>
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
    <button class="run" id="p-btn" onclick="runPrice()">Predict</button>
    <div class="result" id="p-out" aria-live="polite"></div>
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
    <button class="run" id="n-btn" onclick="runNoShow()">Predict</button>
    <div class="result" id="n-out" aria-live="polite"></div>
  </section>

  <section class="card" id="card-delay">
    <h2>Flight Delay</h2>
    <p class="sub">How likely is this flight to depart more than 30 minutes late?</p>
    <div class="grid">
      <div><label>Route</label><select id="f-route"></select></div>
      <div><label>Departure date</label><input type="date" id="f-date"></div>
      <div><label>Departure hour (0–23)</label><input type="number" id="f-hour" value="9" min="0" max="23"></div>
      <div><label>Weather</label><select id="f-weather">
        <option value="clear">Clear</option><option value="rain">Rain</option>
        <option value="fog">Fog</option><option value="storm">Storm</option></select></div>
      <div><label>Turnaround time (minutes)</label><input type="number" id="f-turn" value="60" min="20" max="240"></div>
    </div>
    <button class="run" id="f-btn" onclick="runDelay()">Predict</button>
    <div class="result" id="f-out" aria-live="polite"></div>
  </section>
</div>

<footer><div class="footer-inner">
  Metrics from held-out test split (see /metrics).<br>Built by Sheikh Nazmul Islam ·
  <a href="https://github.com/SheikhNazmul/airline-ticket-intelligence">GitHub</a> ·
  <a href="/docs">API docs</a>
</div></footer>

<script>
const ROUTES = ["DAC-CGP","DAC-CXB","DAC-ZYL","DAC-JSR","DAC-BZL",
                "DAC-RJH","DAC-CCU","DAC-KTM","DAC-BKK","DAC-KUL"];
const NAMES = {"DAC-CGP":"Dhaka → Chattogram","DAC-CXB":"Dhaka → Cox's Bazar",
  "DAC-ZYL":"Dhaka → Sylhet","DAC-JSR":"Dhaka → Jashore","DAC-BZL":"Dhaka → Barishal",
  "DAC-RJH":"Dhaka → Rajshahi","DAC-CCU":"Dhaka → Kolkata","DAC-KTM":"Dhaka → Kathmandu",
  "DAC-BKK":"Dhaka → Bangkok","DAC-KUL":"Dhaka → Kuala Lumpur"};
for (const id of ["d-route","p-route","n-route","f-route"]) {
  const sel = document.getElementById(id);
  for (const r of ROUTES) sel.add(new Option(r + " · " + NAMES[r], r));
}
const in14 = new Date(Date.now() + 14*864e5).toISOString().slice(0,10);
for (const id of ["d-date","p-date","n-date","f-date"]) document.getElementById(id).value = in14;

function show(name) {
  for (const n of ["demand","price","noshow","delay"]) {
    document.getElementById("card-"+n).classList.toggle("active", n === name);
    document.getElementById("tab-"+n).classList.toggle("active", n === name);
  }
}
const $ = id => document.getElementById(id);
const bdt = n => "BDT " + Math.round(n).toLocaleString("en-IN");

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
  run("d-btn","d-out","Predict", async () => {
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
  run("p-btn","p-out","Predict", async () => {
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
  run("n-btn","n-out","Predict", async () => {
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
function runDelay() {
  run("f-btn","f-out","Predict", async () => {
    const f = await post("/predict/delay", {
      route: $("f-route").value, departure_date: $("f-date").value,
      departure_hour: +$("f-hour").value, weather: $("f-weather").value,
      turnaround_minutes: +$("f-turn").value});
    const pct = (f.delay_probability * 100).toFixed(1);
    const band = f.risk_band.charAt(0).toUpperCase() + f.risk_band.slice(1);
    const reasons = "<ul class='adj'>" +
      f.reasons.map(r => "<li>" + r + "</li>").join("") + "</ul>";
    return `<div class="big">${pct}% <small>delay probability (&gt;30 min)</small></div>
      <div class="bar"><i style="width:${pct}%"></i></div>
      <span class="risk">${band} risk.</span> <span class="note">${f.recommendation}</span>${reasons}`;
  });
}
</script>
</body></html>"""
