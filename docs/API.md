# API reference

Base URL (live): https://airline-ticket-intelligence.onrender.com

## GET /health
`{"status":"ok","version":"1.2.0","models_loaded":["delay","demand","noshow","price"]}`

## GET /routes
Route catalogue: base fare (BDT), seats, flights/day, international flag.

## GET /metrics
Held-out metrics exactly as written by `train.py`.

## POST /predict/demand
Body: `route`, `departure_date`, optional `avg_lead_days`,
`price_ratio`, `promo_flag`. Returns predicted passengers and load factor.

## POST /predict/price
Body: `route`, `departure_date`, `seats_sold`, optional
`avg_lead_days`, `promo_flag`. Returns suggested fare in BDT plus the
transparent business-rule adjustments applied.

## POST /predict/no-show
Body: `route`, `fare_class`, `channel`, `lead_days`, `day_of_week`
(0=Mon), optional `group_size`, `price_ratio`. Returns probability,
risk band and an operational recommendation.

## POST /predict/delay
Body: `route`, `departure_date`, optional `departure_hour` (0-23),
`weather` (`clear`/`rain`/`fog`/`storm`), `turnaround_minutes`.
Returns probability of departing >30 minutes late, risk band,
recommendation and plain-English reasons.
