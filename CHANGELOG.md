# Changelog

## 1.2.0 — 2026-12-14
- Flight delay prediction as the fourth model: POST /predict/delay with
  probability, risk band, recommendation and plain-English reasons
  (monsoon rain, winter morning fog, evening congestion, turnaround)
- Flight Delay tab on the demo page; delay ROC-AUC in the metrics strip

## 1.1.0 — 2026-12-13
- GET /routes and GET /metrics endpoints
- Request logging, X-Request-ID, CORS
- Pricing rules, risk bands, features and model loading extracted
  into focused modules with unit tests
- CI workflow, Makefile, pyproject, Docker hardening

## 1.0.0 — 2026-12-13
- Demand forecasting, dynamic pricing and no-show prediction API
- Demo page, Docker image, held-out metrics in metrics.json
