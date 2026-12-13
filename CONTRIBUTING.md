# Contributing

```bash
pip install -r requirements-dev.txt
pytest -q
```

- Keep the data honesty note: training data is synthetic/model data.
- New endpoints need a schema in `app/schemas.py` and a test.
- Pricing/risk logic stays in pure functions (`app/pricing.py`,
  `app/risk.py`) so it can be unit-tested without the models.
- Quote only metrics written by `train.py` into `metrics.json`.
