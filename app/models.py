"""Model artifact loading (trains on first use if artifacts are missing)."""
from __future__ import annotations

import joblib

from app.config import MODELS_DIR as MODELS
_FILES = {"demand": "demand_model.joblib", "price": "price_model.joblib",
          "noshow": "noshow_model.joblib", "delay": "delay_model.joblib"}
_cache: dict = {}


def load_models() -> dict:
    """Load (and cache) the four model pipelines."""
    if not _cache:
        if not all((MODELS / f).exists() for f in _FILES.values()):
            from train import train_all
            train_all(MODELS)
        for key, fname in _FILES.items():
            _cache[key] = joblib.load(MODELS / fname)
    return _cache
