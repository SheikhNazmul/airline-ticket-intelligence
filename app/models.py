"""Model artifact loading (trains on first use if artifacts are missing)."""
from __future__ import annotations

from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
_FILES = {"demand": "demand_model.joblib", "price": "price_model.joblib",
          "noshow": "noshow_model.joblib"}
_cache: dict = {}


def load_models() -> dict:
    """Load (and cache) the three model pipelines."""
    if not _cache:
        if not all((MODELS / f).exists() for f in _FILES.values()):
            from train import train_all
            train_all(MODELS)
        for key, fname in _FILES.items():
            _cache[key] = joblib.load(MODELS / fname)
    return _cache
