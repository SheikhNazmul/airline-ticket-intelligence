"""Runtime settings from environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
METRICS_PATH = Path(os.environ.get("METRICS_PATH", ROOT / "metrics.json"))
