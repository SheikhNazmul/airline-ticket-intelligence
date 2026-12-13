"""Date feature engineering shared by training-time logic and the API."""
from __future__ import annotations

from datetime import date

import pandas as pd

from src.data_gen import _holiday_multiplier


def date_features(d: date) -> dict:
    """Calendar features for a departure date (weekend = Fri/Sat in BD)."""
    mult = float(_holiday_multiplier(pd.DatetimeIndex([pd.Timestamp(d)]))[0])
    return {"day_of_week": d.weekday(), "month": d.month,
            "is_weekend": int(d.weekday() >= 4),
            "is_holiday": int(mult > 1.0), "holiday_mult": mult}
