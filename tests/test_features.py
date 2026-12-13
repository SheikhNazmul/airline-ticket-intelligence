from datetime import date

from src.features import date_features


def test_weekend_and_holiday_flags():
    friday = date_features(date(2026, 12, 25))  # Christmas window
    assert friday["is_weekend"] == 1
    assert friday["is_holiday"] == 1 and friday["holiday_mult"] > 1
    tuesday = date_features(date(2026, 11, 10))
    assert tuesday["is_weekend"] == 0 and tuesday["is_holiday"] == 0
