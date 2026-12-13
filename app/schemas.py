from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

"""Request/response schemas for the prediction endpoints."""

Route = Literal["DAC-CGP", "DAC-CXB", "DAC-ZYL", "DAC-JSR", "DAC-BZL",
                "DAC-RJH", "DAC-CCU", "DAC-KTM", "DAC-BKK", "DAC-KUL"]


class DemandRequest(BaseModel):
    """Inputs for demand forecasting."""
    route: Route
    departure_date: date
    avg_lead_days: float = Field(21, ge=0, le=120)
    price_ratio: float = Field(1.0, ge=0.5, le=2.0,
                               description="Planned fare vs route base fare")
    promo_flag: int = Field(0, ge=0, le=1)


class DemandResponse(BaseModel):
    """Predicted passengers and load factor."""
    route: str
    departure_date: date
    predicted_passengers: float
    seats: int
    predicted_load_factor: float


class PriceRequest(BaseModel):
    """Inputs for dynamic pricing."""
    route: Route
    departure_date: date
    seats_sold: int = Field(..., ge=0, le=400, description="Seats already sold")
    avg_lead_days: float = Field(21, ge=0, le=120)
    promo_flag: int = Field(0, ge=0, le=1)


class PriceResponse(BaseModel):
    """Suggested fare with transparent adjustments."""
    route: str
    departure_date: date
    suggested_price_bdt: float
    base_fare_bdt: int
    load_factor: float
    model_price_bdt: float
    adjustments: list[str]


class NoShowRequest(BaseModel):
    """Inputs for no-show prediction."""
    route: Route
    fare_class: Literal["economy_saver", "economy_flex", "business"]
    channel: Literal["website", "app", "agent", "ota"]
    lead_days: float = Field(..., ge=0, le=365)
    group_size: int = Field(1, ge=1, le=20)
    price_ratio: float = Field(1.0, ge=0.3, le=3.0)
    day_of_week: int = Field(..., ge=0, le=6, description="0=Mon ... 6=Sun")


class NoShowResponse(BaseModel):
    """No-show probability, risk band and recommendation."""
    no_show_probability: float
    risk_band: Literal["low", "medium", "high"]
    recommendation: str

class RouteInfo(BaseModel):
    """Static route metadata served by GET /routes."""
    route: str
    base_fare_bdt: int
    seats: int
    flights_per_day: int
    international: bool
