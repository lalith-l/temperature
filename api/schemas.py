"""
Pydantic schemas for FastAPI request/response validation.
"""

from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
from enum import Enum


class AlertLevel(str, Enum):
    NORMAL  = "NORMAL"
    WATCH   = "WATCH"
    WARNING = "WARNING"
    HIGH    = "HIGH"
    CRITICAL = "CRITICAL"


def get_alert_level(rul: float, is_anomaly: bool) -> AlertLevel:
    """Map RUL + anomaly flag → alert level."""
    if rul <= 5 or (is_anomaly and rul <= 10):
        return AlertLevel.CRITICAL
    elif rul <= 15 or (is_anomaly and rul <= 25):
        return AlertLevel.HIGH
    elif rul <= 30 or is_anomaly:
        return AlertLevel.WARNING
    elif rul <= 50:
        return AlertLevel.WATCH
    else:
        return AlertLevel.NORMAL


# ── Request ───────────────────────────────────────────────────────────────────

class SensorReading(BaseModel):
    """A single cycle of sensor readings (4 raw sensors)."""
    vibration:    float = Field(..., ge=0.0, le=50.0,   description="Vibration RMS (mm/s)")
    temperature:  float = Field(..., ge=0.0, le=300.0,  description="Temperature (°C)")
    rpm:          float = Field(..., ge=0.0, le=5000.0, description="Rotational speed (RPM)")
    oil_pressure: float = Field(..., ge=0.0, le=20.0,   description="Oil pressure (bar)")

    def to_list(self) -> list:
        return [self.vibration, self.temperature, self.rpm, self.oil_pressure]


class PredictRequest(BaseModel):
    """Predict request: engine ID + last 30 cycles of sensor readings."""
    engine_id: str = Field(..., description="Unique engine identifier, e.g. 'E01'")

    # Either pre-computed feature matrix OR raw readings (the API handles FE)
    sensor_readings: List[SensorReading] = Field(
        ...,
        min_length=1,
        description="Ordered sensor readings, oldest first (up to last 30 cycles used)",
    )

    @field_validator("sensor_readings")
    @classmethod
    def validate_length(cls, v):
        if len(v) < 5:
            raise ValueError("Need at least 5 cycles of sensor readings.")
        return v


class BatchPredictRequest(BaseModel):
    """Batch predict: list of engines."""
    engines: List[PredictRequest]


# ── Response ──────────────────────────────────────────────────────────────────

class PredictResponse(BaseModel):
    engine_id:       str
    anomaly_score:   float     = Field(..., description="Raw anomaly score (neg = more anomalous)")
    is_anomaly:      bool      = Field(..., description="True if anomaly threshold exceeded")
    rul_prediction:  float     = Field(..., description="Predicted remaining useful life (cycles)")
    rul_lower_95:    Optional[float] = Field(None, description="Lower 95% confidence bound")
    rul_upper_95:    Optional[float] = Field(None, description="Upper 95% confidence bound")
    alert_level:     AlertLevel = Field(..., description="Operational alert level")
    cycles_analyzed: int        = Field(..., description="Number of cycles used for prediction")
    message:         str        = Field("", description="Human-readable status message")


class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]


class HealthResponse(BaseModel):
    status:  str
    models:  dict
    version: str = "1.0.0"
