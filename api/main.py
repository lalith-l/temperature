"""
FastAPI Predictive Maintenance Service
=======================================
Endpoints:
  GET  /health           → model status
  POST /predict          → single engine prediction
  POST /predict/batch    → batch predictions
  GET  /engines/{id}/history → historical predictions
  GET  /docs             → Swagger UI
"""

import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict, List, Optional
from collections import defaultdict, deque
import warnings
warnings.filterwarnings("ignore")

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import (
    PredictRequest, PredictResponse,
    BatchPredictRequest, BatchPredictResponse,
    HealthResponse, AlertLevel, get_alert_level,
)

# ── model imports ─────────────────────────────────────────────────────────────
from models.isolation_forest import AnomalyDetector
from models.lstm_model import RULPredictor, SEQ_LEN, RUL_CAP
from features.feature_engineering import (
    build_features_per_engine, get_feature_cols, SENSOR_COLS
)

SAVE_DIR = ROOT / "models" / "saved"

# ── global model store ────────────────────────────────────────────────────────
models: Dict[str, object] = {}
norm_params: Dict         = {}
prediction_history        = defaultdict(lambda: deque(maxlen=500))


# ── lifecycle ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, release on shutdown."""
    print("🚀 Loading models …")
    try:
        models["detector"]  = AnomalyDetector.load()
        models["predictor"] = RULPredictor.load()
        print("✅ Models loaded successfully")
    except Exception as e:
        print(f"⚠️  Models not found or failed to load: {e}")
        print("   Run training/train_pipeline.py first")

    try:
        with open(SAVE_DIR / "norm_params.json") as f:
            norm_params.update(json.load(f))
        print("✅ Normalization params loaded")
    except FileNotFoundError:
        print("⚠️  Normalization params not found")

    yield
    print("🛑 Shutting down …")


# ── app ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="🏭 Predictive Maintenance Engine",
    description="""
Real-time anomaly detection and Remaining Useful Life prediction
for industrial machinery using Isolation Forest + LSTM.

## Workflow
1. POST sensor readings to `/predict`
2. Receive anomaly score, RUL prediction, and alert level
3. Integrate into your SCADA / maintenance dashboard
    """,
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── helpers ───────────────────────────────────────────────────────────────────

def normalize_df(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Apply Z-score normalization using stored params."""
    if not norm_params:
        return df   # no normalization available — pass through
    mean = pd.Series(norm_params["mean"])
    std  = pd.Series(norm_params["std"]).replace(0, 1)
    df_n = df.copy()
    cols_to_norm = [c for c in feature_cols if c in mean.index]
    df_n[cols_to_norm] = (df[cols_to_norm] - mean[cols_to_norm]) / std[cols_to_norm]
    return df_n


def readings_to_df(engine_id: str, readings: list) -> pd.DataFrame:
    """Convert list of SensorReading → DataFrame with engine_id + cycle columns."""
    rows = []
    for i, r in enumerate(readings):
        rows.append({
            "engine_id":   engine_id,
            "cycle":       i + 1,
            "vibration":   r.vibration,
            "temperature": r.temperature,
            "rpm":         r.rpm,
            "oil_pressure": r.oil_pressure,
            "is_degraded": 0,    # unknown at inference time
            "rul":         0,    # unknown at inference time
        })
    return pd.DataFrame(rows)


def run_inference(engine_id: str, readings: list) -> PredictResponse:
    """Core inference logic used by both single and batch endpoints."""
    detector:  AnomalyDetector = models.get("detector")
    predictor: RULPredictor    = models.get("predictor")

    if detector is None or predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded. Run training/train_pipeline.py first.",
        )

    # ── Build features ────────────────────────────────────────────────────────
    raw_df  = readings_to_df(engine_id, readings)
    feat_df = build_features_per_engine(raw_df)

    feature_cols = norm_params.get("feature_cols") or detector.feature_cols
    feature_cols = [c for c in feature_cols if c in feat_df.columns]

    if not feature_cols:
        raise HTTPException(status_code=500, detail="Feature columns mismatch.")

    norm_df = normalize_df(feat_df, feature_cols)

    # ── Isolation Forest ──────────────────────────────────────────────────────
    # Use the last row (most recent cycle) for point anomaly score
    last_row = norm_df[feature_cols].iloc[[-1]]
    iso_score = detector.score_array(last_row.values)[0]
    is_anomaly = bool((-iso_score) >= detector.threshold)

    # ── LSTM sequence ─────────────────────────────────────────────────────────
    seq_len = predictor.seq_len
    feats   = norm_df[feature_cols].values.astype(np.float32)

    if len(feats) < seq_len:
        # pad with first row if sequence is shorter than required
        pad = np.repeat(feats[[0]], seq_len - len(feats), axis=0)
        feats = np.vstack([pad, feats])

    sequence = feats[-seq_len:]     # (seq_len, n_features)
    rul_result = predictor.predict_single(sequence, uncertainty=True)
    rul   = rul_result["rul_prediction"]
    lower = rul_result.get("rul_lower_95")
    upper = rul_result.get("rul_upper_95")

    # ── Alert level ───────────────────────────────────────────────────────────
    alert = get_alert_level(rul, is_anomaly)

    msg_map = {
        AlertLevel.NORMAL:   "✅ Normal operation",
        AlertLevel.WATCH:    "👁️  Monitor closely — early wear indicators",
        AlertLevel.WARNING:  "⚠️  Degradation detected — schedule maintenance",
        AlertLevel.HIGH:     "🔴 High risk — maintenance required soon",
        AlertLevel.CRITICAL: "🚨 Critical — stop for immediate inspection",
    }

    resp = PredictResponse(
        engine_id       = engine_id,
        anomaly_score   = round(float(iso_score), 6),
        is_anomaly      = is_anomaly,
        rul_prediction  = round(float(rul), 2),
        rul_lower_95    = round(float(lower), 2) if lower is not None else None,
        rul_upper_95    = round(float(upper), 2) if upper is not None else None,
        alert_level     = alert,
        cycles_analyzed = len(readings),
        message         = msg_map[alert],
    )

    # store history
    prediction_history[engine_id].append({
        "timestamp":     time.time(),
        "cycle":         len(readings),
        "anomaly_score": resp.anomaly_score,
        "is_anomaly":    resp.is_anomaly,
        "rul":           resp.rul_prediction,
        "alert_level":   resp.alert_level,
    })

    return resp


# ── routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Check API health and model status."""
    return HealthResponse(
        status="ok",
        models={
            "isolation_forest": "loaded" if models.get("detector")  else "not loaded",
            "lstm":             "loaded" if models.get("predictor") else "not loaded",
        },
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Prediction"],
    summary="Predict anomaly score + RUL for a single engine",
)
async def predict(request: PredictRequest):
    """
    Submit sensor readings for an engine and receive:
    - **anomaly_score**: Raw Isolation Forest score (lower = more anomalous)
    - **is_anomaly**: True if anomaly threshold exceeded
    - **rul_prediction**: Predicted remaining useful life (cycles)
    - **rul_lower_95 / rul_upper_95**: 90% confidence interval
    - **alert_level**: NORMAL | WATCH | WARNING | HIGH | CRITICAL
    """
    return run_inference(request.engine_id, request.sensor_readings)


@app.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
    tags=["Prediction"],
    summary="Batch predict for multiple engines",
)
async def predict_batch(request: BatchPredictRequest):
    """Submit predictions for multiple engines in one call."""
    results = []
    for eng in request.engines:
        try:
            results.append(run_inference(eng.engine_id, eng.sensor_readings))
        except HTTPException as e:
            raise e
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    return BatchPredictResponse(results=results)


@app.get(
    "/engines/{engine_id}/history",
    tags=["History"],
    summary="Get prediction history for an engine",
)
async def engine_history(engine_id: str, limit: int = 100):
    """Return the last N predictions for a given engine."""
    hist = list(prediction_history.get(engine_id, []))
    return {"engine_id": engine_id, "history": hist[-limit:]}


@app.get("/engines", tags=["History"])
async def list_engines():
    """List all engine IDs that have prediction history."""
    return {"engines": list(prediction_history.keys())}


@app.get("/", include_in_schema=False)
async def root():
    return JSONResponse({
        "message": "🏭 Predictive Maintenance Engine API",
        "docs":    "/docs",
        "health":  "/health",
    })
