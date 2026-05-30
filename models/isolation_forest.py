"""
Model A — Isolation Forest for Real-Time Anomaly Detection
============================================================
- Trained on HEALTHY cycles only (unsupervised)
- Threshold tuned for 5% false positive rate on validation set
- Outputs: anomaly score + binary flag
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, Any, Optional
import json

SAVE_DIR = Path(__file__).parent / "saved"
MODEL_PATH    = SAVE_DIR / "isolation_forest.joblib"
SCALER_PATH   = SAVE_DIR / "iso_scaler.joblib"
THRESHOLD_PATH = SAVE_DIR / "iso_threshold.json"


class AnomalyDetector:
    """Wrapper around Isolation Forest with threshold calibration."""

    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 200,
        random_state: int = 42,
    ):
        self.contamination  = contamination
        self.n_estimators   = n_estimators
        self.random_state   = random_state
        self.model: Optional[IsolationForest] = None
        self.scaler: Optional[StandardScaler] = None
        self.threshold: float = 0.0        # neg-score threshold for anomaly
        self.feature_cols: list = []

    # ── training ──────────────────────────────────────────────────────────────

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list,
        fpr_target: float = 0.05,
        val_df: Optional[pd.DataFrame] = None,
    ) -> "AnomalyDetector":
        """
        Train on healthy (is_degraded == 0) samples only.
        Tune threshold on val_df (or training healthy subset) for fpr_target.
        """
        self.feature_cols = feature_cols

        healthy = train_df[train_df["is_degraded"] == 0]
        X_train = healthy[feature_cols].values.astype(np.float32)

        print(f"  🌲 Training Isolation Forest on {len(X_train):,} healthy samples …")

        # scale
        self.scaler = StandardScaler()
        X_train_sc  = self.scaler.fit_transform(X_train)

        # fit model (contamination is used internally for decision thresholding)
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=1,
        )
        self.model.fit(X_train_sc)

        # ── calibrate threshold ───────────────────────────────────────────────
        cal_df = val_df if val_df is not None else train_df
        self._calibrate_threshold(cal_df, fpr_target)

        return self

    def _calibrate_threshold(self, df: pd.DataFrame, fpr_target: float) -> None:
        """Set threshold so that FPR on healthy samples ≈ fpr_target."""
        scores  = self.score(df)
        neg_sc  = -scores          # high → anomalous
        y_true  = df["is_degraded"].values

        # find the FPR-based threshold on normal samples
        normal_neg_sc = neg_sc[y_true == 0]
        self.threshold = float(np.percentile(normal_neg_sc, 100 * (1 - fpr_target)))
        print(f"  📐 Threshold calibrated at {self.threshold:.4f}  (FPR target = {fpr_target})")

    # ── inference ─────────────────────────────────────────────────────────────

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Raw decision function scores (negative = more anomalous)."""
        X = df[self.feature_cols].values.astype(np.float32)
        X_sc = self.scaler.transform(X)
        return self.model.decision_function(X_sc)

    def score_array(self, X: np.ndarray) -> np.ndarray:
        """Score a raw feature array (already-ordered columns)."""
        X_sc = self.scaler.transform(X.astype(np.float32))
        return self.model.decision_function(X_sc)

    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (scores, flags).
        flags: 1 = anomaly, 0 = normal.
        """
        scores = self.score(df)
        flags  = ((-scores) >= self.threshold).astype(int)
        return scores, flags

    def predict_single(self, x: np.ndarray) -> Dict[str, Any]:
        """
        Score a single sample (shape: [n_features,]).
        Returns dict with anomaly_score and is_anomaly.
        """
        scores = self.score_array(x.reshape(1, -1))
        s = float(scores[0])
        return {
            "anomaly_score": round(s, 6),
            "is_anomaly":    bool((-s) >= self.threshold),
            "neg_score":     round(-s, 6),
        }

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self) -> None:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model,  MODEL_PATH)
        joblib.dump(self.scaler, SCALER_PATH)
        meta = {
            "threshold":     self.threshold,
            "feature_cols":  self.feature_cols,
            "contamination": self.contamination,
        }
        with open(THRESHOLD_PATH, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  💾 Isolation Forest saved → {SAVE_DIR}")

    @classmethod
    def load(cls) -> "AnomalyDetector":
        det = cls()
        det.model  = joblib.load(MODEL_PATH)
        det.scaler = joblib.load(SCALER_PATH)
        with open(THRESHOLD_PATH) as f:
            meta = json.load(f)
        det.threshold     = meta["threshold"]
        det.feature_cols  = meta["feature_cols"]
        det.contamination = meta.get("contamination", 0.05)
        return det
