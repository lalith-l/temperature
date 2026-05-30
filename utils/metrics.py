"""
Domain-specific evaluation metrics for predictive maintenance.

NASA Scoring Function
─────────────────────
Penalizes LATE predictions more than early ones — matches the asymmetric
cost of missing a real failure in industrial settings.

  s = exp(-d/13) - 1    if d < 0   (early prediction)
  s = exp( d/10) - 1    if d ≥ 0   (late prediction)

where d = RUL_pred - RUL_true  (positive → overestimate → too late to act)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score,
)
from typing import Dict, Any, Optional


# ── NASA Score ────────────────────────────────────────────────────────────────

def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute NASA asymmetric scoring function for RUL regression.
    Lower is better (0 is perfect; large positive = dangerous late prediction).
    """
    d = y_pred - y_true
    scores = np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)
    return float(np.sum(scores))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


# ── Anomaly Detection Metrics ─────────────────────────────────────────────────

def anomaly_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    fpr_target: float = 0.05,
) -> Dict[str, Any]:
    """
    Compute anomaly detection metrics at a threshold tuned for target FPR.

    Parameters
    ----------
    y_true   : ground-truth binary labels (1 = anomaly/degraded)
    scores   : continuous anomaly scores (lower = more anomalous for IsoForest)
    fpr_target : desired false positive rate

    Returns dict with threshold, precision, recall, f1, AUC-ROC, AUC-PR.
    """
    # Isolation Forest returns negative scores for anomalies.
    # Negate so that high score = anomaly.
    neg_scores = -scores

    # threshold at fpr_target
    n_normal   = int((y_true == 0).sum())
    threshold  = np.percentile(neg_scores[y_true == 0], 100 * (1 - fpr_target))
    y_pred_bin = (neg_scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_bin, labels=[0, 1]).ravel()
    actual_fpr = fp / (fp + tn + 1e-8)

    try:
        auc_roc = roc_auc_score(y_true, neg_scores)
    except Exception:
        auc_roc = float("nan")

    try:
        auc_pr = average_precision_score(y_true, neg_scores)
    except Exception:
        auc_pr = float("nan")

    return {
        "threshold":       float(threshold),
        "precision":       float(precision_score(y_true, y_pred_bin, zero_division=0)),
        "recall":          float(recall_score(y_true, y_pred_bin, zero_division=0)),
        "f1":              float(f1_score(y_true, y_pred_bin, zero_division=0)),
        "fpr_actual":      float(actual_fpr),
        "auc_roc":         float(auc_roc),
        "auc_pr":          float(auc_pr),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


# ── Early Warning Rate ────────────────────────────────────────────────────────

def early_warning_rate(
    df: pd.DataFrame,
    score_col: str,
    threshold: float,
    rul_col: str = "rul",
    cycle_duration_sec: float = 1.0,
) -> Dict[str, float]:
    """
    For each engine: compute how many cycles BEFORE failure the first alert fires.
    Returns mean / median / min early-warning cycles.

    threshold : anomaly score threshold (neg-score; > threshold = anomaly)
    """
    warnings_before_failure = []

    for eid, grp in df.groupby("engine_id"):
        grp = grp.sort_values("cycle")
        # flag where anomaly score exceeds threshold
        flagged = grp[score_col] >= threshold
        first_flag_idx = flagged.idxmax() if flagged.any() else None

        if first_flag_idx is not None and flagged[first_flag_idx]:
            rul_at_flag = grp.loc[first_flag_idx, rul_col]
            warnings_before_failure.append(rul_at_flag)

    if not warnings_before_failure:
        return {"mean_rul_at_alert": 0, "median_rul_at_alert": 0, "min_rul_at_alert": 0}

    arr = np.array(warnings_before_failure)
    return {
        "mean_rul_at_alert":   float(np.mean(arr)),
        "median_rul_at_alert": float(np.median(arr)),
        "min_rul_at_alert":    float(np.min(arr)),
        "engines_alerted":     len(arr),
        "engines_total":       df["engine_id"].nunique(),
    }


# ── RUL Regression Summary ────────────────────────────────────────────────────

def rul_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    return {
        "rmse":       rmse(y_true, y_pred),
        "mae":        mae(y_true, y_pred),
        "nasa_score": nasa_score(y_true, y_pred),
        "r2":         float(1 - np.sum((y_true - y_pred)**2) / (np.sum((y_true - np.mean(y_true))**2) + 1e-8)),
    }
