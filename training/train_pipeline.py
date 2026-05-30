"""
End-to-End Training Pipeline
==============================
Steps:
  1. Generate synthetic data (if not present)
  2. Feature engineering
  3. Normalize features
  4. Train Isolation Forest (Model A)
  5. Train LSTM (Model B)
  6. Evaluate both models with domain metrics
  7. Save everything to models/saved/
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── add project root to path ──────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.generate_synthetic_data import main as generate_data
from features.feature_engineering import (
    build_features, get_feature_cols, normalize_features, build_sequences
)
from models.isolation_forest import AnomalyDetector
from models.lstm_model import RULPredictor, SEQ_LEN, RUL_CAP
from utils.metrics import anomaly_metrics, rul_regression_metrics, early_warning_rate

DATA_DIR  = ROOT / "data" / "processed"
SAVE_DIR  = ROOT / "models" / "saved"


# ── helpers ───────────────────────────────────────────────────────────────────

def section(title: str) -> None:
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")


def save_normalization_params(mean: pd.Series, std: pd.Series, feature_cols: list) -> None:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    params = {
        "feature_cols": feature_cols,
        "mean": mean.to_dict(),
        "std":  std.to_dict(),
    }
    with open(SAVE_DIR / "norm_params.json", "w") as f:
        json.dump(params, f, indent=2)


# ── main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(
    epochs: int = 80,
    batch_size: int = 64,
    fpr_target: float = 0.05,
    seq_len: int = SEQ_LEN,
) -> dict:

    # ── Step 1: Data ──────────────────────────────────────────────────────────
    section("Step 1 — Synthetic Data")
    if not (DATA_DIR / "train.csv").exists():
        print("  Generating data …")
        generate_data()
    else:
        print("  Data already exists. Loading …")

    train_raw = pd.read_csv(DATA_DIR / "train.csv")
    test_raw  = pd.read_csv(DATA_DIR / "test.csv")
    print(f"  Train: {len(train_raw):,} rows | Test: {len(test_raw):,} rows")

    # ── Step 2: Feature Engineering ───────────────────────────────────────────
    section("Step 2 — Feature Engineering")
    train_fe = build_features(train_raw)
    test_fe  = build_features(test_raw)
    feature_cols = get_feature_cols(train_fe)
    print(f"  Feature count: {len(feature_cols)}")

    # ── Step 3: Normalization ─────────────────────────────────────────────────
    section("Step 3 — Normalization")
    train_norm, test_norm, feat_mean, feat_std = normalize_features(
        train_fe, test_fe, feature_cols
    )
    save_normalization_params(feat_mean, feat_std, feature_cols)
    print("  Z-score normalization applied and params saved.")

    # ── Step 4: Isolation Forest ──────────────────────────────────────────────
    section("Step 4 — Isolation Forest Training")
    detector = AnomalyDetector(contamination=fpr_target)
    detector.fit(
        train_df=train_norm,
        feature_cols=feature_cols,
        fpr_target=fpr_target,
        val_df=train_norm,   # calibrate on training healthy set
    )

    # evaluate
    iso_scores, iso_flags = detector.predict(test_norm)
    iso_m = anomaly_metrics(
        y_true=test_norm["is_degraded"].values,
        scores=iso_scores,
        fpr_target=fpr_target,
    )
    print(f"\n  📊 Isolation Forest — Test Metrics:")
    for k, v in iso_m.items():
        print(f"    {k:25s}: {v}")

    # add scores back for early-warning computation
    test_norm_with_scores = test_norm.copy()
    test_norm_with_scores["iso_neg_score"] = -iso_scores   # high = anomalous
    ewr = early_warning_rate(
        df=test_norm_with_scores,
        score_col="iso_neg_score",
        threshold=detector.threshold,
        rul_col="rul",
    )
    print(f"\n  🔔 Early Warning Rate:")
    for k, v in ewr.items():
        print(f"    {k:25s}: {v}")

    detector.save()

    # ── Step 5: LSTM Training ─────────────────────────────────────────────────
    section("Step 5 — LSTM Training")

    print("  Building sequence datasets …")
    X_train, y_train = build_sequences(train_norm, feature_cols, seq_len=seq_len)
    X_test,  y_test  = build_sequences(test_norm,  feature_cols, seq_len=seq_len)

    # 10% of training for validation
    val_split  = int(len(X_train) * 0.9)
    X_val,  y_val   = X_train[val_split:], y_train[val_split:]
    X_train, y_train = X_train[:val_split], y_train[:val_split]

    print(f"  X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")

    predictor = RULPredictor(seq_len=seq_len)
    predictor.feature_cols = feature_cols
    predictor.fit(
        X_train, y_train, X_val, y_val,
        epochs=epochs, batch_size=batch_size,
    )

    # evaluate
    y_pred = predictor.predict(X_test)
    rul_m  = rul_regression_metrics(y_test, y_pred)
    print(f"\n  📊 LSTM RUL — Test Metrics:")
    for k, v in rul_m.items():
        print(f"    {k:25s}: {v:.4f}")

    predictor.save()

    # ── Step 6: Save combined summary ─────────────────────────────────────────
    section("Step 6 — Saving Results")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "isolation_forest": iso_m,
        "early_warning":    ewr,
        "lstm_rul":         rul_m,
        "feature_cols":     feature_cols,
        "n_features":       len(feature_cols),
        "seq_len":          seq_len,
        "rul_cap":          RUL_CAP,
    }
    with open(SAVE_DIR / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"  ✅ Training summary saved → {SAVE_DIR / 'training_summary.json'}")
    section("🎉 Pipeline Complete!")
    print(f"  Isolation Forest Precision : {iso_m['precision']:.3f}")
    print(f"  Isolation Forest Recall    : {iso_m['recall']:.3f}")
    print(f"  LSTM RMSE                  : {rul_m['rmse']:.3f}")
    print(f"  LSTM NASA Score            : {rul_m['nasa_score']:.3f}")
    print(f"  Mean RUL at first alert    : {ewr.get('mean_rul_at_alert', 'N/A')}")

    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train predictive maintenance models")
    parser.add_argument("--epochs",     type=int,   default=80)
    parser.add_argument("--batch-size", type=int,   default=64)
    parser.add_argument("--fpr",        type=float, default=0.05)
    parser.add_argument("--seq-len",    type=int,   default=SEQ_LEN)
    args = parser.parse_args()

    run_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        fpr_target=args.fpr,
        seq_len=args.seq_len,
    )
