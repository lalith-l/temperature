"""
Feature Engineering Pipeline
=============================
Transforms raw sensor readings into a rich feature set for ML models.

Features:
  - Raw sensor values
  - Rolling mean (windows 5, 10, 20)
  - Rolling std  (windows 5, 10, 20)
  - Lag features (t-1, t-2, t-3)
  - Rate-of-change over 5 cycles
  - Cross-sensor ratios (physics-motivated)
  - Cycle position (normalized 0–1 per engine)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional
import warnings
warnings.filterwarnings("ignore")

SENSOR_COLS = ["vibration", "temperature", "rpm", "oil_pressure"]
ROLL_WINDOWS = [5, 10, 20]
LAG_STEPS    = [1, 2, 3]
ROC_STEP     = 5          # rate-of-change window
RUL_CAP      = 125        # clip RUL at this value


# ── per-engine feature builder ────────────────────────────────────────────────

def build_features_per_engine(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build features for a single engine's time-series.
    df must be sorted by cycle ascending.
    """
    df = df.sort_values("cycle").copy()
    
    for col in SENSOR_COLS:
        # ── rolling statistics ────────────────────────────────────────────────
        for w in ROLL_WINDOWS:
            df[f"{col}_roll_mean_{w}"] = (
                df[col].rolling(w, min_periods=1).mean()
            )
            df[f"{col}_roll_std_{w}"] = (
                df[col].rolling(w, min_periods=1).std().fillna(0)
            )
        
        # ── lag features ──────────────────────────────────────────────────────
        for lag in LAG_STEPS:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)
        
        # ── rate of change ────────────────────────────────────────────────────
        df[f"{col}_roc_{ROC_STEP}"] = (
            df[col] - df[col].shift(ROC_STEP)
        ) / ROC_STEP
    
    # ── cross-sensor ratios (physics-motivated) ───────────────────────────────
    df["temp_over_pressure"]   = df["temperature"] / (df["oil_pressure"] + 1e-6)
    df["vib_over_rpm"]         = df["vibration"]   / (df["rpm"] + 1e-6)
    df["temp_times_vib"]       = df["temperature"] * df["vibration"]
    df["pressure_over_rpm"]    = df["oil_pressure"] / (df["rpm"] + 1e-6)
    
    # ── cycle position (normalized per engine) ────────────────────────────────
    max_cycle = df["cycle"].max()
    df["cycle_norm"] = df["cycle"] / max_cycle
    
    # ── capped RUL ────────────────────────────────────────────────────────────
    if "rul" in df.columns:
        df["rul_capped"] = np.clip(df["rul"], 0, RUL_CAP)
    
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering to entire dataset (all engines)."""
    frames = []
    for eid, grp in df.groupby("engine_id"):
        frames.append(build_features_per_engine(grp))
    result = pd.concat(frames, ignore_index=True)
    
    # fill NaN from lags/rolling (beginning of each engine sequence)
    lag_cols = [c for c in result.columns if "_lag_" in c or "_roc_" in c]
    result[lag_cols] = result[lag_cols].fillna(0)
    
    return result


def get_feature_cols(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
    """Return feature column names (excluding metadata + targets)."""
    non_feature = {"engine_id", "cycle", "rul", "rul_capped",
                   "failure_mode", "is_degraded"}
    if exclude:
        non_feature.update(exclude)
    return [c for c in df.columns if c not in non_feature]


def build_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    seq_len: int = 30,
    target_col: str = "rul_capped",
) -> tuple:
    """
    Build (X, y) for LSTM training.
    X shape: (N, seq_len, n_features)
    y shape: (N,)
    """
    X_list, y_list = [], []
    
    for eid, grp in df.groupby("engine_id"):
        grp = grp.sort_values("cycle")
        feats = grp[feature_cols].values
        labels = grp[target_col].values
        
        n = len(grp)
        for i in range(seq_len, n + 1):
            X_list.append(feats[i - seq_len : i])
            y_list.append(labels[i - 1])
    
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


def normalize_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> tuple:
    """
    Z-score normalize features using train statistics.
    Returns (normalized_train, normalized_test, mean_series, std_series).
    """
    mean = train_df[feature_cols].mean()
    std  = train_df[feature_cols].std().replace(0, 1)
    
    train_norm = train_df.copy()
    test_norm  = test_df.copy()
    
    train_norm[feature_cols] = (train_df[feature_cols] - mean) / std
    test_norm[feature_cols]  = (test_df[feature_cols]  - mean) / std
    
    return train_norm, test_norm, mean, std


# ── CLI entry point ────────────────────────────────────────────────────────────

def main():
    data_dir = Path(__file__).parent.parent / "data" / "processed"
    out_dir  = Path(__file__).parent.parent / "data" / "processed"
    
    print("📐 Building features …")
    
    train_raw = pd.read_csv(data_dir / "train.csv")
    test_raw  = pd.read_csv(data_dir / "test.csv")
    
    train_fe = build_features(train_raw)
    test_fe  = build_features(test_raw)
    
    feature_cols = get_feature_cols(train_fe)
    
    train_fe.to_csv(out_dir / "train_fe.csv", index=False)
    test_fe.to_csv(out_dir  / "test_fe.csv",  index=False)
    
    print(f"✅ Features built:")
    print(f"   Train : {train_fe.shape}  → {out_dir / 'train_fe.csv'}")
    print(f"   Test  : {test_fe.shape}   → {out_dir / 'test_fe.csv'}")
    print(f"   n_features: {len(feature_cols)}")
    print(f"   Feature list (first 10): {feature_cols[:10]}")


if __name__ == "__main__":
    main()
