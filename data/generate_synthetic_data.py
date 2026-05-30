"""
Synthetic Industrial Sensor Data Generator
==========================================
Generates 4 sensor streams with injected failure patterns:
- Vibration (mm/s)
- Temperature (°C)
- RPM (rotations per minute)
- Oil Pressure (bar)

Simulates gradual degradation + noise + abrupt fault patterns.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json

# ── reproducibility ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ── config ───────────────────────────────────────────────────────────────────
N_ENGINES       = 50       # number of engine instances
MIN_CYCLES      = 80       # minimum life cycles per engine
MAX_CYCLES      = 200      # maximum life cycles per engine
DT              = 1.0      # seconds between readings (≈ 1 sample/s in simulation)
FAILURE_WINDOW  = 30       # last N cycles are "degraded" phase
NOISE_LEVEL     = 0.02     # base noise as fraction of signal amplitude

# ── failure modes ─────────────────────────────────────────────────────────────
FAILURE_MODES = {
    "bearing_wear":    {"vib": 2.5, "temp": 1.8, "rpm": 0.9,  "pres": 0.95},
    "thermal_runaway": {"vib": 1.2, "temp": 3.5, "rpm": 1.05, "pres": 0.85},
    "cavitation":      {"vib": 2.0, "temp": 1.3, "rpm": 0.85, "pres": 0.60},
    "oil_starvation":  {"vib": 1.8, "temp": 2.2, "rpm": 0.95, "pres": 0.40},
}

# ── normal operating ranges ───────────────────────────────────────────────────
NORMAL_RANGE = {
    "vibration":    (1.0,  4.0),    # mm/s RMS
    "temperature":  (60.0, 90.0),   # °C
    "rpm":          (1400, 1600),   # RPM
    "oil_pressure": (3.0,  6.0),    # bar
}

# ── helpers ───────────────────────────────────────────────────────────────────

def sigmoid_degradation(cycle: np.ndarray, total: int, steepness: float = 0.15) -> np.ndarray:
    """Smooth sigmoid ramp from 0→1 peaking near end of life."""
    midpoint = total * 0.70          # degradation starts at 70% of life
    return 1.0 / (1.0 + np.exp(-steepness * (cycle - midpoint)))


def add_noise(signal: np.ndarray, level: float = NOISE_LEVEL) -> np.ndarray:
    amp = signal.max() - signal.min() + 1e-8
    return signal + np.random.normal(0, amp * level, size=signal.shape)


def inject_spikes(signal: np.ndarray, n_spikes: int = 3, amplitude: float = 2.0) -> np.ndarray:
    """Random spike events (transient faults)."""
    result = signal.copy()
    idxs = np.random.choice(len(signal), n_spikes, replace=False)
    spike_h = amplitude * (signal.max() - signal.min() + 1e-8)
    result[idxs] += spike_h * np.random.choice([-1, 1], n_spikes)
    return result


def generate_engine(engine_id: int) -> pd.DataFrame:
    total_cycles = np.random.randint(MIN_CYCLES, MAX_CYCLES + 1)
    cycles       = np.arange(1, total_cycles + 1)
    rul          = total_cycles - cycles         # remaining useful life
    
    # pick a random failure mode
    mode_name, mode_mult = list(FAILURE_MODES.items())[engine_id % len(FAILURE_MODES)]
    
    # degradation factor: 0 (healthy) → 1 (failure)
    deg = sigmoid_degradation(cycles, total_cycles)
    
    # ── vibration ─────────────────────────────────────────────────────────────
    v_min, v_max = NORMAL_RANGE["vibration"]
    vib_base = np.random.uniform(v_min, v_max * 0.5)
    vibration = vib_base + (v_max * mode_mult["vib"] - vib_base) * deg
    vibration = add_noise(vibration)
    if engine_id % 5 == 0:
        vibration = inject_spikes(vibration, n_spikes=5)
    
    # ── temperature ──────────────────────────────────────────────────────────
    t_min, t_max = NORMAL_RANGE["temperature"]
    temp_base = np.random.uniform(t_min, (t_min + t_max) / 2)
    temperature = temp_base + (t_max * mode_mult["temp"] - temp_base) * deg
    temperature = add_noise(temperature)
    
    # ── RPM ──────────────────────────────────────────────────────────────────
    r_min, r_max = NORMAL_RANGE["rpm"]
    rpm_base = np.random.uniform(r_min, r_max)
    rpm = rpm_base * (1 + (mode_mult["rpm"] - 1) * deg)
    rpm = add_noise(rpm, level=0.005)
    
    # ── oil pressure ─────────────────────────────────────────────────────────
    p_min, p_max = NORMAL_RANGE["oil_pressure"]
    pres_base = np.random.uniform((p_min + p_max) / 2, p_max)
    oil_pressure = pres_base * (1 + (mode_mult["pres"] - 1) * deg)
    oil_pressure = np.clip(add_noise(oil_pressure, level=0.03), 0.1, 10.0)
    
    # ── assemble ──────────────────────────────────────────────────────────────
    df = pd.DataFrame({
        "engine_id":   engine_id,
        "cycle":       cycles,
        "rul":         rul,
        "failure_mode": mode_name,
        "vibration":   np.round(vibration, 4),
        "temperature": np.round(temperature, 4),
        "rpm":         np.round(rpm, 2),
        "oil_pressure": np.round(oil_pressure, 4),
        # label: healthy (0) vs degraded (1)
        "is_degraded": (cycles > (total_cycles - FAILURE_WINDOW)).astype(int),
    })
    return df


def generate_dataset(n_engines: int = N_ENGINES) -> pd.DataFrame:
    frames = []
    for eid in range(n_engines):
        frames.append(generate_engine(eid))
    return pd.concat(frames, ignore_index=True)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    out_dir = Path(__file__).parent / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("🔧 Generating synthetic sensor data …")
    
    # train / test split by engine id
    df = generate_dataset(N_ENGINES)
    
    n_train = int(N_ENGINES * 0.8)
    train_df = df[df["engine_id"] < n_train].copy()
    test_df  = df[df["engine_id"] >= n_train].copy()
    
    # save
    train_path = out_dir / "train.csv"
    test_path  = out_dir / "test.csv"
    full_path  = out_dir / "full.csv"
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path,  index=False)
    df.to_csv(full_path,       index=False)
    
    # also save config for reference
    meta = {
        "n_engines":      N_ENGINES,
        "n_train":        n_train,
        "n_test":         N_ENGINES - n_train,
        "train_samples":  int(len(train_df)),
        "test_samples":   int(len(test_df)),
        "failure_modes":  list(FAILURE_MODES.keys()),
        "sensors":        ["vibration", "temperature", "rpm", "oil_pressure"],
        "rul_cap":        125,
        "failure_window": FAILURE_WINDOW,
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    
    print(f"✅ Dataset generated:")
    print(f"   Train : {len(train_df):,} rows  → {train_path}")
    print(f"   Test  : {len(test_df):,} rows  → {test_path}")
    print(f"   Full  : {len(df):,} rows  → {full_path}")
    print(f"\n📊 Class balance (is_degraded):")
    print(df["is_degraded"].value_counts(normalize=True).mul(100).round(1).to_string())
    print(f"\n📊 Failure mode distribution:")
    print(df.groupby("failure_mode")["engine_id"].nunique().to_string())
    return df


if __name__ == "__main__":
    main()
