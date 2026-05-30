"""
Standalone synthetic CSV generator for dashboard upload testing.
Generates a clean CSV with the exact column format the dashboard expects.
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(99)

def generate_sample_csv(
    engine_id: str = "ENGINE_01",
    n_cycles: int = 100,
    failure_mode: str = "bearing_wear",
    out_path: str = None,
) -> pd.DataFrame:
    cycles = np.arange(1, n_cycles + 1)
    
    # sigmoid degradation
    midpoint  = n_cycles * 0.70
    deg       = 1.0 / (1.0 + np.exp(-0.15 * (cycles - midpoint)))
    
    failure_params = {
        "bearing_wear":    {"vib": 2.5, "temp": 1.8, "rpm": 0.90, "pres": 0.95},
        "thermal_runaway": {"vib": 1.2, "temp": 3.5, "rpm": 1.05, "pres": 0.85},
        "cavitation":      {"vib": 2.0, "temp": 1.3, "rpm": 0.85, "pres": 0.60},
        "oil_starvation":  {"vib": 1.8, "temp": 2.2, "rpm": 0.95, "pres": 0.40},
    }
    m = failure_params.get(failure_mode, failure_params["bearing_wear"])
    
    def noise(arr, frac=0.02):
        amp = arr.max() - arr.min() + 1e-8
        return arr + np.random.normal(0, amp * frac, arr.shape)
    
    vib  = noise(1.5 + (4.0 * m["vib"]  - 1.5) * deg)
    temp = noise(65.0 + (90.0 * m["temp"] - 65.0) * deg)
    rpm  = noise(1500 * (1 + (m["rpm"] - 1) * deg), frac=0.005)
    pres = np.clip(noise(4.5 * (1 + (m["pres"] - 1) * deg), frac=0.03), 0.1, 10.0)
    
    df = pd.DataFrame({
        "engine_id":    engine_id,
        "cycle":        cycles,
        "rul":          n_cycles - cycles,
        "is_degraded":  (cycles > (n_cycles - 30)).astype(int),
        "failure_mode": failure_mode,
        "vibration":    np.round(vib,  4),
        "temperature":  np.round(temp, 4),
        "rpm":          np.round(rpm,  2),
        "oil_pressure": np.round(pres, 4),
    })
    
    if out_path:
        df.to_csv(out_path, index=False)
        print(f"✅ Sample CSV saved → {out_path}")
    
    return df


def generate_multi_engine_csv(out_path: str = "data/sample_upload.csv"):
    frames = []
    configs = [
        ("ENGINE_01", 120, "bearing_wear"),
        ("ENGINE_02",  90, "thermal_runaway"),
        ("ENGINE_03", 150, "cavitation"),
        ("ENGINE_04",  80, "oil_starvation"),
    ]
    for eid, cyc, mode in configs:
        frames.append(generate_sample_csv(eid, cyc, mode))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out_path, index=False)
    print(f"✅ Multi-engine CSV saved → {out_path}  ({len(df):,} rows)")
    return df


if __name__ == "__main__":
    out = Path(__file__).parent.parent / "data" / "sample_upload.csv"
    generate_multi_engine_csv(str(out))
