"""
Model B — LSTM for Remaining Useful Life (RUL) Regression
===========================================================
Architecture (PyTorch):
  Input  → (batch, seq_len=30, n_features)
  LSTM(64) → Dropout(0.2)
  LSTM(32) → Dropout(0.2)
  Linear(16) → ReLU
  Linear(1)   ← RUL prediction (capped at 125)

Training strategy:
  - Adam lr=0.001
  - MSE loss (standard for regression)
"""

import numpy as np
import pandas as pd
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

SAVE_DIR    = Path(__file__).parent / "saved"
MODEL_PATH  = SAVE_DIR / "lstm_model.pt"
META_PATH   = SAVE_DIR / "lstm_meta.json"

SEQ_LEN     = 30
RUL_CAP     = 125
UNCERTAINTY_SAMPLES = 50

# ── model definition ──────────────────────────────────────────────────────────

class PyTorchLSTM(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, 64, batch_first=True)
        self.drop1 = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(64, 32, batch_first=True)
        self.drop2 = nn.Dropout(0.2)
        self.fc1 = nn.Linear(32, 16)
        self.relu = nn.ReLU()
        self.out = nn.Linear(16, 1)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x = self.drop1(x)
        x, _ = self.lstm2(x)
        # Take the output of the last timestep
        x = x[:, -1, :]
        x = self.drop2(x)
        x = self.relu(self.fc1(x))
        x = self.out(x)
        return x

# ── wrapper class ─────────────────────────────────────────────────────────────

class RULPredictor:
    """LSTM-based RUL predictor using PyTorch."""

    def __init__(self, seq_len: int = SEQ_LEN):
        self.seq_len:      int             = seq_len
        self.model:        Optional[nn.Module] = None
        self.feature_cols: list            = []
        self.n_features:   int             = 0
        self.history:      Optional[dict]  = None
        self.device = torch.device("cpu")

    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val: np.ndarray, y_val: np.ndarray,
        epochs: int = 15, batch_size: int = 64,
    ) -> "RULPredictor":
        
        self.n_features = X_train.shape[2]
        print(f"  🔮 Building PyTorch LSTM: seq_len={self.seq_len}, n_features={self.n_features}")
        
        self.model = PyTorchLSTM(self.n_features).to(self.device)
        optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        train_ds = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train).unsqueeze(1))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                preds = self.model(batch_x)
                loss = criterion(preds, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"    Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f}")
            
        self.history = {"loss": [0]}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            t_X = torch.FloatTensor(X).to(self.device)
            preds = self.model(t_X).cpu().numpy().squeeze()
        return np.clip(preds, 0, RUL_CAP)

    def predict_with_uncertainty(self, X: np.ndarray, n_samples: int = UNCERTAINTY_SAMPLES) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Enable dropout for MC sampling
        self.model.train()
        t_X = torch.FloatTensor(X).to(self.device)
        samples = []
        with torch.no_grad():
            for _ in range(n_samples):
                p = self.model(t_X).cpu().numpy().squeeze()
                samples.append(np.clip(p, 0, RUL_CAP))
                
        samples = np.stack(samples, axis=0)
        mean  = samples.mean(axis=0)
        lower = np.percentile(samples, 5,  axis=0)
        upper = np.percentile(samples, 95, axis=0)
        return mean, lower, upper

    def predict_single(self, sequence: np.ndarray, uncertainty: bool = True) -> Dict[str, Any]:
        X = sequence[np.newaxis, ...]
        if uncertainty:
            mean, lower, upper = self.predict_with_uncertainty(X)
            return {
                "rul_prediction": round(float(mean), 2) if np.isscalar(mean) else round(float(mean[0]), 2),
                "rul_lower_95": round(float(lower), 2) if np.isscalar(lower) else round(float(lower[0]), 2),
                "rul_upper_95": round(float(upper), 2) if np.isscalar(upper) else round(float(upper[0]), 2),
            }
        else:
            p = self.predict(X)
            return {"rul_prediction": round(float(p), 2) if np.isscalar(p) else round(float(p[0]), 2)}

    def save(self) -> None:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), MODEL_PATH)
        meta = {
            "seq_len": self.seq_len,
            "n_features": self.n_features,
            "feature_cols": self.feature_cols,
            "rul_cap": RUL_CAP,
        }
        with open(META_PATH, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  💾 PyTorch LSTM model saved → {SAVE_DIR}")

    @classmethod
    def load(cls) -> "RULPredictor":
        with open(META_PATH) as f:
            meta = json.load(f)
        predictor = cls(seq_len=meta["seq_len"])
        predictor.feature_cols = meta["feature_cols"]
        predictor.n_features   = meta["n_features"]
        
        predictor.model = PyTorchLSTM(predictor.n_features)
        predictor.model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
        predictor.model.eval()
        return predictor
