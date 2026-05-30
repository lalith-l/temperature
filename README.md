# 🏭 Predictive Maintenance Engine for Industrial Machinery

![Dashboard CRITICAL Alert State](dashboard_critical.png)

A production-grade ML system for real-time anomaly detection and Remaining Useful Life (RUL) prediction using vibration, temperature, RPM, and pressure sensor data.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Sensor Data Layer                           │
│        Vibration │ Temperature │ RPM │ Oil Pressure             │
└────────────────────────┬────────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────────┐
│                  Feature Engineering                            │
│   Rolling Stats │ Lag Features │ Rate-of-Change │ Cross-Ratios  │
└────────────────────────┬────────────────────────────────────────┘
                         │
          ┌──────────────┴──────────────┐
          │                             │
┌─────────▼──────────┐       ┌──────────▼──────────┐
│  Model A            │       │  Model B             │
│  Isolation Forest   │       │  LSTM (RUL)          │
│  Anomaly Scoring    │       │  Sequence Prediction │
└─────────┬──────────┘       └──────────┬──────────┘
          │                             │
          └──────────────┬──────────────┘
                         │
┌────────────────────────▼────────────────────────────────────────┐
│                    FastAPI Service                              │
│              POST /predict → Risk Score + Alert                 │
└────────────────────────┬────────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────────┐
│                  Streamlit Dashboard                            │
│         Real-time Anomaly Timeline + RUL Confidence Bands       │
└─────────────────────────────────────────────────────────────────┘
```

## 📦 Project Structure

```
temperature/
├── data/
│   ├── generate_synthetic_data.py    # Synthetic sensor data generator
│   └── processed/                   # Processed datasets
├── features/
│   └── feature_engineering.py       # Feature extraction pipeline
├── models/
│   ├── isolation_forest.py          # Anomaly detection model
│   ├── lstm_model.py                # LSTM RUL prediction model
│   └── saved/                       # Saved model artifacts
├── api/
│   ├── main.py                      # FastAPI application
│   └── schemas.py                   # Pydantic models
├── dashboard/
│   └── app.py                       # Streamlit dashboard
├── training/
│   └── train_pipeline.py            # End-to-end training
├── utils/
│   └── metrics.py                   # NASA scoring + domain metrics
├── requirements.txt
├── setup.py
└── README.md
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Data
```bash
python data/generate_synthetic_data.py
```

### 3. Train Models
```bash
python training/train_pipeline.py
```

### 4. Start FastAPI Server
```bash
uvicorn api.main:app --reload --port 8000
```

### 5. Launch Dashboard
```bash
streamlit run dashboard/app.py
```

## 📊 Models

### Isolation Forest (Anomaly Detection)
- Trained on **healthy cycles only** (unsupervised)
- Outputs anomaly score (negative = more anomalous)
- Threshold tuned for **5% false positive rate**

### LSTM (RUL Prediction)
- Input: 30-cycle rolling window × N features
- Architecture: `LSTM(64) → Dropout(0.2) → LSTM(32) → Dense(1)`
- RUL capped at 125 cycles (handles non-linear degradation)
- Evaluated with **NASA asymmetric scoring function**

## 📈 Performance Results

| Metric | Result | Description |
|--------|--------|-------------|
| **RUL RMSE** | `12.24` | Root Mean Square Error on Remaining Useful Life (Test Set) |
| **NASA Score** | `2113.46` | Asymmetric penalty (late predictions penalized exponentially) |
| **Anomaly Precision** | `0.810` | Precision at a calibrated `5% FPR` threshold |
| **Anomaly Recall** | `0.883` | Recall for detecting degraded states |
| **Early Warning** | `38.3` cycles | Mean cycles before failure that the system throws a WARNING |

## 🔌 API

```http
POST /predict
Content-Type: application/json

{
  "engine_id": "E01",
  "sensor_readings": [[...30 cycles of sensor data...]]
}
```

Response:
```json
{
  "anomaly_score": -0.23,
  "is_anomaly": true,
  "rul_prediction": 18,
  "alert_level": "HIGH",
  "confidence_lower": 12,
  "confidence_upper": 24
}
```
