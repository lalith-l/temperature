"""
Predictive Maintenance — Streamlit Dashboard
=============================================
Features:
  • Upload CSV of sensor readings OR use live demo mode
  • Real-time anomaly score timeline (color-coded)
  • RUL prediction with 90% confidence band
  • Sensor decomposition charts
  • Alert status panel
  • Per-engine drilldown
"""

import sys
import json
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ── page config (must be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="Predictive Maintenance Engine",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS theming ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #0a0e1a 0%, #0d1421 50%, #0a0e1a 100%);
    }

    section[data-testid="stSidebar"] {
        background: rgba(15, 20, 40, 0.95) !important;
        border-right: 1px solid rgba(99, 179, 237, 0.2);
    }

    /* Metric cards */
    .metric-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 20px 24px;
        text-align: center;
        backdrop-filter: blur(12px);
        transition: all 0.3s ease;
    }
    .metric-card:hover { border-color: rgba(99, 179, 237, 0.4); }

    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        line-height: 1;
        margin-bottom: 6px;
    }
    .metric-label {
        font-size: 0.78rem;
        color: rgba(255,255,255,0.5);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 500;
    }

    /* Alert badges */
    .alert-badge {
        display: inline-block;
        padding: 4px 16px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .alert-NORMAL   { background:#0d3d2b; color:#34d399; border:1px solid #34d399; }
    .alert-WATCH    { background:#1a2d4d; color:#60a5fa; border:1px solid #60a5fa; }
    .alert-WARNING  { background:#3d2a05; color:#fbbf24; border:1px solid #fbbf24; }
    .alert-HIGH     { background:#3d1a0d; color:#f97316; border:1px solid #f97316; }
    .alert-CRITICAL { background:#3d0d0d; color:#ef4444; border:1px solid #ef4444; }

    /* Section headers */
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #e2e8f0;
        margin: 28px 0 16px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(255,255,255,0.08);
    }

    /* Title */
    .main-title {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #63b3ed, #9f7aea, #f687b3);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    /* Plotly chart background */
    .js-plotly-plot .plotly .bg { fill: transparent !important; }

    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 16px;
    }
</style>
""", unsafe_allow_html=True)

# ── color palettes ────────────────────────────────────────────────────────────
ALERT_COLORS = {
    "NORMAL":   "#34d399",
    "WATCH":    "#60a5fa",
    "WARNING":  "#fbbf24",
    "HIGH":     "#f97316",
    "CRITICAL": "#ef4444",
}

SENSOR_COLORS = {
    "vibration":    "#a78bfa",
    "temperature":  "#f87171",
    "rpm":          "#34d399",
    "oil_pressure": "#60a5fa",
}

CHART_BG = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(255,255,255,0.06)"
FONT_COLOR  = "#cbd5e1"


def plotly_layout(title: str = "", height: int = 380) -> dict:
    return dict(
        title=dict(text=title, font=dict(color=FONT_COLOR, size=14)),
        paper_bgcolor=CHART_BG,
        plot_bgcolor="rgba(10,14,26,0.6)",
        height=height,
        font=dict(color=FONT_COLOR, family="Inter"),
        margin=dict(l=50, r=20, t=50, b=40),
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    )


# ── model loader (cached) ─────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading models …")
def load_models():
    try:
        from models.isolation_forest import AnomalyDetector
        from models.lstm_model import RULPredictor
        detector  = AnomalyDetector.load()
        predictor = RULPredictor.load()
        save_dir  = ROOT / "models" / "saved"
        with open(save_dir / "norm_params.json") as f:
            norm_params = json.load(f)
        return detector, predictor, norm_params
    except Exception as e:
        return None, None, None


# ── feature builder ───────────────────────────────────────────────────────────

def compute_features(df: pd.DataFrame, norm_params: dict) -> tuple:
    """Build features + normalize from raw sensor DataFrame."""
    from features.feature_engineering import build_features_per_engine
    feat_df = build_features_per_engine(df)
    feature_cols = norm_params["feature_cols"]
    feature_cols = [c for c in feature_cols if c in feat_df.columns]
    if not feature_cols:
        return None, []
    mean = pd.Series(norm_params["mean"])
    std  = pd.Series(norm_params["std"]).replace(0, 1)
    norm_df = feat_df.copy()
    cols_to_norm = [c for c in feature_cols if c in mean.index]
    norm_df[cols_to_norm] = (feat_df[cols_to_norm] - mean[cols_to_norm]) / std[cols_to_norm]
    return norm_df, feature_cols


def run_inference_on_df(
    df: pd.DataFrame,
    detector,
    predictor,
    norm_params: dict,
    seq_len: int = 30,
) -> pd.DataFrame:
    """Run full inference on a sensor DataFrame, one row at a time (rolling)."""
    from models.lstm_model import RUL_CAP
    df = df.sort_values("cycle").reset_index(drop=True)

    norm_df, feature_cols = compute_features(df, norm_params)
    if norm_df is None:
        st.error("Feature mismatch — check your CSV column names.")
        return pd.DataFrame()

    feats = norm_df[feature_cols].values.astype("float32")

    iso_scores = detector.score_array(feats)

    # LSTM rolling predictions
    rul_preds, rul_lower, rul_upper = [], [], []
    for i in range(len(feats)):
        start = max(0, i + 1 - seq_len)
        window = feats[start : i + 1]
        if len(window) < seq_len:
            pad    = np.repeat(window[[0]], seq_len - len(window), axis=0)
            window = np.vstack([pad, window])
        seq = window[-seq_len:][np.newaxis]
        mean_, lo, hi = predictor.predict_with_uncertainty(seq, n_samples=20)
        rul_preds.append(float(np.atleast_1d(mean_)[0]))
        rul_lower.append(float(np.atleast_1d(lo)[0]))
        rul_upper.append(float(np.atleast_1d(hi)[0]))

    df = df.copy()
    df["iso_score"]   = iso_scores
    df["neg_score"]   = -iso_scores
    df["is_anomaly"]  = (df["neg_score"] >= detector.threshold).astype(int)
    df["rul_pred"]    = np.clip(rul_preds,  0, RUL_CAP)
    df["rul_lower"]   = np.clip(rul_lower,  0, RUL_CAP)
    df["rul_upper"]   = np.clip(rul_upper,  0, RUL_CAP)

    def _alert(row):
        from api.schemas import get_alert_level, AlertLevel
        lvl = get_alert_level(row["rul_pred"], bool(row["is_anomaly"]))
        return lvl.value
    df["alert_level"] = df.apply(_alert, axis=1)

    return df


# ── demo data generator ───────────────────────────────────────────────────────

@st.cache_data(show_spinner="Generating demo data …")
def get_demo_data(n_cycles: int = 120, failure_mode: str = "bearing_wear") -> pd.DataFrame:
    from data.generate_synthetic_data import (
        sigmoid_degradation, add_noise, inject_spikes,
        NORMAL_RANGE, FAILURE_MODES
    )
    cycles = np.arange(1, n_cycles + 1)
    mode   = FAILURE_MODES.get(failure_mode, list(FAILURE_MODES.values())[0])
    deg    = sigmoid_degradation(cycles, n_cycles)

    v_min, v_max = NORMAL_RANGE["vibration"]
    t_min, t_max = NORMAL_RANGE["temperature"]
    r_min, r_max = NORMAL_RANGE["rpm"]
    p_min, p_max = NORMAL_RANGE["oil_pressure"]

    vib  = add_noise(1.5 + (v_max * mode["vib"]  - 1.5) * deg)
    temp = add_noise(65.0 + (t_max * mode["temp"] - 65.0) * deg)
    rpm  = add_noise(1500 * (1 + (mode["rpm"] - 1) * deg), level=0.005)
    pres = np.clip(add_noise(4.5 * (1 + (mode["pres"] - 1) * deg), level=0.03), 0.1, 10)

    return pd.DataFrame({
        "engine_id":    "DEMO",
        "cycle":        cycles,
        "rul":          n_cycles - cycles,
        "is_degraded":  (cycles > (n_cycles - 30)).astype(int),
        "vibration":    np.round(vib,  4),
        "temperature":  np.round(temp, 4),
        "rpm":          np.round(rpm,  2),
        "oil_pressure": np.round(pres, 4),
    })


# ── chart builders ────────────────────────────────────────────────────────────

def anomaly_timeline_chart(df: pd.DataFrame) -> go.Figure:
    """Anomaly score timeline with threshold + alert coloring."""
    alert_colors_map = df["alert_level"].map(ALERT_COLORS).fillna("#94a3b8")

    fig = go.Figure()

    # anomaly score area
    fig.add_trace(go.Scatter(
        x=df["cycle"], y=df["neg_score"],
        mode="lines", name="Anomaly Score",
        line=dict(color="#a78bfa", width=2),
        fill="tozeroy", fillcolor="rgba(167,139,250,0.1)",
    ))

    # threshold line
    if "neg_score" in df.columns and len(df) > 0:
        thr = df["neg_score"].quantile(0.95)
        fig.add_hline(
            y=thr, line_dash="dash",
            line_color="#f97316", line_width=1.5,
            annotation_text="Alert Threshold",
            annotation_font_color="#f97316",
        )

    # anomaly markers
    anom = df[df["is_anomaly"] == 1]
    if len(anom) > 0:
        fig.add_trace(go.Scatter(
            x=anom["cycle"], y=anom["neg_score"],
            mode="markers", name="Anomaly",
            marker=dict(color="#ef4444", size=8, symbol="circle",
                        line=dict(color="#ffffff", width=1)),
        ))

    fig.update_layout(**plotly_layout("Anomaly Score Over Time", height=340))
    fig.update_yaxes(title_text="Anomaly Score (↑ = more anomalous)")
    fig.update_xaxes(title_text="Cycle")
    return fig


def rul_chart(df: pd.DataFrame) -> go.Figure:
    """RUL prediction with confidence band."""
    fig = go.Figure()

    # confidence band
    fig.add_trace(go.Scatter(
        x=pd.concat([df["cycle"], df["cycle"][::-1]]),
        y=pd.concat([df["rul_upper"], df["rul_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(99,179,237,0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        name="90% CI",
        hoverinfo="skip",
    ))

    # true RUL (if available)
    if "rul" in df.columns and df["rul"].sum() > 0:
        fig.add_trace(go.Scatter(
            x=df["cycle"], y=df["rul"],
            mode="lines", name="True RUL",
            line=dict(color="#34d399", width=2, dash="dot"),
        ))

    # predicted RUL
    fig.add_trace(go.Scatter(
        x=df["cycle"], y=df["rul_pred"],
        mode="lines", name="Predicted RUL",
        line=dict(color="#63b3ed", width=2.5),
    ))

    # danger zone
    fig.add_hrect(y0=0, y1=15, fillcolor="rgba(239,68,68,0.07)",
                  line_width=0, annotation_text="Critical Zone",
                  annotation_font_color="#ef4444")

    fig.update_layout(**plotly_layout("Remaining Useful Life Prediction", height=340))
    fig.update_yaxes(title_text="RUL (cycles)")
    fig.update_xaxes(title_text="Cycle")
    return fig


def sensor_decomposition_chart(df: pd.DataFrame) -> go.Figure:
    """4-sensor subplot with rolling mean overlay."""
    sensors = ["vibration", "temperature", "rpm", "oil_pressure"]
    titles  = ["Vibration (mm/s)", "Temperature (°C)", "RPM", "Oil Pressure (bar)"]

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=titles,
        shared_xaxes=False,
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
    )

    positions = [(1,1), (1,2), (2,1), (2,2)]
    for sensor, (r, c) in zip(sensors, positions):
        color = SENSOR_COLORS[sensor]

        # raw signal
        fig.add_trace(go.Scatter(
            x=df["cycle"], y=df[sensor],
            mode="lines", name=sensor.capitalize(),
            line=dict(color=color, width=1.5),
            opacity=0.7,
            showlegend=False,
        ), row=r, col=c)

        # rolling mean (window=10)
        roll_col = f"{sensor}_roll_mean_10"
        if roll_col in df.columns:
            roll_mean = df[roll_col]
        else:
            roll_mean = df[sensor].rolling(10, min_periods=1).mean()

        fig.add_trace(go.Scatter(
            x=df["cycle"], y=roll_mean,
            mode="lines", name=f"{sensor} (trend)",
            line=dict(color=color, width=2.5),
            showlegend=False,
        ), row=r, col=c)

    fig.update_layout(
        **plotly_layout("Sensor Readings — Raw + 10-Cycle Rolling Mean", height=480),
    )
    for i in range(1, 5):
        fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
        fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def alert_gauge(alert_level: str) -> go.Figure:
    """Gauge chart showing current alert level."""
    level_map = {"NORMAL": 1, "WATCH": 2, "WARNING": 3, "HIGH": 4, "CRITICAL": 5}
    val   = level_map.get(alert_level, 1)
    color = ALERT_COLORS.get(alert_level, "#94a3b8")

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=val,
        number={"suffix": "", "font": {"size": 1}},
        gauge={
            "axis": {"range": [1, 5], "tickvals": [1,2,3,4,5],
                     "ticktext": ["NORMAL","WATCH","WARN","HIGH","CRIT"],
                     "tickfont": {"color": FONT_COLOR, "size": 10}},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "rgba(0,0,0,0)",
            "steps": [
                {"range": [1, 2], "color": "rgba(52,211,153,0.15)"},
                {"range": [2, 3], "color": "rgba(96,165,250,0.15)"},
                {"range": [3, 4], "color": "rgba(251,191,36,0.15)"},
                {"range": [4, 5], "color": "rgba(249,115,22,0.15)"},
                {"range": [5, 5.01], "color": "rgba(239,68,68,0.15)"},
            ],
            "threshold": {
                "line": {"color": color, "width": 4},
                "thickness": 0.8,
                "value": val,
            },
        },
        title={"text": f"<b>{alert_level}</b>", "font": {"color": color, "size": 16}},
    ))
    fig.update_layout(
        paper_bgcolor=CHART_BG,
        height=220,
        font=dict(color=FONT_COLOR),
        margin=dict(l=20, r=20, t=60, b=0),
    )
    return fig


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    sensors = ["vibration", "temperature", "rpm", "oil_pressure"]
    corr = df[sensors].corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=sensors, y=sensors,
        colorscale="RdBu_r",
        zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont={"size": 12},
        colorbar=dict(tickfont=dict(color=FONT_COLOR)),
    ))
    fig.update_layout(**plotly_layout("Sensor Correlation Matrix", height=300))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── load models ───────────────────────────────────────────────────────────
    detector, predictor, norm_params = load_models()
    models_ready = detector is not None and predictor is not None

    # ── sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🏭 PredMaint Engine")
        st.markdown("---")

        data_source = st.radio(
            "**Data Source**",
            ["🎯 Demo Mode", "📁 Upload CSV"],
            index=0,
        )

        st.markdown("---")
        st.markdown("### ⚙️ Model Status")
        if models_ready:
            st.success("✅ Models loaded")
            st.caption(f"Isolation Forest + LSTM ready")
        else:
            st.error("❌ Models not found")
            st.caption("Run `python training/train_pipeline.py` first")

        st.markdown("---")

        if data_source == "🎯 Demo Mode":
            st.markdown("### 🎛️ Demo Settings")
            failure_mode = st.selectbox(
                "Failure Mode",
                ["bearing_wear", "thermal_runaway", "cavitation", "oil_starvation"],
                format_func=lambda x: x.replace("_", " ").title(),
            )
            n_cycles = st.slider("Total Cycles", 60, 200, 120, 10)
            st.markdown("---")

        st.markdown("### 📋 Alert Legend")
        for lvl, col in ALERT_COLORS.items():
            st.markdown(f'<span class="alert-badge alert-{lvl}">{lvl}</span>', unsafe_allow_html=True)
            st.write("")

    # ── header ────────────────────────────────────────────────────────────────
    col_title, col_badge = st.columns([3, 1])
    with col_title:
        st.markdown('<p class="main-title">🏭 Predictive Maintenance Engine</p>', unsafe_allow_html=True)
        st.markdown(
            "Real-time anomaly detection + Remaining Useful Life prediction "
            "using **Isolation Forest** & **LSTM** neural networks.",
        )
    with col_badge:
        if models_ready:
            st.success("🟢 System Online")
        else:
            st.warning("🟡 Demo Mode (No Models)")

    st.markdown("---")

    # ── load data ─────────────────────────────────────────────────────────────
    df_raw = None

    if data_source == "🎯 Demo Mode":
        df_raw = get_demo_data(n_cycles=n_cycles, failure_mode=failure_mode)
        st.info(f"Demo: **{failure_mode.replace('_', ' ').title()}** failure mode — {n_cycles} cycles")

    elif data_source == "📁 Upload CSV":
        uploaded = st.file_uploader(
            "Upload sensor readings CSV",
            type=["csv"],
            help="Columns required: engine_id, cycle, vibration, temperature, rpm, oil_pressure",
        )
        if uploaded:
            try:
                df_raw = pd.read_csv(uploaded)
                required_cols = {"engine_id", "cycle", "vibration", "temperature", "rpm", "oil_pressure"}
                missing = required_cols - set(df_raw.columns)
                if missing:
                    st.error(f"Missing columns: {missing}")
                    df_raw = None
                else:
                    engine_ids = df_raw["engine_id"].unique().tolist()
                    chosen_engine = st.selectbox("Select Engine", engine_ids)
                    df_raw = df_raw[df_raw["engine_id"] == chosen_engine].copy()
                    df_raw["engine_id"] = chosen_engine
            except Exception as e:
                st.error(f"Error reading CSV: {e}")
        else:
            st.info("👆 Upload a CSV to get started, or switch to Demo Mode.")

    # ── inference ──────────────────────────────────────────────────────────────
    if df_raw is None:
        st.stop()

    if models_ready:
        with st.spinner("Running inference …"):
            df_result = run_inference_on_df(
                df_raw, detector, predictor, norm_params,
                seq_len=predictor.seq_len,
            )
    else:
        # demo without models: simulate scores
        df_result = df_raw.copy()
        n = len(df_result)
        from data.generate_synthetic_data import sigmoid_degradation
        deg = sigmoid_degradation(np.arange(1, n+1), n)
        noise = np.random.normal(0, 0.05, n)
        df_result["neg_score"]  = deg * 0.8 + noise
        df_result["iso_score"]  = -df_result["neg_score"]
        df_result["is_anomaly"] = (df_result["neg_score"] > 0.5).astype(int)
        df_result["rul_pred"]   = np.clip(125 * (1 - deg) + np.random.normal(0, 5, n), 0, 125)
        df_result["rul_lower"]  = np.clip(df_result["rul_pred"] - 15, 0, 125)
        df_result["rul_upper"]  = np.clip(df_result["rul_pred"] + 15, 0, 125)
        df_result["alert_level"] = "NORMAL"
        df_result.loc[df_result["neg_score"] > 0.3, "alert_level"] = "WATCH"
        df_result.loc[df_result["neg_score"] > 0.5, "alert_level"] = "WARNING"
        df_result.loc[df_result["neg_score"] > 0.65, "alert_level"] = "HIGH"
        df_result.loc[df_result["neg_score"] > 0.8, "alert_level"] = "CRITICAL"

    if df_result.empty:
        st.stop()

    # ── summary metrics ───────────────────────────────────────────────────────
    last = df_result.iloc[-1]
    alert_now = last.get("alert_level", "NORMAL")
    rul_now   = float(last.get("rul_pred", 0))
    anom_now  = float(last.get("neg_score", 0))
    total_anomalies = int(df_result["is_anomaly"].sum())

    m1, m2, m3, m4, m5 = st.columns(5)
    alert_color = ALERT_COLORS.get(alert_now, "#94a3b8")

    with m1:
        st.metric("🚦 Alert Level", alert_now, delta=None)
    with m2:
        st.metric("🔋 Predicted RUL", f"{rul_now:.0f} cycles")
    with m3:
        ci_lo = float(last.get("rul_lower", rul_now - 10))
        ci_hi = float(last.get("rul_upper", rul_now + 10))
        st.metric("📊 95% CI", f"{ci_lo:.0f} – {ci_hi:.0f}")
    with m4:
        st.metric("⚡ Anomaly Score", f"{anom_now:.3f}")
    with m5:
        st.metric("🔴 Anomaly Events", total_anomalies)

    st.markdown("---")

    # ── main charts row ────────────────────────────────────────────────────────
    c_left, c_right = st.columns([1, 1])
    with c_left:
        st.plotly_chart(anomaly_timeline_chart(df_result), use_container_width=True)
    with c_right:
        st.plotly_chart(rul_chart(df_result), use_container_width=True)

    # ── sensor decomposition ──────────────────────────────────────────────────
    st.plotly_chart(sensor_decomposition_chart(df_result), use_container_width=True)

    # ── gauge + correlation ───────────────────────────────────────────────────
    g_col, heat_col = st.columns([1, 2])
    with g_col:
        st.markdown('<p class="section-header">Current Alert Status</p>', unsafe_allow_html=True)
        st.plotly_chart(alert_gauge(alert_now), use_container_width=True)

    with heat_col:
        st.plotly_chart(correlation_heatmap(df_result), use_container_width=True)

    # ── anomaly events table ──────────────────────────────────────────────────
    st.markdown('<p class="section-header">⚠️ Anomaly Events Log</p>', unsafe_allow_html=True)
    anomaly_df = df_result[df_result["is_anomaly"] == 1][
        ["cycle", "vibration", "temperature", "rpm", "oil_pressure", "neg_score", "rul_pred", "alert_level"]
    ].tail(20).sort_values("cycle", ascending=False)

    if len(anomaly_df) > 0:
        st.dataframe(
            anomaly_df.style
                .format({
                    "neg_score": "{:.4f}",
                    "rul_pred":  "{:.1f}",
                    "vibration": "{:.3f}",
                    "temperature": "{:.2f}",
                    "rpm": "{:.1f}",
                    "oil_pressure": "{:.3f}",
                })
                .background_gradient(subset=["neg_score"], cmap="Reds"),
            use_container_width=True,
            height=300,
        )
    else:
        st.success("✅ No anomalies detected in the current window.")

    # ── raw data ──────────────────────────────────────────────────────────────
    with st.expander("📋 View Raw Data"):
        st.dataframe(df_result.tail(50), use_container_width=True)

    # ── API info ──────────────────────────────────────────────────────────────
    with st.expander("🔌 API Usage Example"):
        st.code("""
# POST /predict
import requests, json

payload = {
  "engine_id": "E01",
  "sensor_readings": [
    {"vibration": 2.1, "temperature": 75.3, "rpm": 1485, "oil_pressure": 4.2},
    # ... (send at least 5 readings, up to 30 for best accuracy)
  ]
}

response = requests.post("http://localhost:8000/predict", json=payload)
print(json.dumps(response.json(), indent=2))

# Expected output:
# {
#   "engine_id": "E01",
#   "anomaly_score": -0.23,
#   "is_anomaly": true,
#   "rul_prediction": 18.5,
#   "rul_lower_95": 12.1,
#   "rul_upper_95": 24.8,
#   "alert_level": "HIGH",
#   "message": "🔴 High risk — maintenance required soon"
# }
        """, language="python")

    st.markdown("---")
    st.markdown(
        "<center style='color:rgba(255,255,255,0.3); font-size:0.75rem'>"
        "Predictive Maintenance Engine • Isolation Forest + LSTM • FastAPI + Streamlit"
        "</center>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
