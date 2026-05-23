"""
dashboard.py — Streamlit dashboard untuk Credit Risk Scoring.

Connect ke FastAPI backend di localhost:8000.

Cara run:
    streamlit run app/dashboard.py

Pastikan FastAPI sudah running:
    uvicorn api.main:app --reload --port 8000
"""

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import json
from typing import Optional

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title = "Credit Risk Scoring",
    page_icon  = "💳",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────

st.markdown("""
<style>
    /* Import font */
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* Hide default streamlit chrome */
    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }
    header     { visibility: hidden; }

    /* Main background */
    .stApp {
        background-color: #0F1117;
        color: #E2E8F0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #161B27;
        border-right: 1px solid #1E2A3A;
    }

    /* Metric cards */
    .metric-card {
        background: #161B27;
        border: 1px solid #1E2A3A;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
    }
    .metric-card .label {
        font-size: 11px;
        font-weight: 500;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #64748B;
        margin-bottom: 8px;
    }
    .metric-card .value {
        font-family: 'DM Mono', monospace;
        font-size: 28px;
        font-weight: 500;
        color: #E2E8F0;
    }
    .metric-card .sub {
        font-size: 12px;
        color: #64748B;
        margin-top: 4px;
    }

    /* Risk badge */
    .risk-badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 999px;
        font-family: 'DM Mono', monospace;
        font-size: 13px;
        font-weight: 500;
        letter-spacing: 0.05em;
    }
    .risk-low    { background: #0F3323; color: #34D399; border: 1px solid #34D399; }
    .risk-medium { background: #2D1F07; color: #FBBF24; border: 1px solid #FBBF24; }
    .risk-high   { background: #2A0F0F; color: #F87171; border: 1px solid #F87171; }

    /* Prediction box */
    .prediction-box {
        border-radius: 16px;
        padding: 28px 32px;
        text-align: center;
        margin: 16px 0;
    }
    .prediction-default {
        background: linear-gradient(135deg, #2A0F0F 0%, #1A0808 100%);
        border: 1px solid #F87171;
    }
    .prediction-safe {
        background: linear-gradient(135deg, #0A2218 0%, #061510 100%);
        border: 1px solid #34D399;
    }
    .prediction-label {
        font-family: 'DM Mono', monospace;
        font-size: 32px;
        font-weight: 500;
        margin-bottom: 8px;
    }
    .prediction-prob {
        font-family: 'DM Mono', monospace;
        font-size: 48px;
        font-weight: 500;
        line-height: 1;
    }
    .prediction-sub {
        font-size: 13px;
        color: #94A3B8;
        margin-top: 8px;
    }

    /* Section header */
    .section-header {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #475569;
        border-bottom: 1px solid #1E2A3A;
        padding-bottom: 8px;
        margin: 24px 0 16px;
    }

    /* Status dot */
    .status-dot {
        display: inline-block;
        width: 8px; height: 8px;
        border-radius: 50%;
        margin-right: 6px;
    }
    .dot-ok      { background: #34D399; }
    .dot-error   { background: #F87171; }
    .dot-loading { background: #FBBF24; }

    /* Explanation summary box */
    .summary-box {
        background: #161B27;
        border: 1px solid #1E2A3A;
        border-left: 3px solid #3B82F6;
        border-radius: 8px;
        padding: 14px 18px;
        font-size: 13px;
        color: #94A3B8;
        font-style: italic;
        margin: 12px 0;
    }

    /* Info card */
    .info-card {
        background: #161B27;
        border: 1px solid #1E2A3A;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 10px;
    }
    .info-card .key {
        font-size: 11px;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 4px;
    }
    .info-card .val {
        font-family: 'DM Mono', monospace;
        font-size: 14px;
        color: #CBD5E1;
    }

    /* Streamlit overrides */
    .stNumberInput > div > div > input,
    .stSlider > div > div > div {
        background: #161B27 !important;
        border-color: #1E2A3A !important;
        color: #E2E8F0 !important;
    }
    div[data-testid="stForm"] {
        background: transparent;
        border: none;
        padding: 0;
    }
    .stButton > button {
        background: #2563EB;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-family: 'DM Sans', sans-serif;
        font-weight: 500;
        font-size: 14px;
        width: 100%;
        transition: background 0.2s;
    }
    .stButton > button:hover {
        background: #1D4ED8;
    }
    .stTabs [data-baseweb="tab"] {
        color: #64748B;
        font-family: 'DM Sans', sans-serif;
    }
    .stTabs [aria-selected="true"] {
        color: #E2E8F0 !important;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# API helpers
# ──────────────────────────────────────────────

@st.cache_data(ttl=30)
def fetch_health() -> Optional[dict]:
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

@st.cache_data(ttl=60)
def fetch_model_info() -> Optional[dict]:
    try:
        r = requests.get(f"{API_BASE}/model/info", timeout=3)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

def predict_single(payload: dict) -> Optional[dict]:
    try:
        r = requests.post(f"{API_BASE}/predict", json=payload, timeout=10)
        if r.status_code == 200:
            return r.json()
        else:
            st.error(f"API error {r.status_code}: {r.json().get('detail', 'Unknown error')}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API. Make sure FastAPI is running at localhost:8000")
        return None
    except Exception as e:
        st.error(f"Request failed: {e}")
        return None


# ──────────────────────────────────────────────
# Chart builders
# ──────────────────────────────────────────────

def build_gauge(probability: float) -> go.Figure:
    """Gauge chart untuk probability of default."""
    color = (
        "#F87171" if probability >= 0.50 else
        "#FBBF24" if probability >= 0.20 else
        "#34D399"
    )
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = probability * 100,
        number = {"suffix": "%", "font": {"size": 36, "color": color, "family": "DM Mono"}},
        gauge = {
            "axis": {
                "range": [0, 100],
                "tickwidth": 1,
                "tickcolor": "#1E2A3A",
                "tickfont": {"color": "#475569", "size": 10},
            },
            "bar": {"color": color, "thickness": 0.7},
            "bgcolor": "#161B27",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  20], "color": "#0F3323"},
                {"range": [20, 50], "color": "#1C1A0A"},
                {"range": [50, 100], "color": "#1F0A0A"},
            ],
            "threshold": {
                "line": {"color": "#FFFFFF", "width": 2},
                "thickness": 0.8,
                "value": 35,  # threshold
            },
        },
        title = {"text": "P(Default)", "font": {"size": 13, "color": "#64748B", "family": "DM Sans"}},
    ))
    fig.update_layout(
        height = 220,
        margin = dict(t=30, b=10, l=20, r=20),
        paper_bgcolor = "rgba(0,0,0,0)",
        font = {"family": "DM Mono"},
    )
    return fig


def build_shap_chart(risk_factors: list, mitigators: list) -> go.Figure:
    """Horizontal bar chart untuk SHAP factors."""
    items = mitigators[::-1] + risk_factors  # neg dulu, lalu pos
    labels = [f['description'] for f in items]
    values = [f['shap_impact'] for f in items]
    colors = ["#34D399" if v < 0 else "#F87171" for v in values]

    fig = go.Figure(go.Bar(
        x           = values,
        y           = labels,
        orientation = "h",
        marker_color= colors,
        marker_line = dict(width=0),
        text        = [f"{v:+.4f}" for v in values],
        textposition= "outside",
        textfont    = dict(family="DM Mono", size=11, color="#94A3B8"),
        hovertemplate = "<b>%{y}</b><br>SHAP: %{x:+.4f}<extra></extra>",
    ))

    fig.add_vline(x=0, line_color="#2D3748", line_width=1.5)

    fig.update_layout(
        height      = max(280, len(items) * 42),
        margin      = dict(t=10, b=10, l=10, r=80),
        paper_bgcolor = "rgba(0,0,0,0)",
        plot_bgcolor  = "rgba(0,0,0,0)",
        xaxis = dict(
            showgrid     = True,
            gridcolor    = "#1E2A3A",
            zeroline     = False,
            tickfont     = dict(family="DM Mono", size=10, color="#475569"),
            title        = dict(text="SHAP contribution to P(default)", font=dict(size=11, color="#475569")),
        ),
        yaxis = dict(
            showgrid  = False,
            tickfont  = dict(family="DM Sans", size=12, color="#CBD5E1"),
            automargin= True,
        ),
        showlegend = False,
    )
    return fig


def build_metrics_chart(metrics: dict) -> go.Figure:
    """Bar chart untuk model metrics."""
    labels = ["AUC-ROC (Val)", "PR-AUC (Val)", "AUC-ROC (Test)", "PR-AUC (Test)"]
    values = [
        metrics.get("val_auroc",  0),
        metrics.get("val_prauc",  0),
        metrics.get("test_auroc", 0),
        metrics.get("test_prauc", 0),
    ]
    colors = ["#3B82F6", "#6366F1", "#2563EB", "#4F46E5"]

    fig = go.Figure(go.Bar(
        x           = labels,
        y           = values,
        marker_color= colors,
        marker_line = dict(width=0),
        text        = [f"{v:.4f}" for v in values],
        textposition= "outside",
        textfont    = dict(family="DM Mono", size=12, color="#CBD5E1"),
    ))
    fig.update_layout(
        height      = 280,
        margin      = dict(t=20, b=10, l=10, r=10),
        paper_bgcolor = "rgba(0,0,0,0)",
        plot_bgcolor  = "rgba(0,0,0,0)",
        xaxis = dict(
            showgrid  = False,
            tickfont  = dict(family="DM Sans", size=12, color="#94A3B8"),
        ),
        yaxis = dict(
            range     = [0, 1.1],
            showgrid  = True,
            gridcolor = "#1E2A3A",
            tickfont  = dict(family="DM Mono", size=10, color="#475569"),
        ),
        showlegend = False,
    )
    return fig


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
        <div style="padding: 8px 0 24px;">
            <div style="font-family:'DM Mono',monospace; font-size:11px; color:#475569; letter-spacing:0.1em; text-transform:uppercase; margin-bottom:6px;">SYSTEM</div>
            <div style="font-family:'DM Sans',sans-serif; font-size:20px; font-weight:600; color:#E2E8F0;">Credit Risk</div>
            <div style="font-family:'DM Mono',monospace; font-size:11px; color:#475569;">Scoring Dashboard</div>
        </div>
    """, unsafe_allow_html=True)

    # API status
    health = fetch_health()
    if health and health.get("status") == "ok":
        dot_class = "dot-ok"
        status_text = "API Connected"
        status_color = "#34D399"
    elif health:
        dot_class = "dot-loading"
        status_text = "API Degraded"
        status_color = "#FBBF24"
    else:
        dot_class = "dot-error"
        status_text = "API Offline"
        status_color = "#F87171"

    st.markdown(f"""
        <div style="display:flex; align-items:center; padding:10px 12px; background:#0F1117; border:1px solid #1E2A3A; border-radius:8px; margin-bottom:20px;">
            <span class="status-dot {dot_class}"></span>
            <span style="font-size:13px; color:{status_color}; font-family:'DM Mono',monospace;">{status_text}</span>
        </div>
    """, unsafe_allow_html=True)

    if health:
        st.markdown(f"""
            <div class="info-card">
                <div class="key">Model Version</div>
                <div class="val">{health.get('model_version', '—')}</div>
            </div>
            <div class="info-card">
                <div class="key">Decision Threshold</div>
                <div class="val">{health.get('threshold', '—')}</div>
            </div>
            <div class="info-card">
                <div class="key">Features</div>
                <div class="val">{health.get('n_features', '—')}</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Navigation
    st.markdown('<div class="section-header">Navigation</div>', unsafe_allow_html=True)
    page = st.radio(
        label     = "Page",
        options   = ["🎯  Single Prediction", "📊  Model Info"],
        label_visibility = "collapsed",
    )


# ──────────────────────────────────────────────
# Page: Single Prediction
# ──────────────────────────────────────────────

if page == "🎯  Single Prediction":

    st.markdown("""
        <h1 style="font-family:'DM Sans',sans-serif; font-size:26px; font-weight:600; color:#E2E8F0; margin-bottom:4px;">
            Applicant Scoring
        </h1>
        <p style="font-size:14px; color:#64748B; margin-bottom:28px;">
            Isi data aplikant di bawah, lalu klik <b>Score Applicant</b> untuk mendapatkan prediksi dan SHAP explanation.
        </p>
    """, unsafe_allow_html=True)

    col_form, col_result = st.columns([1, 1.1], gap="large")

    # ── Input Form ──
    with col_form:
        st.markdown('<div class="section-header">Applicant Data</div>', unsafe_allow_html=True)

        with st.form("predict_form"):

            revolving_util = st.number_input(
                "Revolving Utilization",
                min_value=0.0, max_value=1.5, value=0.42, step=0.01,
                help="Credit card utilization rate (0.0–1.5). >1.0 = over-limit.",
                format="%.2f",
            )
            age = st.number_input(
                "Age",
                min_value=18, max_value=105, value=45, step=1,
                help="Usia aplikant (18–105 tahun).",
            )
            monthly_income = st.number_input(
                "Monthly Income (USD)",
                min_value=0.0, max_value=1_000_000.0, value=5000.0, step=100.0,
                help="Pendapatan bulanan dalam USD. Kosongkan jika tidak diketahui.",
                format="%.0f",
            )
            debt_ratio = st.number_input(
                "Debt Ratio",
                min_value=0.0, max_value=10.0, value=0.35, step=0.01,
                help="Rasio total cicilan / pendapatan bulanan.",
                format="%.2f",
            )
            open_credit = st.number_input(
                "Open Credit Lines",
                min_value=0, max_value=60, value=8, step=1,
                help="Jumlah kredit aktif (kartu kredit, KPR, dll).",
            )
            real_estate = st.number_input(
                "Real Estate Loans",
                min_value=0, max_value=30, value=1, step=1,
                help="Jumlah pinjaman properti.",
            )
            dependents = st.number_input(
                "Dependents",
                min_value=0, max_value=20, value=2, step=1,
                help="Jumlah tanggungan (di luar pasangan).",
            )

            st.markdown('<div class="section-header">Late Payment History</div>', unsafe_allow_html=True)

            late_30_59 = st.number_input("30–59 Days Late", min_value=0, max_value=20, value=0, step=1)
            late_60_89 = st.number_input("60–89 Days Late", min_value=0, max_value=20, value=0, step=1)
            late_90    = st.number_input("90+ Days Late",   min_value=0, max_value=20, value=0, step=1)

            submitted = st.form_submit_button("⚡  Score Applicant")

    # ── Results ──
    with col_result:
        st.markdown('<div class="section-header">Prediction Result</div>', unsafe_allow_html=True)

        if not submitted:
            st.markdown("""
                <div style="text-align:center; padding:60px 20px; color:#2D3748;">
                    <div style="font-size:48px; margin-bottom:16px;">💳</div>
                    <div style="font-family:'DM Mono',monospace; font-size:13px; color:#374151;">
                        Isi form dan klik<br>Score Applicant
                    </div>
                </div>
            """, unsafe_allow_html=True)

        else:
            payload = {
                "revolving_utilization": revolving_util,
                "age":                   int(age),
                "late_30_59_days":       int(late_30_59),
                "debt_ratio":            debt_ratio,
                "monthly_income":        float(monthly_income) if monthly_income > 0 else None,
                "open_credit_lines":     int(open_credit),
                "late_90_days":          int(late_90),
                "real_estate_loans":     int(real_estate),
                "late_60_89_days":       int(late_60_89),
                "dependents":            int(dependents),
            }

            with st.spinner("Scoring..."):
                result = predict_single(payload)

            if result:
                prob       = result["probability"]
                prediction = result["prediction"]
                risk       = result["risk_label"]
                baseline   = result["baseline_probability"]
                vs_base    = result["probability_vs_baseline"]

                # Prediction box
                box_class = "prediction-default" if prediction == "DEFAULT" else "prediction-safe"
                prob_color = "#F87171" if prediction == "DEFAULT" else "#34D399"
                risk_class = {"LOW": "risk-low", "MEDIUM": "risk-medium", "HIGH": "risk-high"}[risk]

                st.markdown(f"""
                    <div class="prediction-box {box_class}">
                        <div class="prediction-label" style="color:{prob_color};">{prediction}</div>
                        <div class="prediction-prob" style="color:{prob_color};">{prob:.1%}</div>
                        <div class="prediction-sub">probability of default</div>
                        <div style="margin-top:12px;">
                            <span class="risk-badge {risk_class}">{risk} RISK</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                # Gauge
                st.plotly_chart(build_gauge(prob), use_container_width=True, config={"displayModeBar": False})

                # Context metrics
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"""
                        <div class="metric-card">
                            <div class="label">Baseline P(Default)</div>
                            <div class="value" style="font-size:22px;">{baseline:.1%}</div>
                            <div class="sub">avg semua aplikant</div>
                        </div>
                    """, unsafe_allow_html=True)
                with c2:
                    sign  = "+" if vs_base > 0 else ""
                    color = "#F87171" if vs_base > 0 else "#34D399"
                    st.markdown(f"""
                        <div class="metric-card">
                            <div class="label">vs Baseline</div>
                            <div class="value" style="font-size:22px; color:{color};">{sign}{vs_base:.1%}</div>
                            <div class="sub">selisih dari rata-rata</div>
                        </div>
                    """, unsafe_allow_html=True)

                # Explanation summary
                st.markdown(f"""
                    <div class="summary-box">
                        {result.get("explanation_summary", "")}
                    </div>
                """, unsafe_allow_html=True)

    # ── SHAP Chart (full width di bawah) ──
    if submitted and "result" in dir() and result:
        st.markdown('<div class="section-header" style="margin-top:32px;">SHAP Explanation — Top Risk & Mitigating Factors</div>', unsafe_allow_html=True)

        risk_factors = result.get("top_risk_factors", [])
        mitigators   = result.get("top_mitigators", [])

        col_shap, col_table = st.columns([1.6, 1], gap="large")

        with col_shap:
            st.markdown("""
                <div style="font-size:12px; color:#475569; margin-bottom:8px;">
                    🔴 Merah = naikan risiko &nbsp;|&nbsp; 🟢 Hijau = turunkan risiko &nbsp;|&nbsp; Garis putih = threshold model
                </div>
            """, unsafe_allow_html=True)
            fig = build_shap_chart(risk_factors, mitigators)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with col_table:
            st.markdown("**Top Risk Factors**")
            for f in risk_factors:
                st.markdown(f"""
                    <div style="display:flex; justify-content:space-between; align-items:center;
                                padding:8px 12px; margin-bottom:6px;
                                background:#1A0808; border:1px solid #3B1010;
                                border-radius:8px;">
                        <span style="font-size:12px; color:#FCA5A5;">{f['description']}</span>
                        <span style="font-family:'DM Mono',monospace; font-size:12px;
                                     color:#F87171; font-weight:500;">+{f['shap_impact']:.4f}</span>
                    </div>
                """, unsafe_allow_html=True)

            st.markdown("**Top Mitigating Factors**")
            for f in mitigators:
                st.markdown(f"""
                    <div style="display:flex; justify-content:space-between; align-items:center;
                                padding:8px 12px; margin-bottom:6px;
                                background:#061510; border:1px solid #0D3320;
                                border-radius:8px;">
                        <span style="font-size:12px; color:#6EE7B7;">{f['description']}</span>
                        <span style="font-family:'DM Mono',monospace; font-size:12px;
                                     color:#34D399; font-weight:500;">{f['shap_impact']:.4f}</span>
                    </div>
                """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Page: Model Info
# ──────────────────────────────────────────────

elif page == "📊  Model Info":

    st.markdown("""
        <h1 style="font-family:'DM Sans',sans-serif; font-size:26px; font-weight:600; color:#E2E8F0; margin-bottom:4px;">
            Model Information
        </h1>
        <p style="font-size:14px; color:#64748B; margin-bottom:28px;">
            Detail training, hyperparameter terbaik, dan evaluation metrics.
        </p>
    """, unsafe_allow_html=True)

    info = fetch_model_info()

    if not info:
        st.error("Tidak bisa mengambil model info dari API. Pastikan FastAPI sedang berjalan.")
    else:
        # ── Top metrics ──
        metrics = info.get("metrics", {})
        cols = st.columns(4)
        metric_data = [
            ("AUC-ROC", "Validation", metrics.get("val_auroc",  0)),
            ("PR-AUC",  "Validation", metrics.get("val_prauc",  0)),
            ("AUC-ROC", "Test Set",   metrics.get("test_auroc", 0)),
            ("PR-AUC",  "Test Set",   metrics.get("test_prauc", 0)),
        ]
        for col, (label, sublabel, val) in zip(cols, metric_data):
            with col:
                color = "#34D399" if val >= 0.8 else "#FBBF24" if val >= 0.7 else "#F87171"
                st.markdown(f"""
                    <div class="metric-card">
                        <div class="label">{label}</div>
                        <div class="value" style="color:{color};">{val:.4f}</div>
                        <div class="sub">{sublabel}</div>
                    </div>
                """, unsafe_allow_html=True)

        st.markdown("")

        # ── Metrics chart ──
        st.markdown('<div class="section-header">Evaluation Metrics</div>', unsafe_allow_html=True)
        st.markdown("""
            <div style="font-size:12px; color:#475569; margin-bottom:8px;">
                PR-AUC adalah metric utama — lebih informatif dari AUC-ROC untuk imbalanced dataset.
            </div>
        """, unsafe_allow_html=True)
        st.plotly_chart(build_metrics_chart(metrics), use_container_width=True, config={"displayModeBar": False})

        # ── Training & Optuna info ──
        col_train, col_optuna = st.columns(2, gap="large")

        with col_train:
            st.markdown('<div class="section-header">Training Config</div>', unsafe_allow_html=True)
            training = info.get("training", {})
            items = [
                ("Train size",   f"{training.get('train_size', '—'):,}"),
                ("Val size",     f"{training.get('val_size', '—'):,}"),
                ("Test size",    f"{training.get('test_size', '—'):,}"),
                ("SMOTE",        "✓ Yes" if training.get("smote") else "No"),
                ("Scaler",       training.get("scaler", "—")),
                ("Imputer",      training.get("imputer", "—")),
                ("Threshold",    str(info.get("best_threshold", "—"))),
            ]
            for key, val in items:
                st.markdown(f"""
                    <div class="info-card">
                        <div class="key">{key}</div>
                        <div class="val">{val}</div>
                    </div>
                """, unsafe_allow_html=True)

        with col_optuna:
            st.markdown('<div class="section-header">Best Hyperparameters (Optuna)</div>', unsafe_allow_html=True)
            best_params = info.get("best_params", {})
            if best_params:
                for key, val in best_params.items():
                    display_val = f"{val:.6f}" if isinstance(val, float) else str(val)
                    st.markdown(f"""
                        <div class="info-card">
                            <div class="key">{key}</div>
                            <div class="val">{display_val}</div>
                        </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown('<div style="color:#475569; font-size:13px;">No hyperparameter data.</div>', unsafe_allow_html=True)

        # ── Optuna summary ──
        optuna_info = info.get("optuna", {})
        if optuna_info:
            st.markdown('<div class="section-header">Optuna Study</div>', unsafe_allow_html=True)
            o_cols = st.columns(4)
            o_items = [
                ("Trials",      str(optuna_info.get("n_trials", "—"))),
                ("Best Trial",  f"#{optuna_info.get('best_trial', '—')}"),
                ("Sampler",     optuna_info.get("sampler", "—")),
                ("Metric",      optuna_info.get("metric", "—")),
            ]
            for col, (key, val) in zip(o_cols, o_items):
                with col:
                    st.markdown(f"""
                        <div class="metric-card">
                            <div class="label">{key}</div>
                            <div class="value" style="font-size:16px; color:#94A3B8;">{val}</div>
                        </div>
                    """, unsafe_allow_html=True)
