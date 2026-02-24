"""
Sales Forecasting Dashboard
============================
A Streamlit-based interactive dashboard for sales trend prediction
using Prophet / ARIMA time-series models.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

from utils.data_loader import load_file, detect_columns, clean_data
from utils.forecasting import run_prophet, run_arima
from utils.viz import (
    plot_historical, plot_forecast, plot_seasonality,
    plot_components, plot_correlation_heatmap, summary_metrics
)

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background: #0f1117; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1f2e 0%, #141824 100%);
        border-right: 1px solid #2d3748;
    }

    /* Cards */
    .metric-card {
        background: linear-gradient(135deg, #1e2538 0%, #252d42 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: transform 0.2s;
    }
    .metric-card:hover { transform: translateY(-2px); }
    .metric-value { font-size: 2rem; font-weight: 700; color: #63b3ed; }
    .metric-label { font-size: 0.85rem; color: #a0aec0; margin-top: 4px; }
    .metric-delta { font-size: 0.9rem; margin-top: 6px; }

    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, #2d3748, transparent);
        border-left: 4px solid #63b3ed;
        padding: 10px 16px;
        border-radius: 4px;
        margin: 16px 0 12px 0;
        font-weight: 600;
        color: #e2e8f0;
    }

    /* Tag pills */
    .tag { display:inline-block; background:#2d3748; border-radius:20px;
           padding:3px 10px; font-size:0.78rem; color:#90cdf4; margin:2px; }

    /* Alert boxes */
    .alert-warn { background:#2d2a00; border:1px solid #d69e2e;
                  border-radius:8px; padding:12px 16px; color:#f6e05e; }
    .alert-info { background:#002d40; border:1px solid #2b6cb0;
                  border-radius:8px; padding:12px 16px; color:#90cdf4; }
    .alert-success { background:#002d1a; border:1px solid #276749;
                     border-radius:8px; padding:12px 16px; color:#68d391; }

    /* Divider */
    hr { border-color: #2d3748 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Session state defaults
# ─────────────────────────────────────────────
for key in ["df", "df_clean", "date_col", "sales_col",
            "category_col", "forecast_df", "model_used"]:
    if key not in st.session_state:
        st.session_state[key] = None


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Sales Forecast")
    st.markdown("---")

    # Upload
    st.markdown("### 📂 Upload Dataset")
    uploaded = st.file_uploader(
        "CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Upload any sales dataset. The system auto-detects columns."
    )

    st.markdown("---")
    st.markdown("### ⚙️ Forecast Settings")

    model_choice = st.selectbox(
        "Forecasting Model",
        ["Prophet (Recommended)", "ARIMA"],
        help="Prophet handles seasonality better. ARIMA is a classic statistical model."
    )

    forecast_horizon = st.slider(
        "Forecast Horizon (days)",
        min_value=7, max_value=365, value=90, step=7
    )

    freq_map = {
        "Daily": "D", "Weekly": "W", "Monthly": "MS", "Quarterly": "QS"
    }
    freq_label = st.selectbox("Data Frequency", list(freq_map.keys()), index=0)
    freq = freq_map[freq_label]

    st.markdown("---")
    st.markdown("### 🔧 Column Override")
    st.caption("Auto-detected below. Override if needed.")

    col_override_date = st.text_input("Date Column (override)", placeholder="auto-detected")
    col_override_sales = st.text_input("Sales Column (override)", placeholder="auto-detected")
    col_override_cat = st.text_input("Category Column (override)", placeholder="auto-detected")

    st.markdown("---")
    run_btn = st.button("🚀 Run Forecast", type="primary", use_container_width=True)

    st.markdown("---")
    st.caption("🎓 Mini Project · Data Science & Analytics")


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 30px 0 10px 0;'>
    <h1 style='font-size:2.8rem; font-weight:800;
               background: linear-gradient(90deg, #63b3ed, #9f7aea);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
        📊 Sales Forecasting Dashboard
    </h1>
    <p style='color:#718096; font-size:1.05rem; margin-top:-8px;'>
        Upload any sales dataset · Auto-detect columns · Predict the future
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# ─────────────────────────────────────────────
# STEP 1 – FILE UPLOAD & COLUMN DETECTION
# ─────────────────────────────────────────────
if uploaded:
    with st.spinner("Reading file…"):
        df, err = load_file(uploaded)

    if err:
        st.markdown(f'<div class="alert-warn">⚠️ {err}</div>', unsafe_allow_html=True)
        st.stop()

    st.session_state.df = df

    # Auto-detect columns
    detected = detect_columns(df)
    date_col   = col_override_date  or detected["date"]
    sales_col  = col_override_sales or detected["sales"]
    cat_col    = col_override_cat   or detected["category"]

    st.session_state.date_col     = date_col
    st.session_state.sales_col    = sales_col
    st.session_state.category_col = cat_col

    # ── Dataset Overview ──────────────────────────────────────
    st.markdown('<div class="section-header">🗂️ Dataset Overview</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{df.shape[0]:,}</div><div class="metric-label">Total Rows</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{df.shape[1]}</div><div class="metric-label">Columns</div></div>', unsafe_allow_html=True)
    with c3:
        missing_pct = round(df.isnull().mean().mean() * 100, 1)
        st.markdown(f'<div class="metric-card"><div class="metric-value">{missing_pct}%</div><div class="metric-label">Missing Values</div></div>', unsafe_allow_html=True)
    with c4:
        mem = df.memory_usage(deep=True).sum() / 1024
        st.markdown(f'<div class="metric-card"><div class="metric-value">{mem:.0f} KB</div><div class="metric-label">Memory Usage</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Column tags
    st.markdown("**All Detected Columns:**")
    tags = ""
    for col in df.columns:
        dtype = str(df[col].dtype)
        tags += f'<span class="tag">🏷️ {col} <i>({dtype})</i></span>'
    st.markdown(tags, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Detected column assignments
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        icon = "✅" if date_col else "❌"
        val  = date_col or "NOT FOUND"
        st.markdown(f'<div class="alert-info">{icon} <b>Date Column:</b> {val}</div>', unsafe_allow_html=True)
    with col_b:
        icon = "✅" if sales_col else "❌"
        val  = sales_col or "NOT FOUND"
        st.markdown(f'<div class="alert-info">{icon} <b>Sales Column:</b> {val}</div>', unsafe_allow_html=True)
    with col_c:
        icon = "✅" if cat_col else "ℹ️"
        val  = cat_col or "None detected"
        st.markdown(f'<div class="alert-info">{icon} <b>Category Column:</b> {val}</div>', unsafe_allow_html=True)

    # Validation errors
    if not date_col:
        st.markdown('<div class="alert-warn">⚠️ No date/time column detected. Please enter the column name in the sidebar override.</div>', unsafe_allow_html=True)
        st.stop()

    if not sales_col:
        st.markdown('<div class="alert-warn">⚠️ No sales/revenue column detected. Please enter the column name in the sidebar override.</div>', unsafe_allow_html=True)
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        manual = st.selectbox("Select Sales Column Manually:", numeric_cols)
        if manual:
            st.session_state.sales_col = manual
            sales_col = manual
        else:
            st.stop()

    # Data preview
    with st.expander("📋 Raw Data Preview (first 100 rows)"):
        st.dataframe(df.head(100), use_container_width=True)

    with st.expander("📊 Column Statistics"):
        st.dataframe(df.describe(include="all").T, use_container_width=True)

    # ── Data Cleaning ─────────────────────────────────────────
    st.markdown('<div class="section-header">🧹 Data Cleaning & Preprocessing</div>', unsafe_allow_html=True)

    with st.spinner("Cleaning data…"):
        df_clean, cleaning_log = clean_data(df, date_col, sales_col, freq)

    st.session_state.df_clean = df_clean

    for msg in cleaning_log:
        icon = "✅" if msg.startswith("✅") else ("⚠️" if msg.startswith("⚠️") else "ℹ️")
        css  = "alert-success" if "✅" in msg else ("alert-warn" if "⚠️" in msg else "alert-info")
        st.markdown(f'<div class="{css}">{msg}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Historical Charts ─────────────────────────────────────
    st.markdown('<div class="section-header">📉 Historical Sales Analysis</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📈 Trend", "🗂️ By Category", "🔥 Correlation"])

    with tab1:
        fig_hist = plot_historical(df_clean, date_col, sales_col)
        st.plotly_chart(fig_hist, use_container_width=True)

    with tab2:
        if cat_col and cat_col in df_clean.columns:
            top_cats = df_clean[cat_col].value_counts().head(10).index.tolist()
            df_cat   = df_clean[df_clean[cat_col].isin(top_cats)]
            fig_cat  = px.line(
                df_cat.groupby([date_col, cat_col])[sales_col].sum().reset_index(),
                x=date_col, y=sales_col, color=cat_col,
                title="Sales by Category / Product",
                template="plotly_dark"
            )
            fig_cat.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#0f1117")
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.markdown('<div class="alert-info">ℹ️ No category column found for segmented view.</div>', unsafe_allow_html=True)

    with tab3:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if len(numeric_cols) >= 2:
            fig_corr = plot_correlation_heatmap(df[numeric_cols])
            st.plotly_chart(fig_corr, use_container_width=True)
        else:
            st.info("Not enough numeric columns for correlation analysis.")


# ─────────────────────────────────────────────
# STEP 2 – RUN FORECAST
# ─────────────────────────────────────────────
if run_btn and st.session_state.df_clean is not None:
    df_clean  = st.session_state.df_clean
    date_col  = st.session_state.date_col
    sales_col = st.session_state.sales_col

    st.markdown("---")
    st.markdown('<div class="section-header">🤖 Forecasting Engine</div>', unsafe_allow_html=True)

    model_name = "Prophet" if "Prophet" in model_choice else "ARIMA"
    st.markdown(f'<div class="alert-info">🔄 Running <b>{model_name}</b> model for <b>{forecast_horizon} days</b> ahead…</div>', unsafe_allow_html=True)

    with st.spinner(f"Training {model_name} model…"):
        try:
            if model_name == "Prophet":
                forecast_df, model_obj, error = run_prophet(df_clean, date_col, sales_col, forecast_horizon, freq)
            else:
                forecast_df, model_obj, error = run_arima(df_clean, date_col, sales_col, forecast_horizon, freq)
        except Exception as e:
            error = str(e)
            forecast_df = None
            model_obj   = None

    if error:
        st.markdown(f'<div class="alert-warn">⚠️ Forecast error: {error}</div>', unsafe_allow_html=True)
    else:
        st.session_state.forecast_df = forecast_df
        st.session_state.model_used  = model_name
        st.markdown(f'<div class="alert-success">✅ {model_name} model trained successfully!</div>', unsafe_allow_html=True)

        # ── Forecast KPIs ───────────────────────────────────────
        st.markdown('<div class="section-header">📌 Forecast Summary</div>', unsafe_allow_html=True)
        metrics = summary_metrics(df_clean, forecast_df, sales_col)

        k1, k2, k3, k4 = st.columns(4)
        cards = [
            (k1, metrics["avg_historical"], "Avg Historical Sales", "📊"),
            (k2, metrics["avg_forecast"],   "Avg Forecasted Sales", "🔮"),
            (k3, metrics["growth_pct"],      "Expected Growth %",   "📈"),
            (k4, metrics["peak_forecast"],   "Peak Forecasted Day",  "🏆"),
        ]
        for col, val, label, icon in cards:
            with col:
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div style="font-size:1.8rem">{icon}</div>'
                    f'<div class="metric-value">{val}</div>'
                    f'<div class="metric-label">{label}</div>'
                    f'</div>', unsafe_allow_html=True
                )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Forecast Charts ─────────────────────────────────────
        st.markdown('<div class="section-header">📈 Forecast Visualization</div>', unsafe_allow_html=True)

        ftab1, ftab2, ftab3 = st.tabs(["🔮 Forecast", "🌊 Seasonality", "📦 Data Table"])

        with ftab1:
            fig_fc = plot_forecast(df_clean, forecast_df, date_col, sales_col, model_name)
            st.plotly_chart(fig_fc, use_container_width=True)

        with ftab2:
            if model_name == "Prophet" and model_obj is not None:
                fig_comp = plot_components(model_obj, forecast_df)
                st.plotly_chart(fig_comp, use_container_width=True)
            else:
                fig_seas = plot_seasonality(df_clean, date_col, sales_col)
                st.plotly_chart(fig_seas, use_container_width=True)

        with ftab3:
            show_df = forecast_df.copy()
            show_df.columns = [c.title().replace("_", " ") for c in show_df.columns]
            st.dataframe(show_df, use_container_width=True)

            csv_bytes = forecast_df.to_csv(index=False).encode()
            st.download_button(
                "⬇️ Download Forecast CSV",
                csv_bytes,
                file_name="sales_forecast.csv",
                mime="text/csv"
            )

elif run_btn and st.session_state.df_clean is None:
    st.markdown('<div class="alert-warn">⚠️ Please upload a dataset first.</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LANDING STATE
# ─────────────────────────────────────────────
if not uploaded:
    st.markdown("""
    <div style='text-align:center; padding: 60px 20px;'>
        <div style='font-size:5rem; margin-bottom:20px;'>📂</div>
        <h2 style='color:#63b3ed;'>Upload Your Sales Dataset to Begin</h2>
        <p style='color:#718096; max-width:600px; margin:0 auto;'>
            Supports <b>CSV</b> and <b>Excel</b> files. The system will automatically detect
            date, sales, and category columns, clean the data, and generate a forecast.
        </p>
        <br>
        <div style='display:flex; justify-content:center; gap:20px; flex-wrap:wrap;'>
            <div style='background:#1e2538; border:1px solid #2d3748; border-radius:12px; padding:20px; width:180px;'>
                <div style='font-size:2rem;'>🔍</div>
                <b style='color:#e2e8f0;'>Auto-detect</b>
                <p style='color:#718096; font-size:0.85rem;'>Columns &amp; types</p>
            </div>
            <div style='background:#1e2538; border:1px solid #2d3748; border-radius:12px; padding:20px; width:180px;'>
                <div style='font-size:2rem;'>🧹</div>
                <b style='color:#e2e8f0;'>Clean Data</b>
                <p style='color:#718096; font-size:0.85rem;'>Handle missing &amp; outliers</p>
            </div>
            <div style='background:#1e2538; border:1px solid #2d3748; border-radius:12px; padding:20px; width:180px;'>
                <div style='font-size:2rem;'>🤖</div>
                <b style='color:#e2e8f0;'>Prophet / ARIMA</b>
                <p style='color:#718096; font-size:0.85rem;'>Forecast future sales</p>
            </div>
            <div style='background:#1e2538; border:1px solid #2d3748; border-radius:12px; padding:20px; width:180px;'>
                <div style='font-size:2rem;'>📊</div>
                <b style='color:#e2e8f0;'>Visualize</b>
                <p style='color:#718096; font-size:0.85rem;'>Interactive charts</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
