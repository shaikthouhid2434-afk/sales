"""
utils/viz.py
All Plotly chart builders for the dashboard.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ── Shared theme ──────────────────────────────────────────────
DARK_BG    = "#0f1117"
CARD_BG    = "#1e2538"
GRID_COLOR = "#2d3748"
BLUE       = "#63b3ed"
PURPLE     = "#9f7aea"
GREEN      = "#68d391"
ORANGE     = "#f6ad55"
RED        = "#fc8181"

LAYOUT_DEFAULTS = dict(
    paper_bgcolor=DARK_BG,
    plot_bgcolor=DARK_BG,
    font=dict(color="#e2e8f0", family="Inter, sans-serif"),
    xaxis=dict(gridcolor=GRID_COLOR, showgrid=True),
    yaxis=dict(gridcolor=GRID_COLOR, showgrid=True),
    hovermode="x unified",
    margin=dict(l=50, r=30, t=50, b=50),
)


def _apply_dark(fig: go.Figure) -> go.Figure:
    fig.update_layout(**LAYOUT_DEFAULTS)
    return fig


# ── Historical trend ──────────────────────────────────────────
def plot_historical(df: pd.DataFrame, date_col: str, sales_col: str) -> go.Figure:
    fig = go.Figure()

    # Area fill
    fig.add_trace(go.Scatter(
        x=df[date_col], y=df[sales_col],
        name="Actual Sales",
        line=dict(color=BLUE, width=2),
        fill="tozeroy",
        fillcolor="rgba(99,179,237,0.12)",
        hovertemplate="%{y:,.0f}<extra>Actual</extra>",
    ))

    # Rolling average
    window = max(7, len(df) // 20)
    rolling = df[sales_col].rolling(window=window, center=True).mean()
    fig.add_trace(go.Scatter(
        x=df[date_col], y=rolling,
        name=f"{window}-period MA",
        line=dict(color=ORANGE, width=2, dash="dash"),
        hovertemplate="%{y:,.0f}<extra>Moving Avg</extra>",
    ))

    fig.update_layout(
        title="📈 Historical Sales Trend",
        xaxis_title="Date",
        yaxis_title=sales_col.replace("_", " ").title(),
        **LAYOUT_DEFAULTS
    )
    return fig


# ── Forecast chart ────────────────────────────────────────────
def plot_forecast(
    df_hist: pd.DataFrame,
    forecast_df: pd.DataFrame,
    date_col: str,
    sales_col: str,
    model_name: str
) -> go.Figure:
    fig = go.Figure()

    # Confidence interval band
    future = forecast_df[forecast_df[date_col] > df_hist[date_col].max()]
    if "lower_bound" in future.columns and "upper_bound" in future.columns:
        fig.add_trace(go.Scatter(
            x=pd.concat([future[date_col], future[date_col][::-1]]),
            y=pd.concat([future["upper_bound"], future["lower_bound"][::-1]]),
            fill="toself",
            fillcolor="rgba(159,122,234,0.15)",
            line=dict(color="rgba(0,0,0,0)"),
            name="80% Confidence Interval",
            hoverinfo="skip",
        ))

    # Historical actual
    fig.add_trace(go.Scatter(
        x=df_hist[date_col], y=df_hist[sales_col],
        name="Historical",
        line=dict(color=BLUE, width=2),
        hovertemplate="%{y:,.0f}<extra>Actual</extra>",
    ))

    # Forecast line
    if "forecast" in forecast_df.columns:
        fig.add_trace(go.Scatter(
            x=future[date_col], y=future["forecast"],
            name=f"{model_name} Forecast",
            line=dict(color=PURPLE, width=2.5, dash="dot"),
            hovertemplate="%{y:,.0f}<extra>Forecast</extra>",
        ))

    # Vertical separator
    split_date = df_hist[date_col].max()
    fig.add_vline(
        x=split_date, line_dash="dash", line_color=ORANGE,
        annotation_text="Forecast Start",
        annotation_position="top right",
        annotation_font_color=ORANGE,
    )

    fig.update_layout(
        title=f"🔮 {model_name} Sales Forecast",
        xaxis_title="Date",
        yaxis_title=sales_col.replace("_", " ").title(),
        legend=dict(orientation="h", y=-0.15),
        **LAYOUT_DEFAULTS
    )
    return fig


# ── Seasonality chart ─────────────────────────────────────────
def plot_seasonality(df: pd.DataFrame, date_col: str, sales_col: str) -> go.Figure:
    df = df.copy()
    df["month"]      = pd.to_datetime(df[date_col]).dt.month_name()
    df["dayofweek"]  = pd.to_datetime(df[date_col]).dt.day_name()
    df["quarter"]    = pd.to_datetime(df[date_col]).dt.to_period("Q").astype(str)

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["Monthly Seasonality", "Day-of-Week Pattern", "Quarterly Trend"]
    )

    # Monthly
    month_order = ["January","February","March","April","May","June",
                   "July","August","September","October","November","December"]
    monthly = df.groupby("month")[sales_col].mean().reindex(month_order).reset_index()
    fig.add_trace(go.Bar(
        x=monthly["month"], y=monthly[sales_col],
        marker_color=BLUE, name="Monthly", showlegend=False
    ), row=1, col=1)

    # Day of week
    dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    daily = df.groupby("dayofweek")[sales_col].mean().reindex(dow_order).reset_index()
    fig.add_trace(go.Bar(
        x=daily["dayofweek"], y=daily[sales_col],
        marker_color=PURPLE, name="Day of Week", showlegend=False
    ), row=1, col=2)

    # Quarterly
    quarterly = df.groupby("quarter")[sales_col].sum().reset_index()
    fig.add_trace(go.Scatter(
        x=quarterly["quarter"], y=quarterly[sales_col],
        mode="lines+markers",
        line=dict(color=GREEN, width=2),
        marker=dict(size=7),
        name="Quarterly", showlegend=False
    ), row=1, col=3)

    fig.update_layout(
        title="🌊 Seasonal Patterns",
        **LAYOUT_DEFAULTS
    )
    fig.update_annotations(font_color="#a0aec0")
    return fig


# ── Prophet components ────────────────────────────────────────
def plot_components(model, forecast_df: pd.DataFrame) -> go.Figure:
    """Plot Prophet trend + weekly + yearly seasonality."""
    cols = forecast_df.columns.tolist()
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=["Trend", "Weekly Seasonality", "Yearly Seasonality"]
    )

    # Trend
    fig.add_trace(go.Scatter(
        x=forecast_df["ds"], y=forecast_df["trend"],
        line=dict(color=BLUE, width=2), name="Trend"
    ), row=1, col=1)

    # Weekly
    if "weekly" in cols:
        fig.add_trace(go.Scatter(
            x=forecast_df["ds"], y=forecast_df["weekly"],
            line=dict(color=PURPLE, width=2), name="Weekly"
        ), row=2, col=1)

    # Yearly
    if "yearly" in cols:
        fig.add_trace(go.Scatter(
            x=forecast_df["ds"], y=forecast_df["yearly"],
            line=dict(color=GREEN, width=2), name="Yearly"
        ), row=3, col=1)

    fig.update_layout(
        height=650,
        title="🌊 Prophet Forecast Components",
        showlegend=False,
        **LAYOUT_DEFAULTS
    )
    return fig


# ── Correlation heatmap ───────────────────────────────────────
def plot_correlation_heatmap(df_numeric: pd.DataFrame) -> go.Figure:
    corr = df_numeric.corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.index,
        colorscale="RdBu",
        zmin=-1, zmax=1,
        text=corr.round(2).values,
        texttemplate="%{text}",
        hovertemplate="Corr(%{x}, %{y}) = %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(
        title="🔥 Feature Correlation Matrix",
        **LAYOUT_DEFAULTS
    )
    return fig


# ── Summary KPI metrics ───────────────────────────────────────
def summary_metrics(
    df_hist: pd.DataFrame,
    forecast_df: pd.DataFrame,
    sales_col: str
) -> dict:
    avg_hist = df_hist[sales_col].mean()

    # Future forecast only
    if "ds" in forecast_df.columns:
        date_c = "ds"
    else:
        date_c = [c for c in forecast_df.columns if "date" in c.lower() or "ds" in c.lower()]
        date_c = date_c[0] if date_c else forecast_df.columns[0]

    future = forecast_df[forecast_df[date_c] > df_hist.iloc[:, 0].max()]
    fc_col = "forecast" if "forecast" in future.columns else future.select_dtypes("number").columns[0]
    avg_fc = future[fc_col].mean() if not future.empty else avg_hist

    growth = ((avg_fc - avg_hist) / (avg_hist + 1e-9)) * 100
    peak   = future[fc_col].max() if not future.empty else 0

    return {
        "avg_historical": f"{avg_hist:,.0f}",
        "avg_forecast":   f"{avg_fc:,.0f}",
        "growth_pct":     f"{growth:+.1f}%",
        "peak_forecast":  f"{peak:,.0f}",
    }
