"""
Stock Analyzer — Streamlit web app
Built on top of your analytics: log returns, annual vol, Sharpe, max drawdown,
VaR/CVaR, and SMAs. Swapped matplotlib for Plotly so charts are interactive in
the browser. Cached so you stay well under free-tier API limits.

Run locally:
    pip install streamlit yfinance plotly pandas numpy requests
    streamlit run app.py

Deploy free on Streamlit Community Cloud: https://streamlit.io/cloud
"""

import os
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go


# ────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ────────────────────────────────────────────────────────────────────────────
# DATA LAYER — cached so refreshes don't blow through API quotas
# ────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)  # 1 hour cache for historical
def fetch_history(ticker: str, period: str) -> pd.DataFrame:
    """Historical OHLCV via yfinance. Free, unofficial — fine as a fallback."""
    df = yf.download(ticker, period=period, progress=False, auto_adjust=False)
    if df.empty:
        return pd.DataFrame()
    # yfinance sometimes returns a MultiIndex; flatten it
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


@st.cache_data(ttl=60, show_spinner=False)  # 1 min cache for live quotes
def fetch_quote_finnhub(ticker: str, api_key: str):
    """Live (~20 min delayed on free tier) quote from Finnhub."""
    try:
        r = requests.get(
            "https://finnhub.io/api/v1/quote",
            params={"symbol": ticker, "token": api_key},
            timeout=5,
        )
        r.raise_for_status()
        data = r.json()
        if not data or data.get("c", 0) == 0:
            return None
        return {
            "current": data["c"],
            "change": data["d"],
            "change_pct": data["dp"],
            "high": data["h"],
            "low": data["l"],
            "open": data["o"],
            "prev_close": data["pc"],
        }
    except Exception:
        return None


@st.cache_data(ttl=86400, show_spinner=False)  # 1 day cache for profile
def fetch_profile_finnhub(ticker: str, api_key: str):
    try:
        r = requests.get(
            "https://finnhub.io/api/v1/stock/profile2",
            params={"symbol": ticker, "token": api_key},
            timeout=5,
        )
        r.raise_for_status()
        return r.json() or None
    except Exception:
        return None


# ────────────────────────────────────────────────────────────────────────────
# ANALYTICS LAYER — your math, modularized
# ────────────────────────────────────────────────────────────────────────────
RF_ANNUAL = 0.05
TRADING_DAYS = 252


def compute_metrics(close: pd.Series) -> dict:
    log_ret = np.log(close / close.shift(1)).dropna()
    rf_daily = RF_ANNUAL / TRADING_DAYS

    cumulative = np.exp(log_ret.cumsum())
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak

    var_5 = log_ret.quantile(0.05)
    cvar_5 = log_ret[log_ret <= var_5].mean()
    sharpe = (log_ret.mean() - rf_daily) / log_ret.std() * np.sqrt(TRADING_DAYS)

    return {
        "log_returns": log_ret,
        "drawdown": drawdown,
        "annual_vol": log_ret.std() * np.sqrt(TRADING_DAYS),
        "daily_vol": log_ret.std(),
        "sharpe": sharpe,
        "max_dd": drawdown.min(),
        "var_5": var_5,
        "cvar_5": cvar_5,
        "total_return": (close.iloc[-1] / close.iloc[0]) - 1,
        "current_price": close.iloc[-1],
    }


def compute_smas(close: pd.Series) -> dict:
    return {
        "SMA10": close.rolling(10).mean(),
        "SMA20": close.rolling(20).mean(),
        "SMA50": close.rolling(50).mean(),
        "SMA100": close.rolling(100).mean(),
    }


# ────────────────────────────────────────────────────────────────────────────
# CHARTS — Plotly so users can zoom, pan, and hover
# ────────────────────────────────────────────────────────────────────────────
TEMPLATE = "plotly_dark"  # try "plotly_white" if you prefer light mode


def chart_price_sma(close, smas, ticker):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=close.index, y=close.values, name="Price",
        line=dict(color="#4A9EFF", width=2.2),
    ))
    colors = {"SMA10": "#66D9A6", "SMA20": "#FFB347",
              "SMA50": "#FF6B6B", "SMA100": "#B8B8B8"}
    for name, series in smas.items():
        fig.add_trace(go.Scatter(
            x=series.index, y=series.values, name=name,
            line=dict(color=colors[name], width=1.2, dash="dash"),
        ))
    fig.update_layout(
        title=f"{ticker} — Price with Moving Averages",
        xaxis_title="Date", yaxis_title="Price ($)",
        template=TEMPLATE, height=460, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def chart_drawdown(drawdown, ticker):
    fig = go.Figure(go.Scatter(
        x=drawdown.index, y=drawdown.values * 100,
        fill="tozeroy", line=dict(color="#FF6B6B"),
        fillcolor="rgba(255,107,107,0.25)", name="Drawdown",
    ))
    fig.update_layout(
        title=f"{ticker} — Drawdown (Underwater Curve)",
        xaxis_title="Date", yaxis_title="Drawdown (%)",
        template=TEMPLATE, height=350,
        yaxis_tickformat=".1f", showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def chart_returns_hist(log_ret, var_5, cvar_5, ticker):
    fig = go.Figure(go.Histogram(
        x=log_ret * 100, nbinsx=60,
        marker_color="#4A9EFF",
        marker_line_color="rgba(255,255,255,0.3)",
        marker_line_width=0.5,
    ))
    fig.add_vline(x=var_5 * 100, line_dash="dash", line_color="#FFB347",
                  annotation_text=f"VaR 5%: {var_5:.2%}",
                  annotation_position="top right")
    fig.add_vline(x=cvar_5 * 100, line_dash="dash", line_color="#FF6B6B",
                  annotation_text=f"CVaR 5%: {cvar_5:.2%}",
                  annotation_position="top left")
    fig.update_layout(
        title=f"{ticker} — Daily Log Returns Distribution",
        xaxis_title="Daily Log Return (%)", yaxis_title="Frequency",
        template=TEMPLATE, height=400, showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


# ────────────────────────────────────────────────────────────────────────────
# UI
# ────────────────────────────────────────────────────────────────────────────
st.title("📈 Stock Analyzer")
st.caption("Risk metrics, technical signals, and interactive charts. "
           "Educational use — not investment advice.")

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Ticker Symbol", value="AAPL").strip().upper()
    period = st.selectbox(
        "History Period",
        options=["3mo", "6mo", "1y", "2y", "5y", "10y", "max"],
        index=2,
    )

    st.divider()
    st.subheader("Live Quote (optional)")
    use_finnhub = st.toggle("Enable Finnhub live quote", value=False,
                            help="Free key from finnhub.io — 60 calls/min")
    finnhub_key = ""
    if use_finnhub:
        # Tip for production: pull from st.secrets, not user input
        finnhub_key = st.text_input(
            "Finnhub API Key", type="password",
            value=st.secrets.get("FINNHUB_API_KEY", "") if hasattr(st, "secrets") else "",
        )

    st.divider()
    st.caption("Data: yfinance (historical) • Finnhub (live)")

if not ticker:
    st.info("👈 Enter a ticker in the sidebar to begin.")
    st.stop()

# Fetch historical
with st.spinner(f"Loading {ticker}…"):
    df = fetch_history(ticker, period)

if df.empty:
    st.error(f"No data for '{ticker}'. Double-check the symbol.")
    st.stop()

close = df["Close"].dropna()
metrics = compute_metrics(close)
smas = compute_smas(close)

# Optional live data
quote, profile = None, None
if use_finnhub and finnhub_key:
    quote = fetch_quote_finnhub(ticker, finnhub_key)
    profile = fetch_profile_finnhub(ticker, finnhub_key)

# Company name header
display_name = f"{ticker} — {profile['name']}" if profile and profile.get("name") else ticker
st.subheader(display_name)

# Top metric row
c1, c2, c3, c4 = st.columns(4)
if quote:
    c1.metric("Live Price", f"${quote['current']:.2f}",
              f"{quote['change']:+.2f} ({quote['change_pct']:+.2f}%)")
else:
    c1.metric("Latest Close", f"${metrics['current_price']:.2f}",
              f"{metrics['total_return']:+.2%} period")
c2.metric("Annual Volatility", f"{metrics['annual_vol']:.2%}")
c3.metric("Sharpe Ratio", f"{metrics['sharpe']:.2f}")
trend = "🟢 Bullish" if smas["SMA20"].iloc[-1] > smas["SMA50"].iloc[-1] else "🔴 Bearish"
c4.metric("Trend (20v50)", trend)

# Risk row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Max Drawdown", f"{metrics['max_dd']:.2%}")
c2.metric("Daily Vol", f"{metrics['daily_vol']:.2%}")
c3.metric("VaR (95%)", f"{metrics['var_5']:.2%}")
tail_ratio = metrics['cvar_5'] / metrics['var_5'] if metrics['var_5'] != 0 else 0
c4.metric("CVaR (95%)", f"{metrics['cvar_5']:.2%}", f"{tail_ratio:.2f}× tail")

st.divider()

# Charts in tabs (cleaner than stacking three full-width plots)
tab1, tab2, tab3 = st.tabs(["📊 Price & MAs", "📉 Drawdown", "📈 Returns Distribution"])
with tab1:
    st.plotly_chart(chart_price_sma(close, smas, ticker), use_container_width=True)
with tab2:
    st.plotly_chart(chart_drawdown(metrics["drawdown"], ticker), use_container_width=True)
with tab3:
    st.plotly_chart(
        chart_returns_hist(metrics["log_returns"], metrics["var_5"],
                           metrics["cvar_5"], ticker),
        use_container_width=True,
    )

# Footer disclaimer — IMPORTANT for any public site giving "analysis"
st.divider()
st.caption(
    "⚠️ **Disclaimer:** This tool provides statistical analysis for educational "
    "purposes only. It is not investment advice. Past performance does not "
    "indicate future results. Consult a licensed advisor before making "
    "investment decisions."
)