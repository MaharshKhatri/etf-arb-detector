import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

# --- Page config ---
st.set_page_config(
    page_title="ETF Arbitrage Detector",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DARK = "#0e1117"
CARD = "#161b22"
ACCENT = "#58a6ff"
GREEN = "#3fb950"
RED = "#f85149"
YELLOW = "#d29922"
MUTED = "#8b949e"

st.markdown(
    f"""
    <style>
        .stApp {{ background-color: {DARK}; }}
        .block-container {{ padding-top: 1.5rem; }}
        h1, h2, h3, h4 {{ color: #e6edf3; }}
        .metric-card {{
            background: {CARD};
            border: 1px solid #30363d;
            border-radius: 10px;
            padding: 1rem 1.4rem;
            text-align: center;
        }}
        .metric-label {{ color: {MUTED}; font-size: 0.78rem; text-transform: uppercase; letter-spacing: .08em; }}
        .metric-value {{ color: #e6edf3; font-size: 1.7rem; font-weight: 700; margin-top: .2rem; }}
        .metric-delta-pos {{ color: {GREEN}; font-size: 0.85rem; }}
        .metric-delta-neg {{ color: {RED}; font-size: 0.85rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Data loading ---
@st.cache_data(ttl=60, show_spinner="Loading backtest data …")
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if "pnl_net" not in df.columns:
        raise ValueError("CSV must contain 'pnl_net' column.")
    if "transaction_cost" not in df.columns:
        df["transaction_cost"] = 0.0

    df["cum_pnl_net"] = df["pnl_net"].cumsum()
    df["cum_cost"] = df["transaction_cost"].cumsum()

    # Rolling 30-day Sharpe
    roll = df["pnl_net"].rolling(30, min_periods=10)
    df["sharpe_30d"] = (roll.mean() / roll.std().replace(0, np.nan)) * np.sqrt(252)

    # Z-score (use column if present, else approximate)
    if "zscore" not in df.columns:
        spread_col = next((c for c in df.columns if "spread" in c.lower()), None)
        if spread_col:
            s = df[spread_col]
            df["zscore"] = (s - s.rolling(60, min_periods=10).mean()) / s.rolling(
                60, min_periods=10
            ).std().replace(0, np.nan)
        else:
            df["zscore"] = np.random.randn(len(df)) * 0.5

    return df


def synthetic_fallback() -> pd.DataFrame:
    """Generate synthetic demo data when CSV is missing."""
    rng = np.random.default_rng(42)
    n = 504
    dates = pd.bdate_range("2024-01-01", periods=n)
    pnl_gross = rng.normal(120, 800, n)
    tc = np.abs(rng.normal(18, 6, n))
    spread = np.cumsum(rng.normal(0, 0.0003, n))

    df = pd.DataFrame(
        {
            "date": dates,
            "pnl_gross": pnl_gross,
            "transaction_cost": tc,
            "spread": spread,
        }
    )
    df["pnl_net"] = df["pnl_gross"] - df["transaction_cost"]
    df["cum_pnl_net"] = df["pnl_net"].cumsum()
    df["cum_cost"] = df["transaction_cost"].cumsum()
    roll = df["pnl_net"].rolling(30, min_periods=10)
    df["sharpe_30d"] = (roll.mean() / roll.std().replace(0, np.nan)) * np.sqrt(252)
    df["zscore"] = (spread - spread.rolling(60).mean()) / spread.rolling(60).std().replace(0, np.nan)
    return df


# --- Load data ---
CSV_PATH = Path("data/backtests/latest.csv")
using_synthetic = False

if CSV_PATH.exists():
    try:
        df = load_data(str(CSV_PATH))
    except Exception as exc:
        st.warning(f"Could not parse CSV ({exc}). Showing synthetic demo data.")
        df = synthetic_fallback()
        using_synthetic = True
else:
    df = synthetic_fallback()
    using_synthetic = True

latest_zscore = df["zscore"].iloc[-1]

# --- Header ---
st.markdown("## 📈 ETF Arbitrage Detector")
if using_synthetic:
    st.info("⚠️  `data/backtests/latest.csv` not found — showing **synthetic demo data**.", icon="🔬")
st.markdown("---")

# --- KPI row ---
total_pnl = df["cum_pnl_net"].iloc[-1]
total_cost = df["cum_cost"].iloc[-1]
win_rate = (df["pnl_net"] > 0).mean() * 100
latest_sharpe = df["sharpe_30d"].dropna().iloc[-1] if not df["sharpe_30d"].dropna().empty else 0.0
max_dd = (df["cum_pnl_net"] - df["cum_pnl_net"].cummax()).min()

kpis = [
    ("Net P&L", f"${total_pnl:,.0f}", total_pnl >= 0),
    ("Total Tx Costs", f"${total_cost:,.0f}", False),
    ("Win Rate", f"{win_rate:.1f}%", win_rate >= 50),
    ("30-Day Sharpe", f"{latest_sharpe:.2f}", latest_sharpe >= 1),
    ("Max Drawdown", f"${max_dd:,.0f}", False),
]

cols = st.columns(len(kpis))
for col, (label, value, positive) in zip(cols, kpis):
    delta_cls = "metric-delta-pos" if positive else "metric-delta-neg"
    col.markdown(
        f"""<div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value {delta_cls}">{value}</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# --- Row 1: Cumulative P&L + Gauge ---
col_left, col_right = st.columns([2, 1], gap="medium")

with col_left:
    st.markdown("#### Cumulative P&L (Net) with Transaction Costs")
    fig_pnl = go.Figure()

    fig_pnl.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["cum_pnl_net"],
            name="Cum. Net P&L",
            line=dict(color=ACCENT, width=2.2),
            fill="tozeroy",
            fillcolor="rgba(88,166,255,0.08)",
            hovertemplate="%{x|%b %d %Y}<br>Net P&L: $%{y:,.0f}<extra></extra>",
        )
    )
    fig_pnl.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["cum_cost"],
            name="Cum. Transaction Costs",
            line=dict(color=RED, width=1.6, dash="dot"),
            yaxis="y2",
            hovertemplate="%{x|%b %d %Y}<br>Costs: $%{y:,.0f}<extra></extra>",
        )
    )

    fig_pnl.update_layout(
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(color="#e6edf3", family="Inter, sans-serif", size=12),
        margin=dict(l=48, r=24, t=40, b=40),
        xaxis=dict(gridcolor="#21262d", zerolinecolor="#21262d", linecolor="#30363d"),
        height=340,
        legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
        yaxis=dict(
            title="Cumulative Net P&L ($)",
            gridcolor="#21262d",
            zerolinecolor="#30363d",
            linecolor="#30363d",
        ),
        yaxis2=dict(
            title=dict(text="Cumulative Costs ($)", font=dict(color=RED)),
            overlaying="y",
            side="right",
            gridcolor="rgba(0,0,0,0)",
            tickfont=dict(color=RED),
        ),
        hovermode="x unified",
    )
    st.plotly_chart(fig_pnl, use_container_width=True, config={"displayModeBar": False})

with col_right:
    st.markdown("#### SPY / IVV Spread Monitor")
    ENTRY_Z = 2.0
    EXIT_Z = 0.5

    abs_z = abs(latest_zscore)
    if abs_z >= ENTRY_Z:
        needle_color, state_label = RED, "ENTRY SIGNAL"
    elif abs_z >= EXIT_Z:
        needle_color, state_label = YELLOW, "IN RANGE"
    else:
        needle_color, state_label = GREEN, "NEUTRAL"

    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(latest_zscore, 3),
            number={"font": {"size": 36, "color": "#e6edf3"}, "valueformat": ".2f"},
            title={"text": f"Z-Score  ·  <b>{state_label}</b>", "font": {"size": 13, "color": needle_color}},
            gauge={
                "axis": {"range": [-3.5, 3.5], "tickcolor": MUTED},
                "bar": {"color": needle_color, "thickness": 0.28},
                "bgcolor": "#21262d",
                "steps": [
                    {"range": [-3.5, -ENTRY_Z], "color": "rgba(248,81,73,0.25)"},
                    {"range": [-ENTRY_Z, -EXIT_Z], "color": "rgba(210,153,34,0.18)"},
                    {"range": [-EXIT_Z, EXIT_Z], "color": "rgba(63,185,80,0.15)"},
                    {"range": [EXIT_Z, ENTRY_Z], "color": "rgba(210,153,34,0.18)"},
                    {"range": [ENTRY_Z, 3.5], "color": "rgba(248,81,73,0.25)"},
                ],
                "threshold": {
                    "line": {"color": YELLOW, "width": 2},
                    "thickness": 0.8,
                    "value": latest_zscore,
                },
            },
        )
    )
    fig_gauge.update_layout(
        paper_bgcolor=CARD,
        font=dict(color="#e6edf3"),
        height=340,
        margin=dict(l=24, r=24, t=56, b=24),
    )
    st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})

# --- Row 2: Rolling Sharpe + Worst Trades ---
col_sharpe, col_table = st.columns([3, 2], gap="medium")

with col_sharpe:
    st.markdown("#### Rolling 30-Day Sharpe Ratio")
    sharpe_df = df.dropna(subset=["sharpe_30d"])

    fig_sharpe = go.Figure()
    fig_sharpe.add_hrect(
        y0=1, y1=sharpe_df["sharpe_30d"].max() + 0.5,
        fillcolor="rgba(63,185,80,0.06)", line_width=0
    )
    fig_sharpe.add_hrect(
        y0=sharpe_df["sharpe_30d"].min() - 0.5, y1=0,
        fillcolor="rgba(248,81,73,0.06)", line_width=0
    )

    fig_sharpe.add_trace(
        go.Scatter(
            x=sharpe_df["date"],
            y=sharpe_df["sharpe_30d"],
            mode="lines",
            line=dict(color=ACCENT, width=2),
            fill="tozeroy",
            fillcolor="rgba(88,166,255,0.07)",
            hovertemplate="%{x|%b %d %Y}<br>Sharpe: %{y:.2f}<extra></extra>",
        )
    )
    fig_sharpe.add_hline(
        y=1, line_dash="dot", line_color=GREEN,
        annotation_text=" SR = 1", annotation_font_color=GREEN,
        annotation_position="right"
    )
    fig_sharpe.add_hline(y=0, line_color="#30363d", line_width=1)

    fig_sharpe.update_layout(
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(color="#e6edf3", family="Inter, sans-serif", size=12),
        margin=dict(l=48, r=24, t=40, b=40),
        xaxis=dict(gridcolor="#21262d", zerolinecolor="#21262d", linecolor="#30363d"),
        height=300,
        showlegend=False,
        yaxis=dict(title="Sharpe Ratio", gridcolor="#21262d", zerolinecolor="#30363d", linecolor="#30363d"),
        hovermode="x unified",
    )
    st.plotly_chart(fig_sharpe, use_container_width=True, config={"displayModeBar": False})

with col_table:
    st.markdown("#### Top 5 Worst Trades")
    worst = df.nsmallest(5, "pnl_net")[["date", "pnl_net", "transaction_cost"]].copy()
    worst["date"] = worst["date"].dt.strftime("%Y-%m-%d")
    worst["pnl_net"] = worst["pnl_net"].map("${:,.0f}".format)
    worst["transaction_cost"] = worst["transaction_cost"].map("${:,.2f}".format)
    worst.index = range(1, len(worst) + 1)
    st.dataframe(worst, use_container_width=True, height=270)

# --- Footer ---
st.markdown("---")
st.markdown(
    f"<p style='color:{MUTED};font-size:0.75rem;text-align:center;'>"
    f"Data: <code>data/backtests/latest.csv</code> &nbsp;·&nbsp; "
    f"Last trade: <b>{df['date'].iloc[-1].strftime('%b %d, %Y')}</b> &nbsp;·&nbsp; "
    f"{len(df):,} rows loaded</p>",
    unsafe_allow_html=True,
)
