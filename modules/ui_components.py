"""Shared Streamlit UI helpers: theming (Dark/Light), metric cards, Plotly styling, cached data loader."""

from __future__ import annotations

from typing import Dict, Optional

import plotly.graph_objects as go
import streamlit as st

import config
from modules.data_collection import has_cached_dataset, load_cached_data, refresh_dataset
from modules.database import init_db
from modules.formatters import GLOSSARY
from modules.preprocessing import (
    build_price_matrix,
    compute_benchmark_returns,
    compute_returns,
    validate_and_clean_benchmark,
    validate_and_clean_stocks,
)

# Palette tokens (refined slate/navy + teal/emerald accents)
DARK_TOKENS = {
    "bg": "#0b1120",
    "surface": "#111a2e",
    "surface_alt": "#16213a",
    "border": "rgba(148, 163, 184, 0.16)",
    "text": "#f1f5f9",
    "muted": "#94a3b8",
    "accent": "#14b8a6",
    "accent_soft": "rgba(20, 184, 166, 0.14)",
    "positive": "#10b981",
    "negative": "#f43f5e",
    "warning": "#f59e0b",
    "plotly_template": "plotly_dark",
    "grid": "rgba(148, 163, 184, 0.12)",
}

LIGHT_TOKENS = {
    "bg": "#f4f7fb",
    "surface": "#ffffff",
    "surface_alt": "#f1f5f9",
    "border": "rgba(15, 23, 42, 0.10)",
    "text": "#0f172a",
    "muted": "#475569",
    "accent": "#0d9488",
    "accent_soft": "rgba(13, 148, 136, 0.10)",
    "positive": "#059669",
    "negative": "#e11d48",
    "warning": "#d97706",
    "plotly_template": "plotly_white",
    "grid": "rgba(15, 23, 42, 0.08)",
}

CHART_COLORS = [
    "#14b8a6", "#3b82f6", "#f59e0b", "#8b5cf6", "#ec4899",
    "#10b981", "#f97316", "#06b6d4", "#eab308", "#6366f1",
]


def get_theme_tokens() -> Dict[str, str]:
    theme = st.session_state.get("theme", "dark")
    return LIGHT_TOKENS if theme == "light" else DARK_TOKENS


def apply_custom_theme() -> None:
    """Inject modern responsive CSS matching the active Dark or Light theme."""
    t = get_theme_tokens()
    code_bg = "rgba(255,255,255,0.08)" if st.session_state.get("theme", "dark") == "dark" else "rgba(15,23,42,0.06)"
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .stApp {{
            background-color: {t['bg']};
            color: {t['text']};
        }}
        .stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
            color: {t['text']};
        }}
        .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {{
            color: {t['muted']} !important;
        }}
        .stApp code {{
            background-color: {code_bg} !important;
            color: {t['accent']} !important;
            padding: 1px 6px;
            border-radius: 5px;
        }}
        [data-testid="stSidebar"] {{
            background-color: {t['surface']} !important;
            border-right: 1px solid {t['border']};
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] div {{
            color: {t['text']};
        }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: {t['muted']} !important;
        }}
        [data-testid="stHeader"] {{
            background-color: transparent;
        }}
        /* Tabs contrast */
        button[data-baseweb="tab"] p, button[data-baseweb="tab"] span {{
            color: {t['muted']} !important;
            font-weight: 600;
        }}
        button[data-baseweb="tab"][aria-selected="true"] p, button[data-baseweb="tab"][aria-selected="true"] span {{
            color: {t['accent']} !important;
        }}
        /* Radio & checkbox labels */
        div[data-testid="stRadio"] label p, div[data-testid="stCheckbox"] label p, div[data-testid="stToggle"] label p {{
            color: {t['text']} !important;
        }}
        .spo-card {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 15px 16px;
            margin-bottom: 10px;
            min-height: 114px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        .spo-card:hover {{
            border-color: {t['accent']};
        }}
        .spo-metric-label {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {t['muted']} !important;
            margin-bottom: 6px;
            line-height: 1.25;
        }}
        .spo-metric-value {{
            font-size: clamp(1.06rem, 1.32vw, 1.40rem);
            font-weight: 700;
            color: {t['text']} !important;
            line-height: 1.15;
            white-space: nowrap;
        }}
        .spo-metric-delta {{
            font-size: 0.78rem;
            font-weight: 500;
            margin-top: 5px;
            line-height: 1.25;
        }}
        .spo-pos {{ color: {t['positive']} !important; }}
        .spo-neg {{ color: {t['negative']} !important; }}
        .spo-warn {{ color: {t['warning']} !important; }}
        .spo-muted {{ color: {t['muted']} !important; }}
        .spo-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            background: {t['accent_soft']};
            color: {t['accent']} !important;
            border: 1px solid {t['accent']}55;
        }}
        .spo-page-header {{
            padding: 4px 0 14px 0;
            border-bottom: 1px solid {t['border']};
            margin-bottom: 18px;
        }}
        .spo-page-title {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {t['text']} !important;
            margin: 0 0 4px 0;
        }}
        .spo-page-sub {{
            font-size: 0.92rem;
            color: {t['muted']} !important;
            margin: 0;
        }}
        .spo-disclaimer {{
            background: {t['surface_alt']};
            border-left: 3px solid {t['accent']};
            border-radius: 8px;
            padding: 10px 14px;
            font-size: 0.78rem;
            color: {t['muted']} !important;
            margin-top: 14px;
        }}
        div[data-testid="stMetric"] {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 12px 14px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge: Optional[str] = None) -> None:
    badge_html = f'<span class="spo-badge">{badge}</span>' if badge else ""
    st.markdown(
        f"""
        <div class="spo-page-header">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
                <h1 class="spo-page-title">{title}</h1>
                {badge_html}
            </div>
            <p class="spo-page-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", delta_kind: str = "neutral", help_key: Optional[str] = None) -> None:
    """Render a crisp styled financial KPI card with optional glossary tooltip."""
    cls = {"pos": "spo-pos", "neg": "spo-neg", "warn": "spo-warn"}.get(delta_kind, "spo-muted")
    tip = GLOSSARY.get(help_key, "") if help_key else ""
    title_attr = f' title="{tip}"' if tip else ""
    info_dot = " ⓘ" if tip else ""
    delta_html = f'<div class="spo-metric-delta {cls}">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="spo-card"{title_attr}>
            <div class="spo-metric-label">{label}{info_dot}</div>
            <div class="spo-metric-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(f'<div class="spo-disclaimer">{config.DISCLAIMER_TEXT}</div>', unsafe_allow_html=True)


def style_plotly_fig(fig: go.Figure, height: int = 400, title: str = "", y_title: str = "", x_title: str = "") -> go.Figure:
    t = get_theme_tokens()
    fig.update_layout(
        template=t["plotly_template"],
        height=height,
        title=dict(text=title, x=0.01, xanchor="left", y=0.97, yanchor="top", font=dict(size=13.5, color=t["text"])) if title else None,
        title_font_color=t["text"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=t["text"], size=11),
        font_color=t["text"],
        margin=dict(l=54, r=28, t=48 if title else 22, b=78),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=t["text"], size=10.5),
        ),
        hovermode="x unified",
        coloraxis_colorbar=dict(tickfont=dict(color=t["text"]), title=dict(font=dict(color=t["text"]))),
    )
    fig.update_xaxes(
        gridcolor=t["grid"],
        zeroline=False,
        title=dict(text=x_title, font=dict(color=t["muted"], size=11)),
        tickfont=dict(color=t["muted"], size=10.5),
    )
    fig.update_yaxes(
        gridcolor=t["grid"],
        zeroline=False,
        title=dict(text=y_title, font=dict(color=t["muted"], size=11)),
        tickfont=dict(color=t["muted"], size=10.5),
    )
    return fig


@st.cache_data(ttl=3600, show_spinner="Loading market dataset...")
def load_market_bundle(cache_version: str = "v1") -> Dict:
    """Load, validate, and pivot the cached market dataset once per session/refresh."""
    _ = cache_version
    init_db()
    if not has_cached_dataset():
        refresh_dataset(config.DEFAULT_UNIVERSE, years=config.HISTORY_YEARS)
    raw_stocks, raw_bench, meta_df, manifest = load_cached_data()
    stocks_df, quality_report = validate_and_clean_stocks(raw_stocks)
    bench_df = validate_and_clean_benchmark(raw_bench)

    price_matrix = build_price_matrix(stocks_df, price_col="Adj Close")
    returns_df = compute_returns(price_matrix, log_returns=False)
    bench_returns = compute_benchmark_returns(bench_df, price_col="Adj Close")

    sector_map = dict(zip(meta_df["symbol"], meta_df["sector"]))
    company_map = dict(zip(meta_df["symbol"], meta_df["company_name"]))
    if "asset_class" in meta_df.columns:
        asset_class_map = dict(zip(meta_df["symbol"], meta_df["asset_class"].fillna("NIFTY 50 Equity")))
    else:
        asset_class_map = {s: "NIFTY 50 Equity" for s in meta_df["symbol"]}
    latest_prices = {}
    if not price_matrix.empty:
        for col in price_matrix.columns:
            s = price_matrix[col].dropna()
            if not s.empty:
                latest_prices[col] = float(s.iloc[-1])

    available_symbols = sorted([s for s in price_matrix.columns if s in latest_prices])

    return {
        "stocks_df": stocks_df,
        "bench_df": bench_df,
        "meta_df": meta_df,
        "manifest": manifest,
        "quality_report": quality_report,
        "price_matrix": price_matrix,
        "returns_df": returns_df,
        "bench_returns": bench_returns,
        "sector_map": sector_map,
        "company_map": company_map,
        "asset_class_map": asset_class_map,
        "latest_prices": latest_prices,
        "available_symbols": available_symbols,
    }


def ensure_session_defaults() -> None:
    """Initialize global session_state keys cleanly."""
    init_db()
    if "theme" not in st.session_state:
        st.session_state["theme"] = "dark"
    if "is_authenticated" not in st.session_state:
        st.session_state["is_authenticated"] = False
    if "user_key" not in st.session_state:
        st.session_state["user_key"] = None
    if "auth_username" not in st.session_state:
        st.session_state["auth_username"] = None
    if "auth_full_name" not in st.session_state:
        st.session_state["auth_full_name"] = ""
    if "auth_email" not in st.session_state:
        st.session_state["auth_email"] = ""
    if "data_cache_version" not in st.session_state:
        st.session_state["data_cache_version"] = "init"
    if "risk_free_rate" not in st.session_state:
        st.session_state["risk_free_rate"] = config.DEFAULT_RISK_FREE_RATE
    if "inflation_rate" not in st.session_state:
        st.session_state["inflation_rate"] = config.DEFAULT_INFLATION_RATE
    if "brokerage_bps" not in st.session_state:
        st.session_state["brokerage_bps"] = config.DEFAULT_BROKERAGE_BPS
    if "statutory_cost_bps" not in st.session_state:
        st.session_state["statutory_cost_bps"] = config.DEFAULT_STATUTORY_COST_BPS
    if "slippage_bps" not in st.session_state:
        st.session_state["slippage_bps"] = config.DEFAULT_SLIPPAGE_BPS
    if "builder_config" not in st.session_state:
        st.session_state["builder_config"] = {
            "initial_capital": 500000.0,
            "monthly_sip": 15000.0,
            "horizon_years": 5,
            "risk_profile": "Moderate",
            "mode": "Auto-select from eligible universe",
            "preferred_stocks": ["HDFCBANK", "ICICIBANK", "TCS", "INFY", "RELIANCE", "LT", "ITC", "SUNPHARMA", "BHARTIARTL", "TITAN"],
            "preferred_sectors": [],
            "excluded_sectors": [],
            "portfolio_size": 10,
            "max_stock_weight": 0.18,
            "max_sector_weight": 0.32,
            "rebalance_freq": "Quarterly",
            "lookback_years": 3,
            "return_est_method": "Shrinkage (Bayes-Stein)",
        }
    if "active_portfolio" not in st.session_state:
        st.session_state["active_portfolio"] = None
    if "active_portfolio_name" not in st.session_state:
        st.session_state["active_portfolio_name"] = "NIFTY 50 Optimized Portfolio"


def get_or_build_default_portfolio(bundle: Dict):
    """Ensure analytical pages always have a valid portfolio to analyse if user visits directly."""
    if st.session_state.get("active_portfolio") is not None:
        return st.session_state["active_portfolio"]

    from modules.optimizer import OptimizationConstraints, optimize_portfolio
    from modules.preprocessing import align_returns_for_optimization
    from modules.return_estimation import estimate_expected_returns
    from modules.risk_analysis import compute_covariance_matrix

    default_syms = [
        s for s in ["HDFCBANK", "ICICIBANK", "TCS", "INFY", "RELIANCE", "LT", "ITC", "SUNPHARMA", "BHARTIARTL", "M&M"]
        if s in bundle["available_symbols"]
    ]
    if len(default_syms) < 5:
        default_syms = bundle["available_symbols"][:10]

    aligned, kept, _ = align_returns_for_optimization(bundle["price_matrix"], default_syms, min_history_days=60, lookback_years=3)
    mu = estimate_expected_returns(aligned, method="Shrinkage (Bayes-Stein)", risk_free_rate=st.session_state["risk_free_rate"], benchmark_returns=bundle["bench_returns"])
    cov = compute_covariance_matrix(aligned, method="Ledoit-Wolf", annualize=True)
    total_bps = (
        st.session_state["brokerage_bps"]
        + st.session_state["statutory_cost_bps"]
        + st.session_state["slippage_bps"]
    )
    cons = OptimizationConstraints(
        max_stock_weight=0.20,
        max_sector_weight=0.35,
        risk_free_rate=st.session_state["risk_free_rate"],
        transaction_cost_bps=total_bps,
    )
    res = optimize_portfolio(
        "Maximum Sharpe Ratio",
        aligned, mu, cov,
        sector_map=bundle["sector_map"],
        company_map=bundle["company_map"],
        latest_prices=bundle["latest_prices"],
        capital=st.session_state["builder_config"]["initial_capital"],
        constraints=cons,
        price_matrix=bundle["price_matrix"][kept],
    )
    if res.success:
        st.session_state["active_portfolio"] = {
            "result": res,
            "aligned_returns": aligned,
            "expected_returns": mu,
            "cov_df": cov,
            "eligible_symbols": kept,
            "capital": st.session_state["builder_config"]["initial_capital"],
            "monthly_sip": st.session_state["builder_config"]["monthly_sip"],
            "horizon_years": st.session_state["builder_config"]["horizon_years"],
            "constraints": cons,
            "risk_profile": st.session_state["builder_config"]["risk_profile"],
        }
    return st.session_state.get("active_portfolio")
