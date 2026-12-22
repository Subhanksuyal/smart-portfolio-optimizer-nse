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

# Institutional neutral fintech tokens (Obsidian / Alabaster + restrained data accents)
DARK_TOKENS = {
    "bg": "#0c0e12",
    "surface": "#12151b",
    "surface_alt": "#181c24",
    "surface_hover": "#1d222c",
    "border": "#242934",
    "border_strong": "#323846",
    "text": "#eceef2",
    "text_secondary": "#b4bac7",
    "muted": "#7f8797",
    "accent": "#3b82f6",
    "accent_soft": "rgba(59, 130, 246, 0.12)",
    "positive": "#22c55e",
    "negative": "#ef4444",
    "warning": "#d9a036",
    "plotly_template": "plotly_dark",
    "grid": "rgba(255, 255, 255, 0.06)",
    "scrollbar": "rgba(148, 163, 184, 0.22)",
}

LIGHT_TOKENS = {
    "bg": "#f6f7f9",
    "surface": "#ffffff",
    "surface_alt": "#f0f2f5",
    "surface_hover": "#eceef2",
    "border": "#e2e5ea",
    "border_strong": "#cdd2da",
    "text": "#111318",
    "text_secondary": "#383e49",
    "muted": "#666e7c",
    "accent": "#2563eb",
    "accent_soft": "rgba(37, 99, 235, 0.08)",
    "positive": "#16a34a",
    "negative": "#dc2626",
    "warning": "#b45309",
    "plotly_template": "plotly_white",
    "grid": "rgba(17, 19, 24, 0.06)",
    "scrollbar": "rgba(17, 19, 24, 0.18)",
}

# Restrained institutional chart series palette (no rainbow neon)
CHART_COLORS = [
    "#3b82f6", "#22a06b", "#d9a036", "#8b94a5", "#e05a5a",
    "#5fa8d3", "#a3b18a", "#c97b63", "#718096", "#4f6d7a",
]


def get_theme_tokens() -> Dict[str, str]:
    theme = st.session_state.get("theme", "dark")
    return LIGHT_TOKENS if theme == "light" else DARK_TOKENS


def get_brand_mark_svg(size: int = 24) -> str:
    """Minimal geometric SVG mark for SmartPortfolio (replaces emoji)."""
    t = get_theme_tokens()
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 28 28" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">'
        f'<rect x="1" y="1" width="26" height="26" rx="6" fill="{t["surface_alt"]}" '
        f'stroke="{t["border_strong"]}" stroke-width="1"/>'
        f'<path d="M6.5 18.5L11.5 13.5L15 16L21.5 9.5" stroke="{t["accent"]}" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<circle cx="21.5" cy="9.5" r="2" fill="{t["positive"]}"/>'
        f'</svg>'
    )


def apply_custom_theme() -> None:
    """Inject crisp institutional fintech CSS matching active Dark or Light theme."""
    t = get_theme_tokens()
    is_dark = st.session_state.get("theme", "dark") == "dark"
    code_bg = "rgba(255,255,255,0.06)" if is_dark else "rgba(17,19,24,0.05)"
    active_bg = "rgba(59,130,246,0.12)" if is_dark else "rgba(37,99,235,0.08)"
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            -webkit-font-smoothing: antialiased;
        }}
        .stApp {{
            background-color: {t['bg']};
            color: {t['text']};
        }}
        .stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
            color: {t['text']};
        }}
        .stApp h2, .stApp h3 {{
            font-weight: 600 !important;
            letter-spacing: -0.015em;
            font-size: 1.08rem !important;
            margin-top: 0.9rem !important;
            margin-bottom: 0.45rem !important;
        }}
        .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {{
            color: {t['muted']} !important;
            font-size: 0.78rem;
        }}
        .stApp code {{
            background-color: {code_bg} !important;
            color: {t['text_secondary']} !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.78em;
            padding: 1px 6px;
            border-radius: 4px;
            border: 1px solid {t['border']};
        }}
        /* Reduce default top padding */
        .block-container {{
            padding-top: 1.8rem !important;
            padding-bottom: 2.2rem !important;
            max-width: 1400px;
        }}
        [data-testid="stHeader"] {{
            background-color: transparent;
        }}
        /* Subtle thin scrollbars */
        ::-webkit-scrollbar {{
            width: 5px;
            height: 5px;
        }}
        ::-webkit-scrollbar-track {{
            background: transparent;
        }}
        ::-webkit-scrollbar-thumb {{
            background: {t['scrollbar']};
            border-radius: 99px;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: {t['muted']};
        }}

        /* --- Sidebar shell --- */
        [data-testid="stSidebar"] {{
            background-color: {t['surface']} !important;
            border-right: 1px solid {t['border']} !important;
            min-width: 248px !important;
            max-width: 260px !important;
        }}
        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
            padding-top: 0.85rem;
        }}
        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            padding: 0.5rem 0.85rem 1rem 0.85rem !important;
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] div {{
            color: {t['text']};
        }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: {t['muted']} !important;
            font-size: 0.73rem;
            line-height: 1.4;
        }}
        [data-testid="stSidebar"] hr {{
            border-color: {t['border']} !important;
            margin: 0.65rem 0 !important;
        }}

        /* --- Clean dot-free SaaS sidebar navigation --- */
        [data-testid="stSidebar"] div[data-testid="stRadio"] > div[role="radiogroup"] {{
            display: flex;
            flex-direction: column;
            gap: 2px;
        }}
        [data-testid="stSidebar"] div[data-testid="stRadio"] label {{
            display: flex !important;
            align-items: center;
            width: 100%;
            margin: 0 !important;
            padding: 4.5px 10px !important;
            border-radius: 6px !important;
            border-left: 2px solid transparent;
            cursor: pointer;
            transition: background-color 0.12s ease, border-color 0.12s ease;
        }}
        [data-testid="stSidebar"] div[data-testid="stRadio"] label:hover {{
            background-color: {t['surface_hover']} !important;
        }}
        /* Hide native radio circle inside sidebar nav */
        [data-testid="stSidebar"] div[data-testid="stRadio"] label > div:first-child {{
            display: none !important;
        }}
        [data-testid="stSidebar"] div[data-testid="stRadio"] label p {{
            font-size: 0.83rem !important;
            font-weight: 500 !important;
            color: {t['text_secondary']} !important;
            margin: 0 !important;
            line-height: 1.35 !important;
        }}
        [data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) {{
            background-color: {active_bg} !important;
            border-left: 2px solid {t['accent']} !important;
        }}
        [data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) p {{
            color: {t['text']} !important;
            font-weight: 600 !important;
        }}
        [data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) {{
            border-radius: 2px 6px 6px 2px !important;
        }}

        /* --- Sidebar brand & user card --- */
        .spo-brand {{
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 2px 2px 10px 2px;
        }}
        .spo-brand-name {{
            font-size: 0.96rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {t['text']} !important;
            line-height: 1.15;
        }}
        .spo-brand-tag {{
            font-size: 0.68rem;
            font-weight: 500;
            color: {t['muted']} !important;
            letter-spacing: 0.01em;
        }}
        .spo-user-card {{
            display: flex;
            align-items: center;
            gap: 9px;
            padding: 7px 9px;
            margin-bottom: 10px;
            background: {t['surface_alt']};
            border: 1px solid {t['border']};
            border-radius: 8px;
        }}
        .spo-avatar {{
            width: 28px;
            height: 28px;
            border-radius: 6px;
            background: {t['accent_soft']};
            border: 1px solid {t['border_strong']};
            color: {t['accent']} !important;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .spo-user-name {{
            font-size: 0.79rem;
            font-weight: 600;
            color: {t['text']} !important;
            line-height: 1.2;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            max-width: 155px;
        }}
        .spo-user-handle {{
            font-size: 0.68rem;
            color: {t['muted']} !important;
            font-family: 'JetBrains Mono', monospace;
            line-height: 1.2;
        }}
        .spo-meta-grid {{
            display: grid;
            grid-template-columns: 1fr auto;
            gap: 4px 8px;
            padding: 8px 10px;
            margin: 6px 0 8px 0;
            border: 1px solid {t['border']};
            border-radius: 8px;
            background: {t['surface_alt']};
            font-size: 0.72rem;
        }}
        .spo-meta-k {{ color: {t['muted']} !important; }}
        .spo-meta-v {{
            color: {t['text_secondary']} !important;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            text-align: right;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            max-width: 130px;
        }}

        /* --- Tabs --- */
        button[data-baseweb="tab"] {{
            padding: 8px 12px !important;
        }}
        button[data-baseweb="tab"] p, button[data-baseweb="tab"] span {{
            color: {t['muted']} !important;
            font-weight: 500;
            font-size: 0.84rem;
        }}
        button[data-baseweb="tab"][aria-selected="true"] p, button[data-baseweb="tab"][aria-selected="true"] span {{
            color: {t['text']} !important;
            font-weight: 600;
        }}
        [data-baseweb="tab-highlight"] {{
            background-color: {t['accent']} !important;
            height: 2px !important;
        }}

        /* --- Form controls & buttons --- */
        div[data-testid="stRadio"] label p,
        div[data-testid="stCheckbox"] label p,
        div[data-testid="stToggle"] label p {{
            color: {t['text']} !important;
            font-size: 0.84rem;
        }}
        button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] {{
            background-color: {t['accent']} !important;
            border: 1px solid {t['accent']} !important;
            color: #ffffff !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
            border-radius: 7px !important;
            transition: opacity 0.12s ease !important;
        }}
        button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]:hover {{
            opacity: 0.90 !important;
        }}
        button[kind="secondary"] {{
            background-color: {t['surface_alt']} !important;
            border: 1px solid {t['border_strong']} !important;
            color: {t['text']} !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
            border-radius: 7px !important;
        }}
        button[kind="secondary"]:hover {{
            background-color: {t['surface_hover']} !important;
            border-color: {t['muted']} !important;
        }}

        /* --- Clean flat institutional KPI cards --- */
        .spo-card {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 10px;
            min-height: 104px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: border-color 0.15s ease;
        }}
        .spo-card:hover {{
            border-color: {t['border_strong']};
        }}
        .spo-metric-label {{
            font-size: 0.69rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.055em;
            color: {t['muted']} !important;
            margin-bottom: 6px;
            line-height: 1.25;
        }}
        .spo-metric-value {{
            font-family: 'Inter', sans-serif;
            font-variant-numeric: tabular-nums lining-nums;
            font-size: clamp(1.08rem, 1.38vw, 1.44rem);
            font-weight: 600;
            letter-spacing: -0.025em;
            color: {t['text']} !important;
            line-height: 1.15;
            white-space: nowrap;
        }}
        .spo-metric-delta {{
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 0.72rem;
            font-weight: 500;
            margin-top: 6px;
            line-height: 1.2;
        }}
        .spo-pos {{ color: {t['positive']} !important; }}
        .spo-neg {{ color: {t['negative']} !important; }}
        .spo-warn {{ color: {t['warning']} !important; }}
        .spo-muted {{ color: {t['muted']} !important; }}

        /* --- Page Header (minimal hairline, no glowing pill) --- */
        .spo-page-header {{
            padding: 0 0 12px 0;
            border-bottom: 1px solid {t['border']};
            margin-bottom: 18px;
        }}
        .spo-page-title {{
            font-size: 1.52rem;
            font-weight: 600;
            letter-spacing: -0.028em;
            color: {t['text']} !important;
            margin: 0 0 3px 0;
            line-height: 1.2;
        }}
        .spo-page-sub {{
            font-size: 0.86rem;
            color: {t['muted']} !important;
            margin: 0;
            line-height: 1.4;
        }}
        .spo-meta-tag {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            font-weight: 500;
            color: {t['muted']} !important;
            background: {t['surface_alt']};
            border: 1px solid {t['border']};
            padding: 3px 9px;
            border-radius: 5px;
            letter-spacing: 0.02em;
            white-space: nowrap;
        }}
        .spo-disclaimer {{
            background: {t['surface']};
            border-top: 1px solid {t['border']};
            padding: 11px 2px 2px 2px;
            font-size: 0.73rem;
            color: {t['muted']} !important;
            margin-top: 22px;
            line-height: 1.45;
        }}
        div[data-testid="stMetric"] {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 12px 14px;
        }}
        /* Expander polish */
        div[data-testid="stExpander"] {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 9px;
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid {t['border']};
            border-radius: 9px;
            overflow: hidden;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge: Optional[str] = None) -> None:
    meta_html = f'<span class="spo-meta-tag">{badge}</span>' if badge else ""
    st.markdown(
        f"""
        <div class="spo-page-header">
            <div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;">
                <h1 class="spo-page-title">{title}</h1>
                {meta_html}
            </div>
            <p class="spo-page-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", delta_kind: str = "neutral", help_key: Optional[str] = None) -> None:
    """Render a crisp institutional KPI card with tabular figures and optional tooltip."""
    cls = {"pos": "spo-pos", "neg": "spo-neg", "warn": "spo-warn"}.get(delta_kind, "spo-muted")
    tip = GLOSSARY.get(help_key, "") if help_key else ""
    title_attr = f' title="{tip}"' if tip else ""
    delta_html = f'<div class="spo-metric-delta {cls}">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="spo-card"{title_attr}>
            <div class="spo-metric-label">{label}</div>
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
        title=dict(text=title, x=0.01, xanchor="left", y=0.97, yanchor="top", font=dict(size=13, color=t["text"], family="Inter, sans-serif")) if title else None,
        title_font_color=t["text"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=t["text"], size=11),
        font_color=t["text"],
        margin=dict(l=54, r=24, t=46 if title else 22, b=76),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=t["text_secondary"], size=10.5),
        ),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=t["surface_alt"], bordercolor=t["border_strong"], font=dict(color=t["text"], family="JetBrains Mono, monospace", size=11)),
        coloraxis_colorbar=dict(tickfont=dict(color=t["muted"]), title=dict(font=dict(color=t["muted"]))),
    )
    fig.update_xaxes(
        gridcolor=t["grid"],
        zeroline=False,
        linecolor=t["border"],
        title=dict(text=x_title, font=dict(color=t["muted"], size=10.5)),
        tickfont=dict(color=t["muted"], size=10, family="JetBrains Mono, monospace"),
    )
    fig.update_yaxes(
        gridcolor=t["grid"],
        zeroline=False,
        linecolor=t["border"],
        title=dict(text=y_title, font=dict(color=t["muted"], size=10.5)),
        tickfont=dict(color=t["muted"], size=10, family="JetBrains Mono, monospace"),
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
        price_matrix=bundle["price_matrix"].reindex(aligned.index)[kept],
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
