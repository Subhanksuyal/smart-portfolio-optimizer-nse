"""Smart Portfolio Optimizer & Trend Visualizer — Main Streamlit Entry Point."""

from __future__ import annotations

import streamlit as st

import config
from modules.ui_components import (
    apply_custom_theme,
    ensure_session_defaults,
    get_brand_mark_svg,
    load_market_bundle,
)
from pages import (
    ai_insights,
    auth,
    dashboard,
    historical_backtesting,
    market_explorer,
    market_regime,
    portfolio_builder,
    portfolio_optimisation,
    rebalancing,
    reports_settings,
    risk_analytics,
    saved_portfolios,
    sip_wealth,
    stock_analysis,
    stress_testing,
)

st.set_page_config(
    page_title=config.APP_NAME,
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_session_defaults()
apply_custom_theme()

# Gate access behind User Registration & Login
if not st.session_state.get("is_authenticated", False):
    st.markdown(
        "<style>[data-testid='stSidebar'], [data-testid='collapsedControl'] { display: none !important; }</style>",
        unsafe_allow_html=True,
    )
    auth.render()
    st.stop()

PAGES = {
    "Dashboard": dashboard,
    "Market Explorer": market_explorer,
    "Stock Analysis": stock_analysis,
    "Portfolio Builder": portfolio_builder,
    "Optimisation": portfolio_optimisation,
    "Risk Analytics": risk_analytics,
    "Explainability": ai_insights,
    "Market Regimes": market_regime,
    "Stress Testing": stress_testing,
    "Backtesting": historical_backtesting,
    "SIP & Wealth": sip_wealth,
    "Rebalancing": rebalancing,
    "Saved Portfolios": saved_portfolios,
    "Reports & Settings": reports_settings,
}

# Load cached market data once
try:
    bundle = load_market_bundle(st.session_state["data_cache_version"])
except Exception as exc:
    st.error(f"Failed to load market dataset: {exc}")
    st.stop()

# Institutional sidebar navigation
with st.sidebar:
    display_name = st.session_state.get("auth_full_name") or st.session_state.get("auth_username") or "User"
    uname = st.session_state.get("auth_username") or ""
    parts = [p for p in display_name.replace("_", " ").replace(".", " ").split() if p]
    initials = ("".join(p[0] for p in parts[:2]) if parts else "U").upper()

    st.markdown(
        f"""
        <div class="spo-brand">
            {get_brand_mark_svg(28)}
            <div>
                <div class="spo-brand-name">SmartPortfolio</div>
                <div class="spo-brand-tag">NSE Equity &amp; Multi-Asset</div>
            </div>
        </div>
        <div class="spo-user-card">
            <div class="spo-avatar">{initials}</div>
            <div style="min-width:0;">
                <div class="spo-user-name">{display_name}</div>
                <div class="spo-user-handle">@{uname}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_page = st.radio(
        "Workspace",
        options=list(PAGES.keys()),
        index=0,
        label_visibility="collapsed",
        key="nav_page",
    )

    st.divider()

    manifest = bundle.get("manifest", {})
    ap = st.session_state.get("active_portfolio")
    ac_counts = manifest.get("asset_class_counts", {})
    gold_n = ac_counts.get("Gold & Silver", 0)
    strategy_val = ap["result"].method if (ap and ap["result"].success) else "Default"
    if len(strategy_val) > 18:
        strategy_val = strategy_val[:17] + "…"

    st.markdown(
        f"""
        <div class="spo-meta-grid">
            <span class="spo-meta-k">Universe</span>
            <span class="spo-meta-v">{len(bundle['available_symbols'])} assets</span>
            <span class="spo-meta-k">Hedges</span>
            <span class="spo-meta-v">{gold_n} Gold/Silver</span>
            <span class="spo-meta-k">Strategy</span>
            <span class="spo-meta-v">{strategy_val}</span>
            <span class="spo-meta-k">Data thru</span>
            <span class="spo-meta-v">{manifest.get('actual_max_date', 'N/A')}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dark_on = st.toggle("Dark appearance", value=(st.session_state["theme"] == "dark"), key="sidebar_dark_toggle")
    desired_theme = "dark" if dark_on else "light"
    if desired_theme != st.session_state["theme"]:
        st.session_state["theme"] = desired_theme
        st.rerun()

    if st.button("Sign out", width="stretch", key="sidebar_signout"):
        auth.logout_user()
        st.rerun()

# Render active page
PAGES[selected_page].render(bundle)
