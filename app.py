"""Smart Portfolio Optimizer & Trend Visualizer — Main Streamlit Entry Point."""

from __future__ import annotations

import streamlit as st

import config
from modules.ui_components import (
    apply_custom_theme,
    ensure_session_defaults,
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
    page_icon="📈",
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
    "📊 Dashboard": dashboard,
    "🌐 Market Explorer": market_explorer,
    "🔍 Stock Analysis": stock_analysis,
    "🛠️ Portfolio Builder": portfolio_builder,
    "⚖️ Portfolio Optimisation": portfolio_optimisation,
    "🛡️ Risk Analytics": risk_analytics,
    "🧠 AI Portfolio Insights": ai_insights,
    "🌊 Market Regime Analysis": market_regime,
    "💥 Stress Testing": stress_testing,
    "⏮️ Historical Backtesting": historical_backtesting,
    "💰 SIP and Wealth Simulator": sip_wealth,
    "🔄 Portfolio Rebalancing": rebalancing,
    "💾 Saved Portfolios": saved_portfolios,
    "📄 Reports and Settings": reports_settings,
}

# Load cached market data once
try:
    bundle = load_market_bundle(st.session_state["data_cache_version"])
except Exception as exc:
    st.error(f"Failed to load market dataset: {exc}")
    st.stop()

# Sidebar navigation & controls
with st.sidebar:
    display_name = st.session_state.get("auth_full_name") or st.session_state.get("auth_username") or "User"
    uname = st.session_state.get("auth_username") or ""
    st.markdown(
        f"""
        <div style="padding:4px 0 10px 0;">
            <div style="font-size:1.15rem;font-weight:700;letter-spacing:-0.01em;">📈 SmartPortfolio</div>
            <div style="font-size:0.75rem;opacity:0.72;">NIFTY 50 Optimizer & Trend Visualizer</div>
        </div>
        <div style="padding:8px 10px;border-radius:10px;border:1px solid rgba(148,163,184,0.22);margin-bottom:10px;font-size:0.80rem;">
            <div style="font-weight:600;">👤 {display_name}</div>
            <div style="opacity:0.7;font-size:0.72rem;">@{uname}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_page = st.radio(
        "Navigation",
        options=list(PAGES.keys()),
        index=0,
        label_visibility="collapsed",
        key="nav_page",
    )

    st.divider()

    # Compact theme toggle
    dark_on = st.toggle("Dark Theme", value=(st.session_state["theme"] == "dark"), key="sidebar_dark_toggle")
    desired_theme = "dark" if dark_on else "light"
    if desired_theme != st.session_state["theme"]:
        st.session_state["theme"] = desired_theme
        st.rerun()

    manifest = bundle.get("manifest", {})
    ap = st.session_state.get("active_portfolio")
    if ap and ap["result"].success:
        st.caption(
            f"**Active:** {st.session_state.get('active_portfolio_name', 'Portfolio')}\n\n"
            f"Strategy: `{ap['result'].method}`"
        )
    ac_counts = manifest.get("asset_class_counts", {})
    gold_n = ac_counts.get("Gold & Silver", 0)
    st.caption(
        f"**Universe:** {len(bundle['available_symbols'])} assets ({gold_n} Gold/Silver)\n\n"
        f"**Data Thru:** `{manifest.get('actual_max_date', 'N/A')}`"
    )

    if st.button("Sign Out", width="stretch", key="sidebar_signout"):
        auth.logout_user()
        st.rerun()

# Render active page
PAGES[selected_page].render(bundle)
