"""Authentication Gate: User Sign In & Registration (PBKDF2-HMAC-SHA256 + SQLite)."""

from __future__ import annotations

import streamlit as st

import config
from modules.database import authenticate_user, get_user_profile, load_preferences, register_user
from modules.ui_components import get_brand_mark_svg, get_theme_tokens, render_disclaimer


def apply_user_session(username: str) -> None:
    """Populate isolated session state after successful authentication."""
    uname = username.strip().lower()
    profile = get_user_profile(uname) or {}
    prefs = load_preferences(uname)

    # Clear any stale unsaved state from a previous session
    for k in (
        "active_portfolio",
        "active_portfolio_name",
        "last_backtest",
        "last_pdf_bytes",
        "ai_sens_result",
        "builder_config",
        "sa_live_data",
    ):
        st.session_state.pop(k, None)
    for k in [k for k in list(st.session_state.keys()) if str(k).startswith("rb_val_")]:
        st.session_state.pop(k, None)

    st.session_state["is_authenticated"] = True
    st.session_state["auth_username"] = uname
    st.session_state["auth_full_name"] = profile.get("full_name") or uname
    st.session_state["auth_email"] = profile.get("email") or ""
    st.session_state["user_key"] = uname

    # Load user's saved preferences from SQLite
    st.session_state["theme"] = prefs.get("theme", "dark")
    st.session_state["risk_free_rate"] = float(prefs.get("risk_free_rate", config.DEFAULT_RISK_FREE_RATE))
    st.session_state["inflation_rate"] = float(prefs.get("inflation_rate", config.DEFAULT_INFLATION_RATE))
    st.session_state["brokerage_bps"] = float(prefs.get("brokerage_bps", config.DEFAULT_BROKERAGE_BPS))
    st.session_state["statutory_cost_bps"] = float(prefs.get("statutory_cost_bps", config.DEFAULT_STATUTORY_COST_BPS))
    st.session_state["slippage_bps"] = float(prefs.get("slippage_bps", config.DEFAULT_SLIPPAGE_BPS))
    st.session_state["active_portfolio_name"] = f"{uname}'s NIFTY 50 Portfolio"


def logout_user() -> None:
    """Clear authenticated user and all user-scoped session artifacts."""
    for k in (
        "is_authenticated",
        "auth_username",
        "auth_full_name",
        "auth_email",
        "active_portfolio",
        "active_portfolio_name",
        "last_backtest",
        "last_pdf_bytes",
        "ai_sens_result",
        "builder_config",
        "nav_page",
        "sa_live_data",
    ):
        st.session_state.pop(k, None)
    for k in [k for k in list(st.session_state.keys()) if str(k).startswith("rb_val_")]:
        st.session_state.pop(k, None)
    st.session_state["is_authenticated"] = False
    st.session_state["user_key"] = None
    st.session_state["auth_username"] = None


def render() -> None:
    """Render a minimal institutional Sign In / Create Account screen."""
    t = get_theme_tokens()

    _, top_r = st.columns([5.2, 1.0])
    with top_r:
        dark_on = st.toggle("Dark", value=(st.session_state.get("theme", "dark") == "dark"), key="auth_dark_toggle")
        desired = "dark" if dark_on else "light"
        if desired != st.session_state.get("theme", "dark"):
            st.session_state["theme"] = desired
            st.rerun()

    st.markdown(
        f"""
        <div style="text-align:center; padding: 14px 0 18px 0;">
            <div style="display:inline-flex; align-items:center; gap:10px; margin-bottom:10px;">
                {get_brand_mark_svg(32)}
                <span style="font-size:1.18rem; font-weight:700; letter-spacing:-0.02em; color:{t['text']};">
                    SmartPortfolio
                </span>
            </div>
            <h1 style="font-size:1.58rem; font-weight:600; letter-spacing:-0.028em; color:{t['text']}; margin:0 0 6px 0;">
                Sign in to your research workspace
            </h1>
            <p style="font-size:0.88rem; color:{t['muted']}; max-width:460px; margin:0 auto; line-height:1.45;">
                Multi-asset NSE portfolio optimisation, walk-forward backtesting, risk analytics, and SIP simulation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns([1.25, 1.4, 1.25])
    with center:
        tab_login, tab_register = st.tabs(["Sign in", "Create account"])

        with tab_login:
            with st.form("auth_login_form", clear_on_submit=False):
                li_user = st.text_input("Username", placeholder="Enter username", key="auth_li_user")
                li_pass = st.text_input("Password", type="password", placeholder="Enter password", key="auth_li_pass")
                submitted = st.form_submit_button("Continue", type="primary", width="stretch")

                if submitted:
                    ok, result = authenticate_user(li_user, li_pass)
                    if ok:
                        apply_user_session(result)
                        st.rerun()
                    else:
                        st.error(result)

        with tab_register:
            with st.form("auth_register_form", clear_on_submit=False):
                rg_name = st.text_input("Full name (optional)", placeholder="Your name", key="auth_rg_name")
                rg_email = st.text_input("Email (optional)", placeholder="you@example.com", key="auth_rg_email")
                rg_user = st.text_input("Username", placeholder="3+ characters", key="auth_rg_user")
                rg_pass = st.text_input("Password", type="password", placeholder="Minimum 6 characters", key="auth_rg_pass")
                rg_confirm = st.text_input("Confirm password", type="password", placeholder="Re-enter password", key="auth_rg_confirm")
                auto_login = st.checkbox("Sign in automatically after registration", value=True, key="auth_rg_autologin")
                reg_submit = st.form_submit_button("Create account", type="primary", width="stretch")

                if reg_submit:
                    if rg_pass != rg_confirm:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = register_user(
                            username=rg_user,
                            password=rg_pass,
                            full_name=rg_name,
                            email=rg_email,
                        )
                        if ok:
                            if auto_login:
                                apply_user_session(rg_user)
                                st.rerun()
                            else:
                                st.success(msg)
                        else:
                            st.error(msg)

        st.markdown(
            f'<div style="text-align:center; font-size:0.72rem; color:{t["muted"]}; margin-top:12px;">'
            f'Local SQLite auth · PBKDF2-HMAC-SHA256 (600,000 iterations for new hashes, per-user salt)'
            f'</div>',
            unsafe_allow_html=True,
        )

    render_disclaimer()
