"""Authentication Gate: User Sign In & Registration (PBKDF2-HMAC-SHA256 + SQLite)."""

from __future__ import annotations

import streamlit as st

import config
from modules.database import authenticate_user, get_user_profile, load_preferences, register_user
from modules.ui_components import get_theme_tokens, render_disclaimer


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
    ):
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
    ):
        st.session_state.pop(k, None)
    st.session_state["is_authenticated"] = False
    st.session_state["user_key"] = None
    st.session_state["auth_username"] = None


def render() -> None:
    """Render the centered Sign In / Register screen before unlocking the app."""
    t = get_theme_tokens()

    # Keep theme switch accessible on login screen
    top_l, top_r = st.columns([5, 1])
    with top_r:
        dark_on = st.toggle("Dark Theme", value=(st.session_state.get("theme", "dark") == "dark"), key="auth_dark_toggle")
        desired = "dark" if dark_on else "light"
        if desired != st.session_state.get("theme", "dark"):
            st.session_state["theme"] = desired
            st.rerun()

    st.markdown(
        f"""
        <style>
        .spo-auth-hero {{
            text-align: center;
            padding: 4px 12px 4px 12px;
        }}
        .spo-auth-title {{
            font-size: 1.75rem;
            font-weight: 800;
            color: {t['text']};
            margin: 2px 0 4px 0;
            letter-spacing: -0.02em;
        }}
        .spo-auth-sub {{
            font-size: 0.88rem;
            color: {t['muted']};
            margin: 0 auto 8px auto;
            max-width: 560px;
        }}
        .spo-auth-pills {{
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 6px;
            margin-bottom: 10px;
        }}
        .spo-auth-pill {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 999px;
            padding: 3px 10px;
            font-size: 0.72rem;
            color: {t['muted']};
        }}
        </style>
        <div class="spo-auth-hero">
            <div style="font-size:1.85rem;">📈</div>
            <div class="spo-auth-title">{config.APP_NAME}</div>
            <div class="spo-auth-sub">
                Sign in or create an account to build personalised NIFTY 50 portfolios, run walk-forward backtests, simulate SIP wealth, and save your analyses securely.
            </div>
            <div class="spo-auth-pills">
                <span class="spo-auth-pill">~100+ NSE Assets (incl. Gold & ETFs)</span>
                <span class="spo-auth-pill">8 SciPy Optimisers</span>
                <span class="spo-auth-pill">Live Yahoo Lookup</span>
                <span class="spo-auth-pill">PBKDF2-SHA256 Auth</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns([1.05, 1.5, 1.05])
    with center:
        tab_login, tab_register = st.tabs(["🔐 Sign In", "📝 Create Account"])

        with tab_login:
            with st.form("auth_login_form", clear_on_submit=False):
                st.markdown("#### Welcome Back")
                li_user = st.text_input("Username", placeholder="e.g. rahul_ds", key="auth_li_user")
                li_pass = st.text_input("Password", type="password", placeholder="Enter your password", key="auth_li_pass")
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

                if submitted:
                    ok, result = authenticate_user(li_user, li_pass)
                    if ok:
                        apply_user_session(result)
                        st.success(f"Welcome back, **{result}**! Opening dashboard...")
                        st.rerun()
                    else:
                        st.error(result)

            st.caption("New here? Switch to the **Create Account** tab above to register in seconds.")

        with tab_register:
            with st.form("auth_register_form", clear_on_submit=False):
                st.markdown("#### Create Your Account")
                rg_name = st.text_input("Full Name (optional)", placeholder="e.g. Rahul Sharma", key="auth_rg_name")
                rg_email = st.text_input("Email (optional)", placeholder="e.g. rahul@example.com", key="auth_rg_email")
                rg_user = st.text_input("Username *", placeholder="3+ letters, numbers, '.', '-' or '_'", key="auth_rg_user")
                rg_pass = st.text_input("Password *", type="password", placeholder="Minimum 6 characters", key="auth_rg_pass")
                rg_confirm = st.text_input("Confirm Password *", type="password", placeholder="Re-enter password", key="auth_rg_confirm")
                auto_login = st.checkbox("Sign me in automatically after registration", value=True, key="auth_rg_autologin")
                reg_submit = st.form_submit_button("Create Account", type="primary", width="stretch")

                if reg_submit:
                    if rg_pass != rg_confirm:
                        st.error("Passwords do not match. Please re-enter carefully.")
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
                                st.success(f"Account created! Signed in as **{rg_user.strip().lower()}**.")
                                st.rerun()
                            else:
                                st.success(msg)
                        else:
                            st.error(msg)

        st.caption(
            "Security note: Passwords are stored locally in SQLite using **PBKDF2-HMAC-SHA256** "
            "with 120,000 iterations and a unique random 16-byte salt per user."
        )

    render_disclaimer()
