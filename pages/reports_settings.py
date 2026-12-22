"""Page 14: Reports, Exports, Data Management & Settings (including optional Auth)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict

import pandas as pd
import streamlit as st

import config
from modules.data_collection import refresh_dataset
from modules.database import save_preferences
from modules.health_score import compute_portfolio_health_score
from modules.reporting import (
    build_risk_summary_df,
    df_to_csv_bytes,
    generate_pdf_report,
)
from modules.risk_analysis import compute_asset_metrics, compute_portfolio_returns
from modules.ui_components import (
    get_or_build_default_portfolio,
    render_disclaimer,
    render_page_header,
)


def render(bundle: Dict) -> None:
    render_page_header(
        "Reports & Settings",
        "Export CSV & PDF portfolio reports with full disclosures, configure assumptions & themes, manage accounts, and refresh live NSE/Yahoo Finance data.",
        badge="Exports & Admin",
    )

    ap = get_or_build_default_portfolio(bundle)
    manifest = bundle["manifest"]

    tab_rep, tab_set, tab_data, tab_auth = st.tabs([
        "Export Reports (CSV & PDF)",
        "Application Settings",
        "Dataset Refresh & Sources",
        "Account (Optional)",
    ])

    with tab_rep:
        if not ap:
            st.warning("Build a portfolio first on **Portfolio Builder**.")
        else:
            res = ap["result"]
            cap = ap["capital"]
            port_name = st.session_state.get("active_portfolio_name", "NIFTY 50 Portfolio")
            port_rets = compute_portfolio_returns(ap["aligned_returns"], res.weights)
            pm = compute_asset_metrics(port_rets, bundle["bench_returns"], risk_free_rate=st.session_state["risk_free_rate"])
            hs = compute_portfolio_health_score(
                sharpe_ratio=res.sharpe_ratio,
                max_drawdown=pm["max_drawdown"],
                diversification=res.diversification,
                turnover=res.turnover,
                cost_pct_annual=res.estimated_cost_rate,
                volatility=res.expected_volatility,
            )
            header_notes = [
                f"{config.APP_NAME} v{config.APP_VERSION}",
                f"Portfolio: {port_name} | Strategy: {res.method}",
                f"Dataset: {manifest.get('actual_min_date', '')} to {manifest.get('actual_max_date', '')}",
                f"Source: NSE India / Yahoo Finance (yfinance) | Effective Date: {manifest.get('effective_date', '')}",
                f"Risk-Free Rate: {st.session_state['risk_free_rate']*100:.2f}% | Txn Cost: {ap['constraints'].transaction_cost_bps:.1f} bps",
                "Educational decision-support output only. Not guaranteed returns.",
            ]

            c1, c2, c3 = st.columns(3)
            with c1:
                alloc_csv = df_to_csv_bytes(res.allocations_df, header_notes)
                st.download_button(
                    "Download Allocation CSV",
                    data=alloc_csv,
                    file_name="portfolio_allocation.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with c2:
                risk_df = build_risk_summary_df(pm, res.diversification, manifest, res.method)
                risk_csv = df_to_csv_bytes(risk_df, header_notes)
                st.download_button(
                    "Download Risk Metrics CSV",
                    data=risk_csv,
                    file_name="portfolio_risk_metrics.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with c3:
                bt = st.session_state.get("last_backtest")
                if bt:
                    bt_csv = df_to_csv_bytes(bt["summary"], header_notes + [bt["survivorship_bias_disclosure"]])
                    st.download_button(
                        "Download Backtest Results CSV",
                        data=bt_csv,
                        file_name="walk_forward_backtest.csv",
                        mime="text/csv",
                        width="stretch",
                    )
                else:
                    st.button("Backtest CSV (Run Backtest First)", disabled=True, width="stretch")

            st.divider()
            st.subheader("Full PDF Portfolio Analysis Report")
            assumptions = st.text_area(
                "Custom Notes / Assumptions to include in PDF",
                value=f"Risk-free rate: {st.session_state['risk_free_rate']*100:.2f}%. Covariance estimator: Ledoit-Wolf shrinkage. Optimiser: SciPy SLSQP.",
                key="rep_notes",
            )
            archive_pdf = st.checkbox("Also save a local copy to reports/ folder", value=False, key="rep_archive_pdf")
            if st.button("Generate PDF Report", type="primary", key="rep_gen_pdf"):
                with st.spinner("Building PDF report with ReportLab..."):
                    pdf_bytes = generate_pdf_report(
                        portfolio_name=port_name,
                        strategy=res.method,
                        capital=cap,
                        allocations_df=res.allocations_df,
                        metrics=pm,
                        diversification=res.diversification,
                        health_score=hs,
                        manifest=manifest,
                        assumptions_text=assumptions,
                        backtest_summary_df=st.session_state.get("last_backtest", {}).get("summary") if st.session_state.get("last_backtest") else None,
                    )
                    st.session_state["last_pdf_bytes"] = pdf_bytes
                    if archive_pdf:
                        out_path = config.REPORTS_DIR / f"report_{st.session_state['user_key']}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.pdf"
                        out_path.write_bytes(pdf_bytes)
                        st.success(f"PDF generated and archived to `{out_path.name}`!")
                    else:
                        st.success("PDF generated and ready to download below.")

            if st.session_state.get("last_pdf_bytes"):
                st.download_button(
                    "Download Portfolio Analysis PDF",
                    data=st.session_state["last_pdf_bytes"],
                    file_name="smart_portfolio_analysis_report.pdf",
                    mime="application/pdf",
                    width="stretch",
                )

    with tab_set:
        st.subheader("Global Analytical Defaults & Theme")
        c1, c2 = st.columns(2)
        with c1:
            new_theme = st.radio("UI Theme", ["dark", "light"], index=0 if st.session_state["theme"] == "dark" else 1, horizontal=True, format_func=lambda x: x.capitalize(), key="set_theme")
            new_rf = st.number_input("Risk-Free Rate (%)", 0.0, 15.0, float(st.session_state["risk_free_rate"] * 100), step=0.1, key="set_rf") / 100.0
            new_infl = st.number_input("Default Inflation Rate (%)", 0.0, 15.0, float(st.session_state["inflation_rate"] * 100), step=0.1, key="set_infl") / 100.0
        with c2:
            new_brok = st.number_input("Default Brokerage (bps)", 0.0, 50.0, float(st.session_state["brokerage_bps"]), step=1.0, key="set_brok")
            new_stat = st.number_input("Default Statutory / STT (bps)", 0.0, 50.0, float(st.session_state["statutory_cost_bps"]), step=1.0, key="set_stat")
            new_slip = st.number_input("Default Slippage (bps)", 0.0, 50.0, float(st.session_state["slippage_bps"]), step=1.0, key="set_slip")

        if st.button("Save Preferences", type="primary", key="set_save"):
            st.session_state["theme"] = new_theme
            st.session_state["risk_free_rate"] = new_rf
            st.session_state["inflation_rate"] = new_infl
            st.session_state["brokerage_bps"] = new_brok
            st.session_state["statutory_cost_bps"] = new_stat
            st.session_state["slippage_bps"] = new_slip
            bc = st.session_state.get("builder_config", {})
            save_preferences(st.session_state["user_key"], {
                "theme": new_theme,
                "risk_free_rate": new_rf,
                "inflation_rate": new_infl,
                "default_capital": float(bc.get("initial_capital", 500000.0)),
                "default_sip": float(bc.get("monthly_sip", 15000.0)),
                "brokerage_bps": new_brok,
                "statutory_cost_bps": new_stat,
                "slippage_bps": new_slip,
            })
            st.success("Preferences saved to SQLite!")
            st.rerun()

    with tab_data:
        st.subheader("Dataset Manifest & Live Refresh")
        st.json({k: v for k, v in manifest.items()})
        if st.button("Refresh Live NIFTY 50 Dataset from NSE & Yahoo Finance", type="primary", key="set_refresh"):
            pb = st.progress(0.0, text="Starting refresh...")
            def _cb(frac, msg):
                pb.progress(min(max(frac, 0.0), 1.0), text=msg)
            try:
                new_m = refresh_dataset(config.DEFAULT_UNIVERSE, years=config.HISTORY_YEARS, progress_callback=_cb)
                st.cache_data.clear()
                st.session_state["data_cache_version"] = new_m.get("last_updated_utc", "refreshed")
                st.success(f"Refresh complete! {new_m['downloaded_stocks']}/{new_m['total_constituents']} stocks updated.")
                st.rerun()
            except Exception as exc:
                st.error(f"Live refresh failed — existing valid dataset was preserved. Error: {exc}")

    with tab_auth:
        st.subheader("Account Profile & Security (PBKDF2-SHA256)")
        from modules.database import change_password, get_user_profile
        from pages.auth import logout_user

        uname = st.session_state.get("auth_username")
        if uname:
            prof = get_user_profile(uname) or {}
            st.success(f"Signed in as **{prof.get('full_name') or uname}** (`@{uname}`).")
            st.markdown(
                f"- **Email:** `{prof.get('email') or 'Not provided'}`\n"
                f"- **Account Created (UTC):** `{str(prof.get('created_at', ''))[:19].replace('T', ' ')}`"
            )
            with st.form("rs_change_pw_form", clear_on_submit=True):
                st.markdown("**Change Password**")
                old_pw = st.text_input("Current Password", type="password", key="rs_old_pw")
                new_pw = st.text_input("New Password (min 6 chars)", type="password", key="rs_new_pw")
                cnf_pw = st.text_input("Confirm New Password", type="password", key="rs_cnf_pw")
                if st.form_submit_button("Update Password", type="primary"):
                    if new_pw != cnf_pw:
                        st.error("New passwords do not match.")
                    else:
                        ok, msg = change_password(uname, old_pw, new_pw)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)

            st.divider()
            if st.button("Sign Out", type="secondary", key="rs_signout"):
                logout_user()
                st.rerun()
        else:
            st.info("Not currently signed in.")

    render_disclaimer()
