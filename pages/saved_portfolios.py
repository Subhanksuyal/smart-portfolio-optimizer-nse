"""Page 13: Saved Portfolios & Simulation History (SQLite CRUD & Comparison)."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.database import (
    delete_portfolio,
    get_portfolio,
    list_portfolios,
    list_simulations,
    save_portfolio,
    update_portfolio_meta,
)
from modules.formatters import format_inr, format_pct
from modules.reporting import df_to_csv_bytes
from modules.ui_components import (
    CHART_COLORS,
    get_or_build_default_portfolio,
    render_disclaimer,
    render_page_header,
    style_plotly_fig,
)


def render(bundle: Dict) -> None:
    render_page_header(
        "Saved Portfolios",
        "Create, manage, edit, compare, load, export, or delete portfolios stored persistently in SQLite, and inspect past simulation runs.",
        badge="SQLite Persistence",
    )

    user_key = st.session_state["user_key"]

    # Quick save active portfolio
    ap = get_or_build_default_portfolio(bundle)
    with st.expander("Save Current Active Portfolio", expanded=False):
        if ap:
            sc1, sc2, sc3 = st.columns([2, 2, 1])
            s_name = sc1.text_input("Portfolio Name", value=st.session_state.get("active_portfolio_name", "NIFTY 50 Portfolio"), key="sp_new_name")
            s_desc = sc2.text_input("Notes / Description", value=f"{ap['result'].method} strategy ({ap['risk_profile']})", key="sp_new_desc")
            with sc3:
                st.write("")
                st.write("")
                if st.button("Save Snapshot", type="primary", width="stretch", key="sp_save_btn"):
                    res = ap["result"]
                    pid = save_portfolio(
                        user_key=user_key,
                        name=s_name,
                        description=s_desc,
                        strategy=res.method,
                        initial_capital=ap["capital"],
                        holdings_df=res.allocations_df,
                        risk_profile=ap["risk_profile"],
                        monthly_sip=ap["monthly_sip"],
                        horizon_years=ap["horizon_years"],
                        expected_return=res.expected_return,
                        expected_volatility=res.expected_volatility,
                        sharpe_ratio=res.sharpe_ratio,
                    )
                    st.success(f"Saved portfolio **#{pid}: {s_name}**!")
                    st.rerun()

    tab_list, tab_cmp, tab_sims = st.tabs(["My Saved Portfolios", "Compare Portfolios", "Simulation History"])

    saved_df = list_portfolios(user_key=user_key)

    with tab_list:
        if saved_df.empty:
            st.info("No saved portfolios found for the current profile. Use the panel above or **Portfolio Builder** to save one.")
        else:
            disp = saved_df[["id", "name", "strategy", "risk_profile", "initial_capital", "monthly_sip", "expected_return", "expected_volatility", "sharpe_ratio", "health_score", "updated_at"]].copy()
            disp["initial_capital"] = disp["initial_capital"].map(lambda v: format_inr(v, 0))
            disp["monthly_sip"] = disp["monthly_sip"].map(lambda v: format_inr(v, 0))
            disp["expected_return"] = disp["expected_return"].map(lambda v: format_pct(v) if pd.notna(v) else "N/A")
            disp["expected_volatility"] = disp["expected_volatility"].map(lambda v: format_pct(v) if pd.notna(v) else "N/A")
            disp["sharpe_ratio"] = disp["sharpe_ratio"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "N/A")
            disp["health_score"] = disp["health_score"].map(lambda v: f"{v:.1f}" if pd.notna(v) else "N/A")
            disp["updated_at"] = disp["updated_at"].str.slice(0, 16).str.replace("T", " ")
            disp.columns = ["ID", "Name", "Strategy", "Risk", "Capital", "SIP", "Est. Ret", "Vol", "Sharpe", "Health", "Updated"]
            st.dataframe(disp, width="stretch", hide_index=True)

            # Inspect / Edit / Export / Delete selected portfolio
            id_map = {int(r["id"]): f"#{r['id']} — {r['name']} ({r['strategy']})" for r in saved_df.to_dict(orient="records")}
            sel_id = st.selectbox("Select Portfolio to Manage", list(id_map.keys()), format_func=lambda k: id_map[k], key="sp_sel_id")

            p_meta, p_hold = get_portfolio(sel_id, user_key=user_key)
            if p_meta:
                st.subheader(f"Holdings: {p_meta['name']}")
                if not p_hold.empty:
                    hd = p_hold[["symbol", "company_name", "sector", "weight", "allocated_amount", "latest_price", "whole_shares", "risk_contribution_pct"]].copy()
                    hd["weight"] = hd["weight"].map(lambda v: format_pct(v, 2))
                    hd["allocated_amount"] = hd["allocated_amount"].map(lambda v: format_inr(v, 0))
                    hd["latest_price"] = hd["latest_price"].map(lambda v: format_inr(v, 2))
                    hd["risk_contribution_pct"] = hd["risk_contribution_pct"].map(lambda v: format_pct(v, 1))
                    hd.columns = ["Symbol", "Company", "Sector", "Weight", "Allocated", "Price", "Shares", "Risk %"]
                    st.dataframe(hd, width="stretch", hide_index=True)

                with st.expander("Edit Preferences / Metadata"):
                    ec1, ec2, ec3 = st.columns(3)
                    new_name = ec1.text_input("Name", value=p_meta["name"], key="sp_edit_name")
                    new_sip = ec2.number_input("Monthly SIP (₹)", 0.0, 5_000_000.0, float(p_meta["monthly_sip"] or 0.0), key="sp_edit_sip")
                    new_yrs = ec3.number_input("Horizon (Years)", 1, 35, int(p_meta["horizon_years"] or 5), key="sp_edit_yrs")
                    new_desc = st.text_input("Description", value=p_meta.get("description") or "", key="sp_edit_desc")
                    if st.button("Update Portfolio", key="sp_update_btn"):
                        updated = update_portfolio_meta(sel_id, new_name, new_desc, new_sip, new_yrs, user_key=user_key)
                        if updated:
                            st.success("Portfolio updated!")
                            st.rerun()
                        else:
                            st.error("Portfolio not found or access denied.")

                act1, act2 = st.columns(2)
                with act1:
                    if not p_hold.empty:
                        csv_bytes = df_to_csv_bytes(p_hold, [f"Portfolio: {p_meta['name']}", f"Strategy: {p_meta['strategy']}", f"Source: NSE / Yahoo Finance"])
                        st.download_button("Export Holdings CSV", data=csv_bytes, file_name=f"portfolio_{sel_id}_holdings.csv", mime="text/csv", width="stretch")
                with act2:
                    if st.button("Delete Portfolio", type="secondary", width="stretch", key="sp_del_btn"):
                        deleted = delete_portfolio(sel_id, user_key=user_key)
                        if deleted:
                            st.warning(f"Deleted portfolio #{sel_id}.")
                            st.rerun()
                        else:
                            st.error("Portfolio not found or access denied.")

    with tab_cmp:
        if len(saved_df) < 2:
            st.info("Save at least 2 portfolios to compare them side by side.")
        else:
            id_map = {int(r["id"]): f"#{r['id']} — {r['name']}" for r in saved_df.to_dict(orient="records")}
            picked = st.multiselect("Select Portfolios to Compare", list(id_map.keys()), default=list(id_map.keys())[:3], format_func=lambda k: id_map[k], key="sp_cmp_ids")
            if picked:
                sub = saved_df[saved_df["id"].isin(picked)].copy()
                fig_c = go.Figure()
                fig_c.add_trace(go.Bar(x=sub["name"], y=sub["expected_return"].fillna(0) * 100, name="Est. Return %", marker_color=CHART_COLORS[0]))
                fig_c.add_trace(go.Bar(x=sub["name"], y=sub["expected_volatility"].fillna(0) * 100, name="Volatility %", marker_color=CHART_COLORS[2]))
                fig_c.update_layout(barmode="group")
                style_plotly_fig(fig_c, height=340, title="Saved Portfolio Comparison: Return vs Volatility (%)", y_title="Percentage (%)")
                st.plotly_chart(fig_c, width="stretch")
                st.dataframe(sub[["id", "name", "strategy", "risk_profile", "initial_capital", "expected_return", "expected_volatility", "sharpe_ratio", "health_score"]], width="stretch", hide_index=True)

    with tab_sims:
        sim_df = list_simulations(user_key=user_key)
        if sim_df.empty:
            st.info("No simulations logged yet. Run a **Walk-Forward Backtest** to log runs automatically.")
        else:
            st.dataframe(sim_df[["id", "sim_type", "name", "params_json", "summary_json", "created_at"]], width="stretch", hide_index=True)

    render_disclaimer()
