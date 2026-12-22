"""Page 12: Smart Portfolio Rebalancing & Drift Simulator."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.formatters import format_inr, format_pct
from modules.rebalancing import simulate_drifted_values, simulate_rebalancing
from modules.ui_components import (
    get_or_build_default_portfolio,
    get_theme_tokens,
    render_disclaimer,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)


def render(bundle: Dict) -> None:
    render_page_header(
        "Portfolio Rebalancing",
        "Track weight drift between target allocations and simulated current holdings, calculate buy/sell adjustments, trading costs, and pre/post risk.",
        badge="Simulation Only",
    )

    ap = get_or_build_default_portfolio(bundle)
    if not ap:
        st.warning("Build a portfolio first on **Portfolio Builder**.")
        return

    res = ap["result"]
    cap = ap["capital"]
    aligned = ap["aligned_returns"]
    target_w = {s: w for s, w in res.weights.items() if w > 1e-4}
    t = get_theme_tokens()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        rebal_mode = st.selectbox("Rebalancing Rule", ["Threshold-Based", "Monthly", "Quarterly"], index=0, key="rb_mode")
    with c2:
        drift_band = st.slider("Drift Threshold Band (%)", 1.0, 10.0, 3.0, step=0.5, key="rb_band") / 100.0
    with c3:
        drift_days = st.slider("Simulate Drift Using Past Days", 21, 252, 126, step=21, key="rb_days")
    with c4:
        cost_bps = st.number_input("Trading Cost (bps)", 0.0, 100.0, float(ap["constraints"].transaction_cost_bps), step=1.0, key="rb_bps")

    use_custom = st.checkbox("Edit current holding values manually?", value=False, key="rb_manual")
    sim_vals = simulate_drifted_values(target_w, cap, aligned, drift_days=drift_days)

    if use_custom:
        st.caption("Adjust simulated current market values (₹) for each holding:")
        custom_vals = {}
        cols = st.columns(3)
        for i, (sym, v) in enumerate(sorted(sim_vals.items())):
            with cols[i % 3]:
                custom_vals[sym] = st.number_input(f"{sym} (₹)", min_value=0.0, value=round(float(v), 0), step=1000.0, key=f"rb_val_{sym}")
        current_vals = custom_vals
    else:
        current_vals = sim_vals

    out = simulate_rebalancing(
        target_w, current_vals, bundle["latest_prices"], bundle["sector_map"],
        returns_df=aligned, cost_bps=cost_bps, mode=rebal_mode, drift_threshold_pct=drift_band,
    )
    if "error" in out:
        st.error(out["error"])
        return

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Current Portfolio Value", format_inr(out["total_value"], 0), f"vs initial {format_inr(cap, 0)}")
    with k2:
        render_kpi_card("Max Abs. Drift", format_pct(out["max_abs_drift"], 2), f"Band: ±{drift_band*100:.1f}%", "warn" if out["needs_rebalance"] else "pos")
    with k3:
        status_txt = "REBALANCE RECOMMENDED" if out["needs_rebalance"] else "WITHIN BAND (HOLD)"
        render_kpi_card("Trigger Status", "Trigger" if out["needs_rebalance"] else "Hold", status_txt, "warn" if out["needs_rebalance"] else "pos")
    with k4:
        tgt_to = out.get("target_one_way_turnover", out["one_way_turnover"])
        render_kpi_card("Executed Turnover", format_pct(out["one_way_turnover"], 2), f"Full target: {format_pct(tgt_to, 2)} | Traded: {format_inr(out['total_traded_value'], 0)}")
    with k5:
        cash_res = out.get("residual_cash_after_shares_and_cost", 0.0)
        render_kpi_card("Est. Trading Cost", format_inr(out["total_est_cost"], 0), f"Cash Δ: {format_inr(cash_res, 0)}")

    tbl = out["table"]
    fig_rb = go.Figure()
    fig_rb.add_trace(go.Bar(x=tbl["Symbol"], y=tbl["Target_Weight"] * 100, name="Target Weight %", marker_color=t["accent"]))
    fig_rb.add_trace(go.Bar(x=tbl["Symbol"], y=tbl["Current_Weight"] * 100, name="Current Drifted %", marker_color="#f59e0b"))
    fig_rb.update_layout(barmode="group")
    style_plotly_fig(fig_rb, height=350, title="Target vs Current Drifted Portfolio Weights (%)", y_title="Weight (%)")
    st.plotly_chart(fig_rb, width="stretch")

    st.subheader("Simulated Rebalancing Trade Sheet (No Real Trades Executed)")
    disp = pd.DataFrame({
        "Symbol": tbl["Symbol"],
        "Target %": tbl["Target_Weight"].map(lambda v: format_pct(v, 2)),
        "Current %": tbl["Current_Weight"].map(lambda v: format_pct(v, 2)),
        "Drift %": tbl["Drift"].map(lambda v: format_pct(v, 2, signed=True)),
        "Current (₹)": tbl["Current_Value"].map(lambda v: format_inr(v, 0)),
        "Target (₹)": tbl["Target_Value"].map(lambda v: format_inr(v, 0)),
        "Trade (₹)": tbl["Trade_Amount"].map(lambda v: format_inr(v, 0)),
        "Est. Shares Δ": tbl["Est_Shares_Delta"],
        "Action": tbl["Action"],
        "Est. Cost (₹)": tbl["Est_Trading_Cost"].map(lambda v: format_inr(v, 0)),
    })
    st.dataframe(disp, width="stretch", hide_index=True)

    # Risk Before vs After
    if out["risk_before"] and out["risk_after"]:
        st.subheader("Risk Metrics Before vs After Simulated Rebalancing")
        rb, ra = out["risk_before"], out["risk_after"]
        cmp_r = pd.DataFrame([
            {"Metric": "Annualised Volatility", "Before (Drifted)": format_pct(rb["volatility"], 2), "After (Rebalanced)": format_pct(ra["volatility"], 2)},
            {"Metric": "Stock HHI (Concentration)", "Before (Drifted)": f"{rb['hhi_stock']:.1f}", "After (Rebalanced)": f"{ra['hhi_stock']:.1f}"},
            {"Metric": "Max Sector Weight", "Before (Drifted)": format_pct(rb["max_sector"], 2), "After (Rebalanced)": format_pct(ra["max_sector"], 2)},
            {"Metric": "Diversification Ratio", "Before (Drifted)": f"{rb['div_ratio']:.3f}x", "After (Rebalanced)": f"{ra['div_ratio']:.3f}x"},
        ])
        st.dataframe(cmp_r, width="stretch", hide_index=True)

    render_disclaimer()
