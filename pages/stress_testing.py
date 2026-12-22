"""Page 9: Stress Testing & Market Crash Simulator."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.formatters import format_inr, format_pct
from modules.stress_testing import (
    apply_stress_scenario,
    detect_historical_crises,
    replay_historical_crisis,
)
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
        "Stress Testing",
        "Simulate market-wide crashes, sector sell-offs, individual stock shocks, high-volatility regimes, and actual historical NIFTY 50 drawdowns.",
        badge="Scenario Lab",
    )

    ap = get_or_build_default_portfolio(bundle)
    if not ap:
        st.warning("Build a portfolio first on **Portfolio Builder**.")
        return

    res = ap["result"]
    aligned = ap["aligned_returns"]
    cap = ap["capital"]
    sector_map = bundle["sector_map"]
    bench_rets = bundle["bench_returns"]
    t = get_theme_tokens()

    tab_sim, tab_hist = st.tabs(["Interactive Shock Simulator", "Historical Crisis Replay"])

    with tab_sim:
        # Quick preset buttons
        p_cols = st.columns(5)
        if p_cols[0].button("Market -5%", width="stretch"):
            st.session_state["st_mkt_shock"] = -5
        if p_cols[1].button("Market -10%", width="stretch"):
            st.session_state["st_mkt_shock"] = -10
        if p_cols[2].button("Market -20%", width="stretch"):
            st.session_state["st_mkt_shock"] = -20
        if p_cols[3].button("Crash -30%", width="stretch"):
            st.session_state["st_mkt_shock"] = -30
        if p_cols[4].button("Reset All", width="stretch"):
            st.session_state["st_mkt_shock"] = 0
            st.session_state["st_bank_shock"] = 0
            st.session_state["st_it_shock"] = 0
            st.session_state["st_energy_shock"] = 0
            st.session_state["st_vol_mult"] = 1.0

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            mkt_shock = st.slider("NIFTY 50 Market Shock (%)", -50, 20, int(st.session_state.get("st_mkt_shock", -10)), key="st_mkt_shock") / 100.0
        with c2:
            bank_shock = st.slider("Banking / Financials Shock (%)", -50, 20, int(st.session_state.get("st_bank_shock", 0)), key="st_bank_shock") / 100.0
        with c3:
            it_shock = st.slider("IT / Technology Shock (%)", -50, 20, int(st.session_state.get("st_it_shock", 0)), key="st_it_shock") / 100.0
        with c4:
            energy_shock = st.slider("Oil, Gas & Energy Shock (%)", -50, 20, int(st.session_state.get("st_energy_shock", 0)), key="st_energy_shock") / 100.0

        s1, s2, s3 = st.columns([1.5, 1.5, 1])
        with s1:
            active_syms = [s for s, w in res.weights.items() if w > 1e-4]
            shock_sym = st.selectbox("Individual Stock Shock (optional)", ["None"] + active_syms, key="st_indiv_sym")
        with s2:
            indiv_shock = st.slider("Selected Stock Shock (%)", -60, 20, 0, key="st_indiv_val") / 100.0
        with s3:
            vol_mult = st.slider("Vol Stress Multiplier", 1.0, 2.5, float(st.session_state.get("st_vol_mult", 1.0)), step=0.1, key="st_vol_mult")
            beta_scale = st.checkbox("Scale market shock by stock Beta", value=True, key="st_beta_scale")

        sector_shocks = {}
        if bank_shock != 0:
            sector_shocks["Financial Services"] = bank_shock
        if it_shock != 0:
            sector_shocks["Information Technology"] = it_shock
        if energy_shock != 0:
            sector_shocks["Oil Gas & Consumable Fuels"] = energy_shock
            sector_shocks["Power"] = energy_shock * 0.6

        stock_shocks = {shock_sym: indiv_shock} if shock_sym != "None" and indiv_shock != 0 else {}

        out = apply_stress_scenario(
            res.weights, cap, sector_map, aligned, bench_rets,
            market_shock=mkt_shock,
            sector_shocks=sector_shocks,
            stock_shocks=stock_shocks,
            use_beta_scaling=beta_scale,
            vol_multiplier=vol_mult,
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_kpi_card("Initial Value", format_inr(out["initial_value"], 0), "Before shock")
        with k2:
            render_kpi_card("Est. Portfolio P&L", format_inr(out["estimated_pnl"], 0), format_pct(out["estimated_return_pct"], 2, signed=True), "neg" if out["estimated_pnl"] < 0 else "pos")
        with k3:
            render_kpi_card("Remaining Value", format_inr(out["remaining_value"], 0), f"vs NIFTY: {format_pct(out['relative_impact_pct'], 2, signed=True)}")
        with k4:
            render_kpi_card("Benchmark P&L", format_inr(out["benchmark_pnl"], 0), f"Shock: {format_pct(out['benchmark_shock_pct'], 1)}", "neg" if out["benchmark_pnl"] < 0 else "neutral")
        with k5:
            render_kpi_card("Vulnerability", f"{out['vulnerability_score']:.0f}/100", out["vulnerability_label"], "neg" if out["vulnerability_score"] >= 55 else ("warn" if out["vulnerability_score"] >= 25 else "pos"))

        c_l, c_r = st.columns(2)
        with c_l:
            sdf = out["stock_impact"]
            if not sdf.empty:
                fig_st = go.Figure(go.Bar(
                    x=sdf["Symbol"],
                    y=sdf["Estimated_PnL"],
                    marker_color=[t["negative"] if v < 0 else t["positive"] for v in sdf["Estimated_PnL"]],
                    text=[format_pct(v, 1, signed=True) for v in sdf["Shock_Pct"]],
                    textposition="outside",
                ))
                style_plotly_fig(fig_st, height=360, title="Stock-Level Impact (₹)", y_title="Estimated P&L (₹)")
                st.plotly_chart(fig_st, width="stretch")
        with c_r:
            secdf = out["sector_impact"]
            if not secdf.empty:
                fig_sec = go.Figure(go.Bar(
                    x=secdf["Estimated_PnL"],
                    y=secdf["Sector"],
                    orientation="h",
                    marker_color=[t["negative"] if v < 0 else t["positive"] for v in secdf["Estimated_PnL"]],
                ))
                style_plotly_fig(fig_sec, height=360, title="Sector-Level Impact (₹)", x_title="Estimated P&L (₹)")
                fig_sec.update_layout(hovermode="y unified", margin=dict(l=160, r=20, t=44, b=40))
                st.plotly_chart(fig_sec, width="stretch")

        if not sdf.empty:
            sd_disp = pd.DataFrame({
                "Symbol": sdf["Symbol"],
                "Sector": sdf["Sector"],
                "Weight": sdf["Weight"].map(lambda v: format_pct(v, 1)),
                "Beta": sdf["Beta"].map(lambda v: f"{v:.2f}"),
                "Shock": sdf["Shock_Pct"].map(lambda v: format_pct(v, 2, signed=True)),
                "Est. P&L (₹)": sdf["Estimated_PnL"].map(lambda v: format_inr(v, 0)),
                "Remaining (₹)": sdf["Remaining_Value"].map(lambda v: format_inr(v, 0)),
            })
            st.dataframe(sd_disp, width="stretch", hide_index=True)

    with tab_hist:
        crises = detect_historical_crises(bench_rets, min_drawdown=-0.06, top_n=6)
        if not crises:
            st.info("No major historical drawdowns (>6%) detected in the dataset.")
        else:
            sel_ep = st.selectbox("Select Historical Drawdown Episode", crises, format_func=lambda e: e["label"], key="st_ep")
            replay = replay_historical_crisis(res.weights, cap, bundle["returns_df"], bench_rets, sel_ep["start_date"], sel_ep["trough_date"])
            if replay:
                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    render_kpi_card("Portfolio Return", format_pct(replay["portfolio_return"], 2, signed=True), f"P&L: {format_inr(replay['portfolio_pnl'], 0)}", "neg" if replay["portfolio_return"] < 0 else "pos")
                with k2:
                    render_kpi_card("NIFTY 50 Return", format_pct(replay["benchmark_return"], 2, signed=True), f"Window: {replay['start_date']} → {replay['end_date']}", "neg")
                with k3:
                    render_kpi_card("Remaining Value", format_inr(replay["remaining_value"], 0), f"Initial: {format_inr(cap, 0)}")
                with k4:
                    render_kpi_card("Port vs Bench DD", format_pct(replay["portfolio_max_dd"], 1), f"NIFTY DD: {format_pct(replay['benchmark_max_dd'], 1)}", "warn")

                fig_rp = go.Figure()
                fig_rp.add_trace(go.Scatter(x=replay["port_curve"].index, y=replay["port_curve"], name="Active Portfolio", line=dict(color=t["accent"], width=2.2)))
                fig_rp.add_trace(go.Scatter(x=replay["bench_curve"].index, y=replay["bench_curve"], name="NIFTY 50", line=dict(color=t["muted"], width=1.8, dash="dash")))
                style_plotly_fig(fig_rp, height=360, title=f"Historical Replay: {replay['start_date']} to {replay['end_date']}", y_title="Portfolio Value (₹)")
                st.plotly_chart(fig_rp, width="stretch")

                sb = replay["stock_breakdown"].copy()
                sb["Weight"] = sb["Weight"].map(lambda v: format_pct(v, 1))
                sb["Period_Return"] = sb["Period_Return"].map(lambda v: format_pct(v, 2, signed=True))
                sb["Initial_Value"] = sb["Initial_Value"].map(lambda v: format_inr(v, 0))
                sb["PnL"] = sb["PnL"].map(lambda v: format_inr(v, 0))
                if replay.get("missing_symbols"):
                    st.warning(f"Excluded pre-IPO / unavailable holdings during this episode (weights renormalized): {', '.join(replay['missing_symbols'])}")
                if replay.get("partial_missing_symbols"):
                    st.caption(f"Note: Partial missing trading days forward-neutralized (0%) for: {', '.join(replay['partial_missing_symbols'])}")
                st.dataframe(sb, width="stretch", hide_index=True)

    render_disclaimer()
