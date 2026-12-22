"""Page 11: SIP & Wealth Simulator (Deterministic, Inflation, Step-Up, XIRR, Historical Replay & Block Bootstrap)."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.formatters import format_inr, format_pct
from modules.risk_analysis import compute_portfolio_returns
from modules.ui_components import (
    get_or_build_default_portfolio,
    get_theme_tokens,
    render_disclaimer,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)
from modules.wealth import (
    compare_sip_scenarios,
    replay_historical_sip,
    simulate_block_bootstrap,
    simulate_sip_wealth,
)


def render(bundle: Dict) -> None:
    render_page_header(
        "SIP & Wealth Simulator",
        "Model lump-sum, monthly SIP, annual step-up, inflation-adjusted wealth, exact XIRR, historical NIFTY/portfolio replay, and block-bootstrap uncertainty bands.",
        badge="Wealth Lab",
    )

    ap = get_or_build_default_portfolio(bundle)
    t = get_theme_tokens()

    tab_det, tab_hist, tab_cmp = st.tabs([
        "SIP & Step-Up Projection",
        "Historical Replay & Block Bootstrap",
        "Compare SIP Amounts & Durations",
    ])

    with tab_det:
        c1, c2, c3 = st.columns(3)
        with c1:
            init_inv = st.number_input("Initial Lump-Sum (₹)", 0.0, 50_000_000.0, float(ap["capital"] if ap else 100000.0), step=25000.0, key="sip_init")
            monthly_sip = st.number_input("Monthly SIP (₹)", 0.0, 2_000_000.0, float(ap["monthly_sip"] if ap else 15000.0), step=1000.0, key="sip_mo")
        with c2:
            years = st.slider("Investment Duration (Years)", 1, 35, int(max(5, ap["horizon_years"] if ap else 10)), key="sip_yrs")
            step_up = st.slider("Annual SIP Step-Up (%)", 0, 25, 10, key="sip_step") / 100.0
        with c3:
            ann_ret = st.slider("Hypothetical Annual Return (%)", -20.0, 25.0, 12.0, step=0.5, key="sip_ret") / 100.0
            infl = st.slider("Assumed Inflation (%)", 0.0, 12.0, float(st.session_state["inflation_rate"] * 100), step=0.5, key="sip_infl") / 100.0
        timing_lbl = st.radio(
            "SIP Contribution Timing",
            ["End of month (ordinary annuity)", "Start of month (annuity due)"],
            horizontal=True,
            key="sip_timing",
        )
        timing_code = "start" if timing_lbl.startswith("Start") else "end"

        sim = simulate_sip_wealth(init_inv, monthly_sip, step_up, years, ann_ret, infl, timing=timing_code)

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_kpi_card("Total Invested", format_inr(sim["total_invested"], 0), f"Compact: {format_inr(sim['total_invested'], compact=True)}")
        with k2:
            render_kpi_card("Estimated Gain / Loss", format_inr(sim["estimated_gain"], 0), f"Multiple: {sim['wealth_multiple']:.2f}x", "pos" if sim["estimated_gain"] >= 0 else "neg")
        with k3:
            render_kpi_card("Nominal Future Value", format_inr(sim["future_value"], 0), f"Compact: {format_inr(sim['future_value'], compact=True)}", "pos" if sim["estimated_gain"] >= 0 else "neg")
        with k4:
            render_kpi_card("Inflation-Adjusted FV", format_inr(sim["inflation_adjusted_fv"], 0), f"Today's purchasing power (@{infl*100:.1f}%)", "neutral")
        with k5:
            xirr_s = format_pct(sim["xirr"], 2) if sim["xirr"] is not None else "N/A"
            render_kpi_card("XIRR", xirr_s, "Exact cash-flow return", "pos" if (sim["xirr"] or 0) >= 0 else "neg", "XIRR")

        if ann_ret < 0:
            st.warning(f"Bear-market stress scenario active ({ann_ret*100:.1f}% p.a.). Estimated ending value is below total invested capital.")

        sched = sim["schedule"]
        fig_w = go.Figure()
        fig_w.add_trace(go.Bar(x=sched["Year"], y=sched["Total_Invested"], name="Total Invested", marker_color="#3b82f6"))
        fig_w.add_trace(go.Bar(x=sched["Year"], y=sched["Estimated_Gain"], name="Estimated Gain / Loss", marker_color=t["accent"] if ann_ret >= 0 else t["negative"]))
        fig_w.add_trace(go.Scatter(x=sched["Year"], y=sched["Inflation_Adjusted_Value"], mode="lines+markers", name="Inflation-Adjusted Value", line=dict(color="#f59e0b", width=2.2)))
        fig_w.update_layout(barmode="relative" if ann_ret < 0 else "stack")
        style_plotly_fig(fig_w, height=390, title="Investment vs Wealth Growth Over Time", x_title="Year", y_title="Value (₹)")
        st.plotly_chart(fig_w, width="stretch")

        # Authoritative Indian Equity Capital-Gains Tax Estimator (FIFO per installment)
        from modules.wealth import estimate_indian_sip_tax_fifo
        with st.expander("Indian Equity Capital-Gains Tax Estimator (FIFO Per-Installment STCG / LTCG)", expanded=True):
            tc1, tc2, tc3, tc4 = st.columns(4)
            ltcg_r = tc1.number_input("LTCG Rate % (>12M)", 0.0, 30.0, 12.5, step=0.5, key="sip_ltcg_r") / 100.0
            stcg_r = tc2.number_input("STCG Rate % (≤12M)", 0.0, 40.0, 20.0, step=0.5, key="sip_stcg_r") / 100.0
            ltcg_ex = tc3.number_input("LTCG Exemption (₹/FY)", 0.0, 500000.0, 125000.0, step=25000.0, key="sip_ltcg_ex")
            inc_cess = tc4.checkbox("Include 4% H&E Cess", value=True, key="sip_inc_cess")
            tax_out = estimate_indian_sip_tax_fifo(
                sim["contribution_lots"],
                stcg_rate=stcg_r,
                ltcg_rate=ltcg_r,
                ltcg_exemption=ltcg_ex,
                include_cess=inc_cess,
            )

            tk1, tk2, tk3, tk4, tk5 = st.columns(5)
            with tk1:
                render_kpi_card("FIFO Lots Split", f"{tax_out['ltcg_lots']} LT / {tax_out['stcg_lots']} ST", ">12M LTCG vs ≤12M STCG")
            with tk2:
                render_kpi_card("STCG Tax (≤12M)", format_inr(tax_out["stcg_tax"], 0), f"Taxable: {format_inr(tax_out['taxable_stcg'], 0)}", "warn" if tax_out["stcg_tax"] > 0 else "neutral")
            with tk3:
                render_kpi_card("LTCG Tax (>12M)", format_inr(tax_out["ltcg_tax"], 0), f"Exemption: {format_inr(tax_out['exemption_used'], 0)}", "warn" if tax_out["ltcg_tax"] > 0 else "neutral")
            with tk4:
                render_kpi_card("Total Tax (+Cess)", format_inr(tax_out["estimated_tax"], 0), f"Cess: {format_inr(tax_out['cess'], 0)} | Eff: {format_pct(tax_out['effective_tax_rate_on_gain'], 1)}", "warn")
            with tk5:
                render_kpi_card("Post-Tax Future Value", format_inr(tax_out["post_tax_value"], 0), f"Post-tax gain: {format_inr(tax_out['post_tax_gain'], 0)}", "pos" if tax_out["post_tax_gain"] >= 0 else "neg")
            st.caption(f"*{tax_out['notes']} Assumes single lump-sum redemption at horizon end (no annual tax-gain harvesting).*")

        st.subheader("Year-by-Year Wealth Schedule")
        sd = pd.DataFrame({
            "Year": sched["Year"],
            "Monthly SIP": sched["Monthly_SIP"].map(lambda v: format_inr(v, 0)),
            "Annual Contrib.": sched["Annual_Contribution"].map(lambda v: format_inr(v, 0)),
            "Total Invested": sched["Total_Invested"].map(lambda v: format_inr(v, 0)),
            "Est. Gain": sched["Estimated_Gain"].map(lambda v: format_inr(v, 0)),
            "Nominal Value": sched["Nominal_Value"].map(lambda v: format_inr(v, 0)),
            "Real Value (Infl. Adj.)": sched["Inflation_Adjusted_Value"].map(lambda v: format_inr(v, 0)),
        })
        st.dataframe(sd, width="stretch", hide_index=True)

    with tab_hist:
        src_choice = st.radio("Return Series for Historical Replay & Bootstrap", ["Active Portfolio", "NIFTY 50 Benchmark"], horizontal=True, key="sip_src")
        if src_choice == "Active Portfolio" and ap:
            daily_s = compute_portfolio_returns(ap["aligned_returns"], ap["result"].weights)
        else:
            daily_s = bundle["bench_returns"]

        h1, h2, h3 = st.columns(3)
        r_init = h1.number_input("Replay Lump-Sum (₹)", 0.0, 10_000_000.0, 50000.0, step=10000.0, key="hr_init")
        r_sip = h2.number_input("Replay Monthly SIP (₹)", 0.0, 500_000.0, 10000.0, step=2500.0, key="hr_sip")
        r_step = h3.slider("Annual Anniversary Step-Up %", 0, 20, 0, key="hr_step") / 100.0

        rep = replay_historical_sip(daily_s, r_init, r_sip, r_step)
        if rep:
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Actual Invested", format_inr(rep["total_invested"], 0), f"{rep['start_date']} → {rep['end_date']}")
            with k2:
                render_kpi_card("Actual Final Value", format_inr(rep["final_value"], 0), f"Compact: {format_inr(rep['final_value'], compact=True)}", "pos" if rep["gain"] >= 0 else "neg")
            with k3:
                render_kpi_card("Total Gain / Loss", format_inr(rep["gain"], 0), format_pct(rep["return_pct"], 2, signed=True), "pos" if rep["gain"] >= 0 else "neg")
            with k4:
                render_kpi_card("Historical XIRR", format_pct(rep["xirr"], 2) if rep["xirr"] is not None else "N/A", src_choice, "pos" if (rep["xirr"] or 0) >= 0 else "neg", "XIRR")

            fig_rep = go.Figure()
            hdf = rep["history"]
            fig_rep.add_trace(go.Scatter(x=hdf.index, y=hdf["Invested"], name="Cumulative Invested", line=dict(color="#3b82f6", width=1.8, dash="dash")))
            fig_rep.add_trace(go.Scatter(x=hdf.index, y=hdf["Portfolio_Value"], name=f"{src_choice} Value", line=dict(color=t["accent"], width=2.4), fill="tonexty", fillcolor=t["accent_soft"]))
            style_plotly_fig(fig_rep, height=340, title=f"Historical SIP Replay on {src_choice}", y_title="Value (₹)")
            st.plotly_chart(fig_rep, width="stretch")

        st.divider()
        st.subheader("Historical Block-Bootstrap Uncertainty Bands")
        b1, b2, b3 = st.columns(3)
        bs_years = b1.slider("Projection Horizon (Years)", 3, 25, 10, key="bs_yrs")
        bs_sims = b2.slider("Bootstrap Paths", 100, 1000, 300, step=100, key="bs_sims")
        bs_seed = int(b3.number_input("Random Seed (Reproducible)", min_value=0, max_value=999999, value=42, step=1, key="bs_seed"))
        bs = simulate_block_bootstrap(
            daily_s, r_init, r_sip, r_step, bs_years,
            n_simulations=bs_sims,
            inflation_rate=st.session_state["inflation_rate"],
            seed=bs_seed,
        )
        if bs:
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                render_kpi_card("Severe Downside (P5)", format_inr(bs["severe_p5_fv"], 0), f"Worst path: {format_inr(bs['worst_path_fv'], compact=True)}", "neg" if bs["severe_p5_fv"] < bs["final_invested"] else "warn")
            with k2:
                render_kpi_card("Pessimistic (P10)", format_inr(bs["pessimistic_fv"], 0), "10th percentile", "warn")
            with k3:
                render_kpi_card("Median (P50)", format_inr(bs["median_fv"], 0), "50th percentile", "pos")
            with k4:
                render_kpi_card("Optimistic (P90)", format_inr(bs["optimistic_fv"], 0), "90th percentile", "pos")
            with k5:
                render_kpi_card(
                    "Prob. of Loss / Beat Infl.",
                    f"{format_pct(bs['prob_loss'], 1)} loss",
                    f"Beat infl.: {format_pct(bs['prob_beat_inflation'], 1)}",
                    "neg" if bs["prob_loss"] > 0.15 else "pos",
                )

            bdf = bs["bands"]
            fig_bs = go.Figure()
            fig_bs.add_trace(go.Scatter(x=bdf["Year"], y=bdf["P90_Optimistic"], name="P90 Optimistic", line=dict(color=t["positive"], width=1.6)))
            fig_bs.add_trace(go.Scatter(x=bdf["Year"], y=bdf["P10_Pessimistic"], name="P10 Pessimistic", fill="tonexty", fillcolor="rgba(20,184,166,0.14)", line=dict(color=t["warning"], width=1.6)))
            fig_bs.add_trace(go.Scatter(x=bdf["Year"], y=bdf["P5_Severe"], name="P5 Severe Downside", line=dict(color=t["negative"], width=1.2, dash="dash")))
            fig_bs.add_trace(go.Scatter(x=bdf["Year"], y=bdf["P50_Median"], name="P50 Median", line=dict(color=t["accent"], width=2.8)))
            fig_bs.add_trace(go.Scatter(x=bdf["Year"], y=bdf["Real_Median"], name="Real Median (Infl. Adj.)", line=dict(color="#8b5cf6", width=1.8, dash="dot")))
            style_plotly_fig(fig_bs, height=370, title=f"Block-Bootstrap Wealth Fan ({bs_sims} paths, 21-day blocks, seed={bs_seed})", x_title="Year", y_title="Portfolio Value (₹)")
            st.plotly_chart(fig_bs, width="stretch")

    with tab_cmp:
        st.caption("Compare final wealth across different monthly SIP amounts and investment horizons.")
        cmp_base_sip = monthly_sip
        if cmp_base_sip <= 0:
            cmp_base_sip = 10000.0
            st.info("Monthly SIP is set to ₹0 — showing comparison scenarios centered around a ₹10,000/month reference.")
        cmp_df = compare_sip_scenarios(
            init_inv,
            cmp_base_sip,
            years,
            ann_ret,
            step_up,
        )
        piv = cmp_df.pivot(index="Monthly_SIP", columns="Years", values="Future_Value")
        fig_hm = px.imshow(
            piv / 1e5,
            text_auto=".1f",
            color_continuous_scale="Tealgrn",
            aspect="auto",
            labels=dict(x="Years", y="Monthly SIP (₹)", color="FV (₹ Lakhs)"),
        )
        style_plotly_fig(fig_hm, height=340, title=f"Projected Future Value Matrix (₹ Lakhs @ {ann_ret*100:.1f}% p.a.)")
        fig_hm.update_layout(hovermode="closest")
        st.plotly_chart(fig_hm, width="stretch")

        cd = cmp_df.copy()
        cd["Monthly_SIP"] = cd["Monthly_SIP"].map(lambda v: format_inr(v, 0))
        cd["Total_Invested"] = cd["Total_Invested"].map(lambda v: format_inr(v, 0))
        cd["Estimated_Gain"] = cd["Estimated_Gain"].map(lambda v: format_inr(v, 0))
        cd["Future_Value"] = cd["Future_Value"].map(lambda v: format_inr(v, 0))
        cd["Wealth_Multiple"] = cd["Wealth_Multiple"].map(lambda v: f"{v:.2f}x")
        st.dataframe(cd, width="stretch", hide_index=True)

    render_disclaimer()
