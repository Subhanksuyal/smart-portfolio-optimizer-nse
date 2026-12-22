"""Page 7: AI Portfolio Insights (Explainable Portfolio Intelligence, What-If & Health Score)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from modules.explainability import (
    generate_portfolio_insights,
    leave_one_out_impact,
    run_sensitivity_analysis,
)
from modules.formatters import format_pct
from modules.health_score import compute_portfolio_health_score
from modules.risk_analysis import compute_asset_metrics, compute_portfolio_returns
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
        "AI Portfolio Insights",
        "Explainable, metric-grounded intelligence answering why stocks were selected/excluded, risk drivers, what-if removal impact, sensitivity analysis, and transparent Health Score.",
        badge="Explainable Analytics",
    )

    ap = get_or_build_default_portfolio(bundle)
    if not ap:
        st.warning("Build a portfolio first on **Portfolio Builder**.")
        return

    res = ap["result"]
    aligned = ap["aligned_returns"]
    mu = ap["expected_returns"]
    cov = ap["cov_df"]
    sector_map = bundle["sector_map"]
    eligible = ap["eligible_symbols"]
    rf = st.session_state["risk_free_rate"]
    t = get_theme_tokens()

    # Build full-eligible return/mu/cov references for excluded stocks
    full_rets = bundle["returns_df"][[s for s in eligible if s in bundle["returns_df"].columns]].dropna(how="all")
    from modules.return_estimation import estimate_expected_returns
    from modules.risk_analysis import compute_covariance_matrix
    full_mu = estimate_expected_returns(full_rets.tail(len(aligned)), method="Shrinkage (Bayes-Stein)", risk_free_rate=rf)
    full_mu.update(mu)

    insights = generate_portfolio_insights(
        res, full_rets.tail(len(aligned)), full_mu, cov, sector_map, eligible, risk_free_rate=rf
    )

    port_rets = compute_portfolio_returns(aligned, res.weights)
    pm = compute_asset_metrics(port_rets, bundle["bench_returns"], risk_free_rate=rf)
    hs = compute_portfolio_health_score(
        sharpe_ratio=res.sharpe_ratio,
        max_drawdown=pm["max_drawdown"],
        diversification=res.diversification,
        turnover=res.turnover,
        cost_pct_annual=res.estimated_cost_rate,
        volatility=res.expected_volatility,
    )

    # Portfolio Health Score banner
    st.subheader("Portfolio Health Score (Transparent Project-Defined Metric)")
    h1, h2 = st.columns([1.2, 2.8])
    with h1:
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=hs["total_score"],
                title={"text": f"Health Score ({hs['grade']})", "font": {"size": 14, "color": t["text"]}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": t["accent"]},
                    "steps": [
                        {"range": [0, 50], "color": "rgba(244,63,94,0.22)"},
                        {"range": [50, 65], "color": "rgba(245,158,11,0.22)"},
                        {"range": [65, 80], "color": "rgba(59,130,246,0.22)"},
                        {"range": [80, 100], "color": "rgba(16,185,129,0.25)"},
                    ],
                },
            )
        )
        fig_g.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)", font=dict(color=t["text"]))
        st.plotly_chart(fig_g, width="stretch")
    with h2:
        hs_rows = []
        for comp, w in hs["component_weights"].items():
            hs_rows.append({
                "Component": comp,
                "Weight": f"{w*100:.0f}%",
                "Score / 100": f"{hs['sub_scores'][comp]:.1f}",
                "Basis": hs["explanations"][comp],
            })
        st.dataframe(pd.DataFrame(hs_rows), width="stretch", hide_index=True)
        st.caption(f"*{hs['formula_text']}*")

    if hs["weaknesses"]:
        with st.expander("Identified Weaknesses & Improvement Suggestions", expanded=True):
            for w_txt in hs["weaknesses"]:
                st.warning(w_txt)

    st.divider()

    # Key Computed Insights Summary
    st.subheader("Key Computed Insights")
    for line in insights["summary"]:
        st.markdown(f"- {line}")
    for warn in insights["sector_warnings"]:
        st.warning(warn)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Why Selected & Weighted",
        "Why Excluded",
        "Leave-One-Out What-If",
        "Sensitivity Analysis",
    ])

    with tab1:
        sr_df = pd.DataFrame(insights["stock_reasons"])
        if not sr_df.empty:
            sr_disp = pd.DataFrame({
                "Symbol": sr_df["Symbol"],
                "Sector": sr_df["Sector"],
                "Weight": sr_df["Weight"].map(lambda v: format_pct(v, 2)),
                "Est. Ret": sr_df["Est_Return"].map(lambda v: format_pct(v, 1)),
                "Volatility": sr_df["Volatility"].map(lambda v: format_pct(v, 1)),
                "Sharpe": sr_df["Sharpe"].map(lambda v: f"{v:.2f}"),
                "Avg Corr": sr_df["Avg_Corr"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—"),
                "Risk Share": sr_df["Risk_Share"].map(lambda v: format_pct(v, 1)),
                "Quantitative Explanation": sr_df["Reason"],
            })
            st.dataframe(sr_disp, width="stretch", hide_index=True)

    with tab2:
        er_df = pd.DataFrame(insights["excluded_reasons"])
        if er_df.empty:
            st.info("All eligible stocks received non-negligible weight.")
        else:
            er_disp = pd.DataFrame({
                "Symbol": er_df["Symbol"],
                "Sector": er_df["Sector"],
                "Est. Ret": er_df["Est_Return"].map(lambda v: format_pct(v, 1)),
                "Volatility": er_df["Volatility"].map(lambda v: format_pct(v, 1)),
                "Sharpe": er_df["Sharpe"].map(lambda v: f"{v:.2f}"),
                "Reason Excluded": er_df["Exclusion_Reason"],
            })
            st.dataframe(er_disp, width="stretch", hide_index=True)

    with tab3:
        st.caption("How would portfolio return, volatility, and Sharpe change if each stock were removed and remaining weights renormalised?")
        loo_df = leave_one_out_impact(res.weights, mu, cov, risk_free_rate=rf)
        if not loo_df.empty:
            c_l, c_r = st.columns([1.3, 1])
            with c_l:
                ld = pd.DataFrame({
                    "Removed Stock": loo_df["Removed_Stock"],
                    "Orig. Weight": loo_df["Original_Weight"].map(lambda v: format_pct(v, 1)),
                    "Δ Return": loo_df["Delta_Return"].map(lambda v: format_pct(v, 2, signed=True)),
                    "Δ Vol": loo_df["Delta_Vol"].map(lambda v: format_pct(v, 2, signed=True)),
                    "New Sharpe": loo_df["New_Sharpe"].map(lambda v: f"{v:.3f}"),
                    "Δ Sharpe": loo_df["Delta_Sharpe"].map(lambda v: f"{v:+.3f}"),
                })
                st.dataframe(ld, width="stretch", hide_index=True)
            with c_r:
                fig_loo = go.Figure(go.Bar(
                    x=loo_df["Removed_Stock"],
                    y=loo_df["Delta_Sharpe"],
                    marker_color=[t["positive"] if v > 0 else t["negative"] for v in loo_df["Delta_Sharpe"]],
                ))
                style_plotly_fig(fig_loo, height=320, title="Sharpe Impact When Stock Removed (Δ Sharpe)", y_title="Δ Sharpe")
                st.plotly_chart(fig_loo, width="stretch")

    with tab4:
        st.caption("Measure how optimal risk, return, Sharpe, and diversification respond to changes in Risk-Free Rate and Max Stock Weight cap.")
        if st.button("Run Sensitivity Sweep", type="primary", key="ai_run_sens"):
            with st.spinner("Running sensitivity analysis..."):
                sens = run_sensitivity_analysis(
                    res.method, aligned, mu, cov, sector_map, ap["constraints"]
                )
            st.session_state["ai_sens_result"] = sens

        sens = st.session_state.get("ai_sens_result")
        if sens:
            s1, s2 = st.columns(2)
            with s1:
                rfs = sens["rf_sensitivity"]
                if not rfs.empty:
                    fig_rf = px.line(rfs, x=rfs["Risk_Free_Rate"] * 100, y=["Expected_Return", "Volatility"], markers=True)
                    style_plotly_fig(fig_rf, height=310, title="Sensitivity to Risk-Free Rate (%)", x_title="Risk-Free Rate (%)", y_title="Decimal Rate")
                    st.plotly_chart(fig_rf, width="stretch")
            with s2:
                mws = sens["max_weight_sensitivity"]
                if not mws.empty:
                    fig_mw = px.line(mws, x=mws["Max_Stock_Weight"] * 100, y=["Sharpe_Ratio", "Effective_N"], markers=True)
                    style_plotly_fig(fig_mw, height=310, title="Sensitivity to Max Stock Weight Cap (%)", x_title="Max Stock Weight (%)", y_title="Value")
                    st.plotly_chart(fig_mw, width="stretch")

    render_disclaimer()
