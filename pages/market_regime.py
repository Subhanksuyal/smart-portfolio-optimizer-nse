"""Page 8: Market Regime Analysis — causal rule-based vs walk-forward K-Means clustering."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from modules.formatters import format_pct
from modules.market_regime import (
    REGIME_COLORS,
    align_portfolio_regimes,
    analyze_portfolio_by_regime,
    compare_static_vs_adaptive,
    detect_regimes_kmeans_walkforward,
    detect_regimes_rule_based,
    summarize_aligned_regime_distribution,
)
from modules.optimizer import OptimizationConstraints, optimize_portfolio
from modules.risk_analysis import compute_portfolio_returns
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
        "Market Regime Analysis",
        "Classify historical Bull, Bear, Sideways, and High-Volatility regimes causally (no look-ahead bias) using technical rules and walk-forward K-Means clustering.",
        badge="Causal Regime Detection",
    )

    bench_df = bundle["bench_df"]
    ap = get_or_build_default_portfolio(bundle)
    t = get_theme_tokens()

    c1, c2, c3 = st.columns(3)
    with c1:
        vol_pct = st.slider("High-Vol Percentile Threshold", 65, 95, 80, key="mr_vpct") / 100.0
    with c2:
        ret_win = st.selectbox("Rolling Return Window (days)", [42, 63, 126], index=1, key="mr_rwin")
    with c3:
        method_view = st.radio("Active Regime Classifier", ["Rule-Based", "K-Means (Walk-Forward)"], horizontal=True, key="mr_method")

    reg_df = detect_regimes_rule_based(bench_df, vol_percentile=vol_pct, ret_window=ret_win)
    reg_df = detect_regimes_kmeans_walkforward(reg_df, min_train_days=252, refit_step=63)
    regime_col = "Regime_Rule" if method_view == "Rule-Based" else "Regime_KMeans"

    # Latest detected regime KPIs
    latest_rule = str(reg_df["Regime_Rule"].iloc[-1])
    latest_km = str(reg_df["Regime_KMeans"].iloc[-1])
    latest_vol = float(reg_df["Roll_Vol"].iloc[-1])
    latest_rret = float(reg_df["Roll_Return"].iloc[-1])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Rule-Based Regime", latest_rule, "Causal indicator model", {"Bull": "pos", "Bear": "neg", "High-Volatility": "warn"}.get(latest_rule, "neutral"))
    with k2:
        render_kpi_card("K-Means Regime", latest_km, "Walk-forward fitted", {"Bull": "pos", "Bear": "neg", "High-Volatility": "warn"}.get(latest_km, "neutral"))
    with k3:
        render_kpi_card("30D Rolling Vol", format_pct(latest_vol, 1), f"Threshold: {format_pct(float(reg_df['Vol_Threshold'].iloc[-1]), 1)}", "warn" if latest_vol > 0.16 else "neutral")
    with k4:
        render_kpi_card(f"{ret_win}D Rolling Return", format_pct(latest_rret, 2, signed=True), "NIFTY 50 trend", "pos" if latest_rret >= 0 else "neg")

    # Regime Timeline Chart
    fig_tl = go.Figure()
    fig_tl.add_trace(go.Scatter(x=reg_df["Date"], y=reg_df["Adj Close"], mode="lines", name="NIFTY 50", line=dict(color=t["muted"], width=1.4)))
    for label, colr in REGIME_COLORS.items():
        sub = reg_df[reg_df[regime_col] == label]
        if not sub.empty:
            fig_tl.add_trace(
                go.Scatter(
                    x=sub["Date"],
                    y=sub["Adj Close"],
                    mode="markers",
                    name=label,
                    marker=dict(color=colr, size=4.5, opacity=0.85),
                )
            )
    style_plotly_fig(fig_tl, height=400, title=f"NIFTY 50 Historical Regime Timeline ({method_view})", y_title="Index Level")
    fig_tl.update_layout(hovermode="x unified")
    st.plotly_chart(fig_tl, width="stretch")
    full_start = pd.Timestamp(reg_df["Date"].min()).strftime("%Y-%m-%d")
    full_end = pd.Timestamp(reg_df["Date"].max()).strftime("%Y-%m-%d")
    st.caption(
        f"Full benchmark history: {full_start} to {full_end} ({len(reg_df):,} trading sessions). "
        "Portfolio breakdown charts below use only dates aligned with the active portfolio."
    )

    # Regime Breakdown + Comparison (aligned to identical portfolio evaluation window)
    if ap:
        port_rets = compute_portfolio_returns(ap["aligned_returns"], ap["result"].weights)
        aligned_reg = align_portfolio_regimes(port_rets, reg_df, regime_col=regime_col)
        dist_df = summarize_aligned_regime_distribution(aligned_reg, regime_col=regime_col)
        r_tbl = analyze_portfolio_by_regime(port_rets, reg_df, regime_col=regime_col, risk_free_rate=st.session_state["risk_free_rate"])
        aligned_label = ""
        if not aligned_reg.empty:
            aligned_start = pd.Timestamp(aligned_reg.index.min()).strftime("%Y-%m-%d")
            aligned_end = pd.Timestamp(aligned_reg.index.max()).strftime("%Y-%m-%d")
            aligned_label = f"{aligned_start} to {aligned_end} ({len(aligned_reg):,} aligned sessions)"

        c_l, c_r = st.columns([1.6, 1])
        with c_l:
            st.subheader("Portfolio Performance by Regime")
            if aligned_label:
                st.caption(f"Aligned evaluation period: {aligned_label}.")
            if not r_tbl.empty:
                rd = pd.DataFrame({
                    "Regime": r_tbl["Regime"],
                    "Days": r_tbl["Days"],
                    "% Time": r_tbl["Pct_of_Time"].map(lambda v: format_pct(v, 1)),
                    "Port Ann. Ret": r_tbl["Port_Ann_Return"].map(lambda v: format_pct(v, 1, signed=True)),
                    "NIFTY Ann. Ret": r_tbl["Bench_Ann_Return"].map(lambda v: format_pct(v, 1, signed=True)),
                    "Port Vol": r_tbl["Port_Vol"].map(lambda v: format_pct(v, 1)),
                    "Sharpe": r_tbl["Port_Sharpe"].map(lambda v: f"{v:.2f}"),
                    "Max DD": r_tbl["Port_Max_DD"].map(lambda v: format_pct(v, 1)),
                })
                st.dataframe(rd, width="stretch", hide_index=True)
                shown_regimes = set(r_tbl["Regime"])
                omitted = dist_df[~dist_df["Regime"].isin(shown_regimes)]
                if not omitted.empty:
                    parts = [f"{row['Regime']} ({int(row['Days'])}d)" for _, row in omitted.iterrows()]
                    st.caption(
                        "Excluded from performance ratios (requires ≥5 sessions and excludes 'Insufficient History'): "
                        + ", ".join(parts)
                        + ". Included in the distribution chart so shares sum to 100%."
                    )
            elif aligned_reg.empty:
                st.info("No overlapping dates between the active portfolio and benchmark regime series.")
            else:
                st.info("No regime has at least 5 aligned sessions to compute annualized performance ratios.")
        with c_r:
            if not dist_df.empty:
                fig_p = px.pie(
                    dist_df,
                    names="Regime",
                    values="Days",
                    hole=0.45,
                    color="Regime",
                    color_discrete_map=REGIME_COLORS,
                    category_orders={"Regime": list(dist_df["Regime"])},
                )
                fig_p.update_traces(
                    textposition="inside",
                    texttemplate="%{percent:.1%}",
                    hovertemplate="<b>%{label}</b><br>Days: %{value}<br>Share: %{percent:.2%}<extra></extra>",
                )
                style_plotly_fig(fig_p, height=290, title="Time Spent in Each Regime (Aligned Window)")
                st.plotly_chart(fig_p, width="stretch")
                st.caption(f"Aligned evaluation period: {aligned_label}.")

        # Static vs Adaptive Regime-Aware Comparison
        st.subheader("Static vs Regime-Adaptive Allocation Strategy")
        st.caption("Uses regime observed at close of day **t-1** to switch into a Minimum-Variance defensive tilt during Bear / High-Volatility periods (zero look-ahead).")
        mv_res = optimize_portfolio(
            "Minimum Variance",
            ap["aligned_returns"],
            ap["expected_returns"],
            ap["cov_df"],
            sector_map=bundle["sector_map"],
            constraints=OptimizationConstraints(max_stock_weight=0.25, max_sector_weight=0.40),
        )
        if mv_res.success:
            def_rets = compute_portfolio_returns(ap["aligned_returns"], mv_res.weights)
            tot_bps = st.session_state["brokerage_bps"] + st.session_state["statutory_cost_bps"] + st.session_state["slippage_bps"]
            cmp = compare_static_vs_adaptive(
                port_rets,
                def_rets,
                reg_df,
                regime_col=regime_col,
                cost_bps=tot_bps,
                risk_free_rate=st.session_state["risk_free_rate"],
            )
            if not cmp["curves"].empty:
                fig_ad = go.Figure()
                for col_name, lbl, colr in [
                    ("Static_Portfolio", "Static Portfolio", "#3b82f6"),
                    ("Defensive_Portfolio", "Min-Var Defensive", "#f59e0b"),
                    ("Adaptive_Strategy", "Adaptive (Regime-Aware, Net)", t["accent"]),
                ]:
                    fig_ad.add_trace(go.Scatter(x=cmp["curves"].index, y=cmp["curves"][col_name] * 100, mode="lines", name=lbl, line=dict(color=colr, width=2)))
                style_plotly_fig(fig_ad, height=350, title="Cumulative Growth: Static vs Adaptive Strategy (Base = 100)", y_title="Indexed Value")
                st.plotly_chart(fig_ad, width="stretch")

                md = cmp["metrics"].copy()
                md["CAGR"] = md["CAGR"].map(lambda v: format_pct(v, 2, signed=True))
                md["Volatility"] = md["Volatility"].map(lambda v: format_pct(v, 2))
                md["Sharpe"] = md["Sharpe"].map(lambda v: f"{v:.2f}")
                md["Max_DD"] = md["Max_DD"].map(lambda v: format_pct(v, 2))
                st.dataframe(md, width="stretch", hide_index=True)

    render_disclaimer()
