"""Page 6: Risk Analytics — metrics, correlation/covariance heatmaps, risk contribution, drawdown & VaR/CVaR."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from modules.formatters import format_inr, format_pct
from modules.risk_analysis import (
    compute_asset_metrics,
    compute_correlation_matrix,
    compute_covariance_matrix,
    compute_max_drawdown,
    compute_portfolio_returns,
    compute_risk_contributions,
    compute_var_cvar,
)
from modules.ui_components import (
    CHART_COLORS,
    get_or_build_default_portfolio,
    get_theme_tokens,
    render_disclaimer,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)


def render(bundle: Dict) -> None:
    render_page_header(
        "Risk Analytics",
        "Comprehensive risk decomposition, correlation & covariance heatmaps, VaR/CVaR tail risk, drawdown analysis, and sector concentration.",
        badge="Risk Diagnostics",
    )

    ap = get_or_build_default_portfolio(bundle)
    if not ap:
        st.warning("Build a portfolio first on **Portfolio Builder**.")
        return

    res = ap["result"]
    aligned = ap["aligned_returns"]
    cap = ap["capital"]
    rf = st.session_state["risk_free_rate"]
    t = get_theme_tokens()

    active_syms = [s for s, w in res.weights.items() if w > 1e-4 and s in aligned.columns]
    w_vec = np.array([res.weights[s] for s in active_syms], dtype=float)
    w_vec = w_vec / w_vec.sum()

    cov_method = st.radio("Covariance Estimator", ["Ledoit-Wolf", "Sample"], horizontal=True, key="ra_cov_m")
    cov_df = compute_covariance_matrix(aligned[active_syms], method=cov_method, annualize=True)
    corr_df = compute_correlation_matrix(aligned[active_syms])
    port_rets = compute_portfolio_returns(aligned, res.weights)
    bench_rets = bundle["bench_returns"].reindex(port_rets.index).dropna()
    pm = compute_asset_metrics(port_rets, bench_rets, risk_free_rate=rf)
    max_dd, dd_series, peak_dt, trough_dt = compute_max_drawdown(port_rets)
    var95_h, cvar95_h = compute_var_cvar(port_rets, 0.95, "historical")
    var95_p, cvar95_p = compute_var_cvar(port_rets, 0.95, "parametric")
    rc_df = compute_risk_contributions(w_vec, cov_df.values, active_syms)

    # Top KPI cards
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card("Ann. Volatility", format_pct(pm["annual_volatility"], 2), f"Daily σ: {format_pct(pm['annual_volatility']/np.sqrt(252), 2)}", "warn", "Volatility")
    with c2:
        render_kpi_card("Sharpe / Sortino", f"{pm['sharpe_ratio']:.2f}", f"Sortino: {pm['sortino_ratio']:.2f}", "pos" if pm["sharpe_ratio"] > 0.5 else "neutral", "Sharpe Ratio")
    with c3:
        beta_s = f"{pm['beta']:.2f}" if pd.notna(pm["beta"]) else "N/A"
        render_kpi_card("Beta vs NIFTY", beta_s, f"R²: {pm['r_squared']:.2f}" if pd.notna(pm.get("r_squared")) else "", "neutral", "Beta")
    with c4:
        render_kpi_card("Max Drawdown", format_pct(max_dd, 2), f"Calmar: {pm['calmar_ratio']:.2f}", "neg", "Maximum Drawdown")
    with c5:
        render_kpi_card("Daily VaR (95%)", format_pct(var95_h, 2), f"₹{abs(var95_h*cap):,.0f} est.", "neg", "VaR")
    with c6:
        render_kpi_card("Daily CVaR (95%)", format_pct(cvar95_h, 2), f"₹{abs(cvar95_h*cap):,.0f} tail avg", "neg", "CVaR")

    # Risk contribution vs capital weight + Sector concentration
    col1, col2 = st.columns(2)
    with col1:
        rc_plot = rc_df.sort_values("Risk_Contribution_Pct", ascending=False).copy()
        rc_plot["Weight %"] = rc_plot["Weight"] * 100
        rc_plot["Risk %"] = rc_plot["Risk_Contribution_Pct"] * 100
        fig_rc = go.Figure()
        fig_rc.add_trace(go.Bar(x=rc_plot["Symbol"], y=rc_plot["Weight %"], name="Capital Weight %", marker_color="#3b82f6"))
        fig_rc.add_trace(go.Bar(x=rc_plot["Symbol"], y=rc_plot["Risk %"], name="Risk Contribution %", marker_color=t["negative"]))
        fig_rc.update_layout(barmode="group")
        style_plotly_fig(fig_rc, height=360, title="Capital Weight vs Portfolio Risk Contribution", y_title="Percentage (%)")
        st.plotly_chart(fig_rc, width="stretch")

    with col2:
        sec_w = res.diversification.get("sector_weights", {})
        sec_df = pd.DataFrame([{"Sector": k, "Weight %": v * 100} for k, v in sec_w.items()]).sort_values("Weight %", ascending=True)
        fig_sec = px.bar(sec_df, x="Weight %", y="Sector", orientation="h", color="Sector", color_discrete_sequence=CHART_COLORS)
        style_plotly_fig(fig_sec, height=360, title=f"Sector Concentration (HHI: {res.diversification.get('hhi_sector', 0):.0f})", x_title="Weight (%)")
        fig_sec.update_layout(showlegend=False, hovermode="y unified")
        st.plotly_chart(fig_sec, width="stretch")

    # Correlation & Covariance Heatmaps + Statistical Validation
    t1, t2, t3, t4 = st.tabs([
        "Correlation Matrix Heatmap",
        "Covariance Matrix (Annualised)",
        "Drawdown & VaR Tail Plot",
        "Statistical Validation & Tests",
    ])
    with t1:
        fig_corr = px.imshow(
            corr_df,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1,
            aspect="auto",
        )
        style_plotly_fig(fig_corr, height=440, title="Asset Return Correlation Matrix")
        fig_corr.update_layout(hovermode="closest")
        st.plotly_chart(fig_corr, width="stretch")
    with t2:
        fig_cov = px.imshow(
            cov_df * 10000,
            text_auto=".1f",
            color_continuous_scale="Tealgrn",
            aspect="auto",
        )
        style_plotly_fig(fig_cov, height=440, title=f"Annualised Covariance Matrix ({cov_method}, ×10⁻⁴)")
        fig_cov.update_layout(hovermode="closest")
        st.plotly_chart(fig_cov, width="stretch")
    with t3:
        d1, d2 = st.columns(2)
        with d1:
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(x=dd_series.index, y=dd_series * 100, fill="tozeroy", name="Portfolio DD", line=dict(color=t["negative"], width=1.8), fillcolor="rgba(244,63,94,0.16)"))
            if not bench_rets.empty:
                _, b_dd, _, _ = compute_max_drawdown(bench_rets)
                fig_dd.add_trace(go.Scatter(x=b_dd.index, y=b_dd * 100, name="NIFTY 50 DD", line=dict(color=t["muted"], width=1.4, dash="dash")))
            style_plotly_fig(fig_dd, height=340, title=f"Historical Drawdown (Peak {peak_dt.strftime('%Y-%m-%d') if peak_dt else ''} → Trough {trough_dt.strftime('%Y-%m-%d') if trough_dt else ''})", y_title="Drawdown (%)")
            st.plotly_chart(fig_dd, width="stretch")
        with d2:
            pr_pct = port_rets * 100
            fig_v = go.Figure()
            fig_v.add_trace(go.Histogram(x=pr_pct, nbinsx=50, marker_color=t["accent"], opacity=0.78, name="Daily Returns %"))
            fig_v.add_vline(x=var95_h * 100, line_dash="dash", line_color="#f59e0b", annotation_text=f"VaR95: {var95_h*100:.2f}%")
            fig_v.add_vline(x=cvar95_h * 100, line_dash="solid", line_color=t["negative"], annotation_text=f"CVaR95: {cvar95_h*100:.2f}%")
            style_plotly_fig(fig_v, height=340, title="Daily Return Distribution & Tail Risk", x_title="Return (%)", y_title="Days")
            fig_v.update_layout(hovermode="closest")
            st.plotly_chart(fig_v, width="stretch")
    with t4:
        from modules.statistical_tests import (
            bootstrap_metric_cis,
            compare_vs_benchmark_tests,
            jarque_bera_test,
            ljung_box_test,
        )
        jb = jarque_bera_test(port_rets)
        lb = ljung_box_test(port_rets, max_lag=10)
        cmp_t = compare_vs_benchmark_tests(port_rets, bench_rets, risk_free_rate=rf)
        ci = bootstrap_metric_cis(port_rets, risk_free_rate=rf, n_boot=600)

        st.markdown("Formal hypothesis tests and **95% moving-block bootstrap confidence intervals** evaluating distribution shape, return independence, and benchmark outperformance.")
        test_rows = []
        if jb.get("valid"):
            test_rows.append(("Jarque-Bera Normality Test", f"JB = {jb['jb_stat']:.2f} (Skew={jb['skewness']:.2f}, Ex.Kurt={jb['excess_kurtosis']:.2f})", f"{jb['p_value']:.4g}", jb["verdict"]))
        if lb.get("valid"):
            test_rows.append(("Ljung-Box Autocorrelation (10 lags)", f"Q = {lb['q_stat']:.2f} (Lag-1 ACF={lb['lag1_acf']:+.3f})", f"{lb['p_value']:.4g}", lb["verdict"]))
        if cmp_t.get("valid"):
            test_rows.append(("Paired t-test (Excess Ret vs NIFTY 50)", f"t = {cmp_t['active_t_stat']:+.3f} (Ann. Excess={cmp_t['ann_excess_return']*100:+.2f}%)", f"{cmp_t['active_p_value']:.4g}", cmp_t["active_verdict"]))
            test_rows.append(("Memmel Sharpe-Difference z-test", f"z = {cmp_t['sharpe_z_stat']:+.3f} (ΔSharpe={cmp_t['sharpe_diff']:+.3f})", f"{cmp_t['sharpe_p_value']:.4g}", cmp_t["sharpe_verdict"]))
        if test_rows:
            st.dataframe(pd.DataFrame(test_rows, columns=["Hypothesis Test", "Statistic", "p-value", "Interpretation (α = 0.05)"]), width="stretch", hide_index=True)

        if ci.get("valid"):
            st.markdown("**95% Moving-Block Bootstrap Confidence Intervals** (600 resamples, 10-day blocks, seed=42)")
            ci_df = pd.DataFrame([
                ("Annualised Return", format_pct(ci["annual_return"]["point"], 2), format_pct(ci["annual_return"]["lower"], 2), format_pct(ci["annual_return"]["upper"], 2)),
                ("Annualised Volatility", format_pct(ci["annual_volatility"]["point"], 2), format_pct(ci["annual_volatility"]["lower"], 2), format_pct(ci["annual_volatility"]["upper"], 2)),
                ("Sharpe Ratio", f"{ci['sharpe_ratio']['point']:.2f}", f"{ci['sharpe_ratio']['lower']:.2f}", f"{ci['sharpe_ratio']['upper']:.2f}"),
            ], columns=["Metric", "Bootstrap Mean", "Lower 2.5%", "Upper 97.5%"])
            st.dataframe(ci_df, width="stretch", hide_index=True)

    # Summary Table
    st.subheader("Detailed Risk & Diversification Summary")
    div = res.diversification
    summary_tbl = pd.DataFrame([
        ("Expected Annual Return", format_pct(pm["annual_return"])),
        ("CAGR", format_pct(pm["cagr"])),
        ("Annualised Volatility", format_pct(pm["annual_volatility"])),
        ("Sharpe Ratio", f"{pm['sharpe_ratio']:.3f}"),
        ("Sortino Ratio", f"{pm['sortino_ratio']:.3f}"),
        ("Beta / Alpha (Annualised)", f"{pm['beta']:.2f} / {format_pct(pm['alpha'])}" if pd.notna(pm["beta"]) else "N/A"),
        ("Tracking Error / Info Ratio", f"{format_pct(pm['tracking_error'])} / {pm['information_ratio']:.2f}" if pd.notna(pm["tracking_error"]) else "N/A"),
        ("VaR (95%) — Historical / Parametric", f"{format_pct(var95_h)} / {format_pct(var95_p)}"),
        ("CVaR (95%) — Historical / Parametric", f"{format_pct(cvar95_h)} / {format_pct(cvar95_p)}"),
        ("Stock HHI (0–10,000) / Effective N", f"{div.get('hhi_stock', 0):.1f} / {div.get('effective_n', 0):.2f}"),
        ("Sector HHI / Max Sector Weight", f"{div.get('hhi_sector', 0):.1f} / {format_pct(div.get('max_sector_weight'))}"),
        ("Diversification Ratio", f"{div.get('diversification_ratio', 1):.3f}x"),
        ("Skewness / Excess Kurtosis", f"{pm.get('skewness', 0):.2f} / {pm.get('kurtosis', 0):.2f}"),
        ("Portfolio Turnover (ref.)", format_pct(res.turnover)),
    ], columns=["Metric", "Value"])
    st.dataframe(summary_tbl, width="stretch", hide_index=True)

    render_disclaimer()
