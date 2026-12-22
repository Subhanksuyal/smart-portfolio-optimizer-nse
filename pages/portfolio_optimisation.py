"""Page 5: Portfolio Optimisation Engine, Strategy Comparison, Cost-Aware Analysis & Efficient Frontier."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from modules.formatters import format_inr, format_pct
from modules.optimizer import OptimizationConstraints, compute_efficient_frontier, optimize_portfolio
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
        "Portfolio Optimisation",
        "Run and compare all 8 mathematical SciPy SLSQP strategies, inspect the Efficient Frontier, and evaluate transaction-cost-aware trade-offs.",
        badge="SciPy SLSQP Engine",
    )

    ap = get_or_build_default_portfolio(bundle)
    if not ap:
        st.warning("Could not initialise a default portfolio. Please build one on the **Portfolio Builder** page.")
        return

    t = get_theme_tokens()
    aligned = ap["aligned_returns"]
    mu = ap["expected_returns"]
    cov = ap["cov_df"]
    sector_map = bundle["sector_map"]
    company_map = bundle["company_map"]
    latest_prices = bundle["latest_prices"]
    cap = ap["capital"]
    rf = st.session_state["risk_free_rate"]
    base_c = ap["constraints"]

    st.caption(f"Optimising over **{len(aligned.columns)} stocks** ({aligned.index.min().strftime('%Y-%m-%d')} → {aligned.index.max().strftime('%Y-%m-%d')}, {len(aligned)} aligned trading days).")

    # Interactive solver controls
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        max_w = st.slider("Max Stock %", 10, 50, int(round(base_c.max_stock_weight * 100)), key="po_max_w") / 100.0
    with c2:
        max_sec = st.slider("Max Sector %", 20, 100, int(round(base_c.max_sector_weight * 100)), key="po_max_sec") / 100.0
    with c3:
        vol_cap_on = st.checkbox("Volatility Cap?", value=False, key="po_vcap_on")
        vol_cap = st.slider("Max Vol %", 10, 35, 18, key="po_vcap") / 100.0 if vol_cap_on else None
    with c4:
        risk_av = st.slider("Risk Aversion (λ)", 0.5, 10.0, float(base_c.risk_aversion), step=0.5, key="po_lam")
    with c5:
        txn_bps = st.number_input("Txn Cost (bps)", 0.0, 150.0, float(base_c.transaction_cost_bps), step=1.0, key="po_bps")

    prior_mode = st.radio(
        "Turnover / Cost Baseline for All 8 Strategies",
        ["Fresh Cash (100% initial buy)", "Rebalance from Equal-Weight", "Rebalance from Active Portfolio"],
        horizontal=True,
        key="po_prior_mode",
    )
    if prior_mode.startswith("Rebalance from Equal"):
        prior_weights = {s: 1.0 / len(aligned.columns) for s in aligned.columns}
    elif prior_mode.startswith("Rebalance from Active"):
        prior_weights = ap["result"].weights
    else:
        prior_weights = None

    cons = OptimizationConstraints(
        max_stock_weight=max_w,
        max_sector_weight=max_sec,
        volatility_cap=vol_cap,
        risk_aversion=risk_av,
        risk_free_rate=rf,
        transaction_cost_bps=txn_bps,
        previous_weights=prior_weights,
        rebalances_per_year=4.0,
    )

    tab_all, tab_ef, tab_cost, tab_multi = st.tabs([
        "All 8 Strategies Comparison",
        "Efficient Frontier",
        "Transaction-Cost-Aware Analysis",
        "Equity vs Multi-Asset Study",
    ])

    pm_aligned = bundle["price_matrix"].reindex(aligned.index)[list(aligned.columns)]

    with tab_all:
        rows = []
        solved_map = {}
        for method in config.OPTIMIZATION_METHODS:
            res = optimize_portfolio(
                method, aligned, mu, cov,
                sector_map=sector_map,
                company_map=company_map,
                latest_prices=latest_prices,
                capital=cap,
                constraints=cons,
                price_matrix=pm_aligned,
            )
            solved_map[method] = res
            if res.success:
                rows.append({
                    "Strategy": method,
                    "Status": res.solver_status,
                    "Est. Return": res.expected_return,
                    "Net Return": res.net_expected_return,
                    "Volatility": res.expected_volatility,
                    "Sharpe Ratio": res.sharpe_ratio,
                    "Turnover": res.turnover,
                    "Txn Cost %": res.estimated_cost_rate,
                    "Effective N": res.diversification.get("effective_n", 0.0),
                    "Max Stock %": res.diversification.get("max_stock_weight", 0.0),
                    "Weight Sum %": res.weight_sum * 100.0,
                })
            else:
                rows.append({"Strategy": method, "Status": f"INFEASIBLE: {res.message[:60]}", "Est. Return": np.nan, "Net Return": np.nan, "Volatility": np.nan, "Sharpe Ratio": np.nan, "Turnover": np.nan, "Txn Cost %": np.nan, "Effective N": np.nan, "Max Stock %": np.nan, "Weight Sum %": 0.0})

        comp_df = pd.DataFrame(rows)
        disp = comp_df.copy()
        for col in ("Est. Return", "Net Return", "Volatility", "Turnover", "Max Stock %"):
            disp[col] = disp[col].map(lambda v: format_pct(v, 2) if pd.notna(v) else "—")
        disp["Txn Cost %"] = disp["Txn Cost %"].map(lambda v: f"{v*100:.3f}%" if pd.notna(v) else "—")
        disp["Sharpe Ratio"] = disp["Sharpe Ratio"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "—")
        disp["Effective N"] = disp["Effective N"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—")
        disp["Weight Sum %"] = disp["Weight Sum %"].map(lambda v: f"{v:.3f}%" if v > 0 else "—")
        st.dataframe(disp, width="stretch", hide_index=True)

        # Allow promoting any strategy to active portfolio
        valid_methods = [m for m, r in solved_map.items() if r.success]
        if valid_methods:
            sel_m = st.selectbox("Inspect Allocation Details for Strategy:", valid_methods, index=0, key="po_inspect")
            chosen_res = solved_map[sel_m]
            c_l, c_r = st.columns([3, 2])
            with c_l:
                ad = chosen_res.allocations_df.copy()
                ad_view = pd.DataFrame({
                    "Symbol": ad["Symbol"],
                    "Sector": ad["Sector"],
                    "Weight %": ad["Allocation_Pct"].map(lambda v: f"{v:.2f}%"),
                    "Amount (₹)": ad["Allocated_Amount"].map(lambda v: format_inr(v, 0)),
                    "Shares": ad["Whole_Shares"],
                    "Risk %": ad["Risk_Contribution_Pct"].map(lambda v: format_pct(v, 1)),
                    "Rationale": ad["Explanation"],
                })
                st.dataframe(ad_view, width="stretch", hide_index=True)
            with c_r:
                fig_w = px.bar(
                    ad.sort_values("Weight", ascending=True),
                    x="Allocation_Pct",
                    y="Symbol",
                    orientation="h",
                    color="Sector",
                    color_discrete_sequence=CHART_COLORS,
                )
                style_plotly_fig(fig_w, height=340, title=f"{sel_m} Weights (%)", x_title="Weight (%)")
                fig_w.update_layout(hovermode="y unified")
                st.plotly_chart(fig_w, width="stretch")

            if st.button(f"Set '{sel_m}' as Active Portfolio", type="primary", key="po_set_active"):
                ap["result"] = chosen_res
                ap["constraints"] = cons
                st.session_state["active_portfolio"] = ap
                st.toast(f"Active portfolio updated to {sel_m}!")
                st.rerun()
        else:
            st.error("All strategies are infeasible under current constraints. Relax Max Stock %, Max Sector %, or Volatility Cap.")

    with tab_ef:
        st.caption("Mathematical Efficient Frontier plotted alongside feasible Monte Carlo portfolios obeying your active stock & sector constraints.")
        n_mc = st.slider("Monte Carlo Portfolios", 400, 2500, 1200, step=200, key="po_nmc")
        with st.spinner("Computing Efficient Frontier curve & Monte Carlo cloud..."):
            ef = compute_efficient_frontier(aligned, mu, cov, sector_map, cons, n_points=26, n_mc=n_mc)

        fig_ef = go.Figure()
        mc = ef["monte_carlo"]
        if not mc.empty:
            fig_ef.add_trace(
                go.Scatter(
                    x=mc["Volatility"] * 100,
                    y=mc["Return"] * 100,
                    mode="markers",
                    name="Feasible Portfolios",
                    marker=dict(
                        color=mc["Sharpe"],
                        colorscale="Tealgrn",
                        size=5,
                        opacity=0.62,
                        colorbar=dict(title="Sharpe"),
                    ),
                    text=mc["Top_Weights"],
                    hovertemplate="Vol: %{x:.2f}%<br>Ret: %{y:.2f}%<br>Top: %{text}<extra></extra>",
                )
            )
        fr = ef["frontier"]
        if not fr.empty:
            fig_ef.add_trace(
                go.Scatter(
                    x=fr["Volatility"] * 100,
                    y=fr["Return"] * 100,
                    mode="lines+markers",
                    name="Efficient Frontier",
                    line=dict(color=t["accent"], width=3),
                    marker=dict(size=6),
                    text=fr["Top_Weights"],
                    hovertemplate="<b>Frontier</b><br>Vol: %{x:.2f}%<br>Ret: %{y:.2f}%<br>Top: %{text}<extra></extra>",
                )
            )
        if ef["min_var"]:
            mv = ef["min_var"]
            fig_ef.add_trace(go.Scatter(x=[mv.expected_volatility * 100], y=[mv.expected_return * 100], mode="markers", name="Min Variance", marker=dict(color="#3b82f6", size=14, symbol="diamond", line=dict(width=1.5, color="white"))))
        if ef["max_sharpe"]:
            ms = ef["max_sharpe"]
            fig_ef.add_trace(go.Scatter(x=[ms.expected_volatility * 100], y=[ms.expected_return * 100], mode="markers", name="Max Sharpe", marker=dict(color="#f59e0b", size=16, symbol="star", line=dict(width=1.2, color="white"))))

        cur = ap["result"]
        fig_ef.add_trace(go.Scatter(x=[cur.expected_volatility * 100], y=[cur.expected_return * 100], mode="markers", name=f"Active ({cur.method})", marker=dict(color="#f43f5e", size=13, symbol="x", line=dict(width=2, color="white"))))

        style_plotly_fig(fig_ef, height=480, title="Efficient Frontier (Risk vs Expected Return)", x_title="Annualised Volatility (%)", y_title="Expected Annual Return (%)")
        fig_ef.update_layout(hovermode="closest")
        st.plotly_chart(fig_ef, width="stretch")
        if ef.get("frontier_note"):
            st.caption(ef["frontier_note"])

    with tab_cost:
        st.markdown("Compare **Traditional Markowitz** vs **Transaction-Cost-Aware Optimisation** starting from an equal-weight existing portfolio (annualized cost drag assumes quarterly rebalancing = 4×/yr).")
        c_a, c_b, c_c, c_d = st.columns(4)
        brok = c_a.number_input("Brokerage (bps)", 0.0, 50.0, float(st.session_state["brokerage_bps"]), key="tc_brok")
        stat = c_b.number_input("Statutory / STT (bps)", 0.0, 50.0, float(st.session_state["statutory_cost_bps"]), key="tc_stat")
        slip = c_c.number_input("Slippage (bps)", 0.0, 50.0, float(st.session_state["slippage_bps"]), key="tc_slip")
        to_lim = c_d.slider("Max One-Way Turnover %", 10, 100, 100, key="tc_tolim") / 100.0
        tot_bps = brok + stat + slip

        eq_prior = {s: 1.0 / len(aligned.columns) for s in aligned.columns}
        c_trad = OptimizationConstraints(max_stock_weight=max_w, max_sector_weight=max_sec, risk_aversion=risk_av, risk_free_rate=rf, transaction_cost_bps=tot_bps, previous_weights=eq_prior, rebalances_per_year=4.0)
        c_aware = OptimizationConstraints(max_stock_weight=max_w, max_sector_weight=max_sec, risk_aversion=risk_av, risk_free_rate=rf, transaction_cost_bps=tot_bps, previous_weights=eq_prior, max_turnover=to_lim if to_lim < 1.0 else None, rebalances_per_year=4.0)

        r_trad = optimize_portfolio("Markowitz Mean-Variance", aligned, mu, cov, sector_map=sector_map, constraints=c_trad)
        r_aware = optimize_portfolio("Transaction-Cost-Aware", aligned, mu, cov, sector_map=sector_map, constraints=c_aware)

        if r_trad.success and r_aware.success:
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Traditional Turnover", format_pct(r_trad.turnover), f"Cost: {format_inr(r_trad.estimated_cost_rate * cap, 0)}")
            with k2:
                render_kpi_card("Cost-Aware Turnover", format_pct(r_aware.turnover), f"Cost: {format_inr(r_aware.estimated_cost_rate * cap, 0)}", "pos" if r_aware.turnover <= r_trad.turnover else "neutral")
            with k3:
                render_kpi_card("Cost Saved (₹)", format_inr((r_trad.estimated_cost_rate - r_aware.estimated_cost_rate) * cap, 0), f"At {tot_bps:.1f} bps one-way", "pos")
            with k4:
                render_kpi_card("Net Return Diff", format_pct(r_aware.net_expected_return - r_trad.net_expected_return, 3, signed=True), "After single-pass cost deduction")

            tc_df = pd.DataFrame([
                {"Model": "Traditional Markowitz", "Gross Return": format_pct(r_trad.expected_return, 2), "Net Return": format_pct(r_trad.net_expected_return, 2), "Volatility": format_pct(r_trad.expected_volatility, 2), "Turnover": format_pct(r_trad.turnover, 1), "Txn Cost (₹)": format_inr(r_trad.estimated_cost_rate * cap, 0), "Ann. Cost (4×)": format_pct(r_trad.annualized_cost_rate, 3)},
                {"Model": "Cost-Aware Markowitz", "Gross Return": format_pct(r_aware.expected_return, 2), "Net Return": format_pct(r_aware.net_expected_return, 2), "Volatility": format_pct(r_aware.expected_volatility, 2), "Turnover": format_pct(r_aware.turnover, 1), "Txn Cost (₹)": format_inr(r_aware.estimated_cost_rate * cap, 0), "Ann. Cost (4×)": format_pct(r_aware.annualized_cost_rate, 3)},
            ])
            st.dataframe(tc_df, width="stretch", hide_index=True)

            # Weight comparison bar
            w_cmp = pd.DataFrame({
                "Symbol": list(aligned.columns),
                "Prior Equal": [eq_prior[s] * 100 for s in aligned.columns],
                "Traditional": [r_trad.weights.get(s, 0) * 100 for s in aligned.columns],
                "Cost-Aware": [r_aware.weights.get(s, 0) * 100 for s in aligned.columns],
            }).melt(id_vars="Symbol", var_name="Model", value_name="Weight %")
            fig_tc = px.bar(w_cmp, x="Symbol", y="Weight %", color="Model", barmode="group", color_discrete_sequence=CHART_COLORS)
            style_plotly_fig(fig_tc, height=340, title=f"Weights: Prior vs Traditional vs Cost-Aware ({tot_bps:.1f} bps)")
            st.plotly_chart(fig_tc, width="stretch")
        else:
            st.warning(f"Optimisation issue: {r_aware.message if not r_aware.success else r_trad.message}")

    with tab_multi:
        st.markdown(
            "Empirical side-by-side experiment comparing **Equity-Only (NIFTY 50)** vs "
            "**Multi-Asset (Equities + Gold + Silver + G-Sec Bonds + Global Nasdaq 100 ETF)** "
            "using **identical trading dates, starting capital, and user constraints**."
        )
        from modules.preprocessing import align_returns_for_optimization
        from modules.return_estimation import estimate_expected_returns
        from modules.risk_analysis import compute_asset_metrics, compute_covariance_matrix, compute_portfolio_returns

        eq_pool = [s for s in ["HDFCBANK", "ICICIBANK", "TCS", "INFY", "RELIANCE", "LT", "ITC", "SUNPHARMA", "BHARTIARTL", "M&M"] if s in bundle["available_symbols"]]
        hedge_pool = [s for s in ["GOLDBEES", "SILVERBEES", "GILT5YBEES", "MON100"] if s in bundle["available_symbols"]]
        multi_pool = eq_pool + hedge_pool

        if len(hedge_pool) == 0:
            st.info("No Gold/Bond/Global ETFs found in cache. Refresh the dataset from Reports & Settings.")
        else:
            study_strat = st.selectbox("Strategy for Comparison", ["Maximum Sharpe Ratio", "Minimum Variance", "Risk Parity", "Equal Weight"], key="po_ms_strat")
            al_mu, kept_mu, dropped_mu = align_returns_for_optimization(bundle["price_matrix"], multi_pool, min_history_days=60, lookback_years=3)
            kept_eq = [s for s in eq_pool if s in kept_mu]
            # Strict identical evaluation dates for BOTH Equity-Only and Multi-Asset
            al_eq = al_mu[kept_eq].copy() if (not al_mu.empty and kept_eq) else pd.DataFrame()

            if not al_eq.empty and not al_mu.empty:
                st.caption(f"Identical aligned window: **{al_mu.index.min().strftime('%Y-%m-%d')} → {al_mu.index.max().strftime('%Y-%m-%d')}** ({len(al_mu)} trading days). Max Stock: **{max_w*100:.0f}%**, Max Sector: **{max_sec*100:.0f}%**.")
                c_ms = OptimizationConstraints(max_stock_weight=max_w, max_sector_weight=max_sec, risk_free_rate=rf, transaction_cost_bps=txn_bps)
                mu_e = estimate_expected_returns(al_eq, method="Shrinkage (Bayes-Stein)", risk_free_rate=rf)
                cov_e = compute_covariance_matrix(al_eq, method="Ledoit-Wolf")
                r_eq = optimize_portfolio(study_strat, al_eq, mu_e, cov_e, sector_map=sector_map, constraints=c_ms)

                mu_m = estimate_expected_returns(al_mu, method="Shrinkage (Bayes-Stein)", risk_free_rate=rf)
                cov_m = compute_covariance_matrix(al_mu, method="Ledoit-Wolf")
                r_mu = optimize_portfolio(study_strat, al_mu, mu_m, cov_m, sector_map=sector_map, constraints=c_ms)

                if not r_eq.success or not r_mu.success:
                    err_msg = r_eq.message if not r_eq.success else r_mu.message
                    st.warning(f"Constraints were NOT silently relaxed. Could not solve side-by-side comparison: {err_msg}")
                else:
                    pr_e = compute_portfolio_returns(al_eq, r_eq.weights)
                    pr_m = compute_portfolio_returns(al_mu, r_mu.weights)
                    me_e = compute_asset_metrics(pr_e, bundle["bench_returns"].reindex(al_mu.index), risk_free_rate=rf)
                    me_m = compute_asset_metrics(pr_m, bundle["bench_returns"].reindex(al_mu.index), risk_free_rate=rf)

                    k1, k2, k3, k4 = st.columns(4)
                    with k1:
                        render_kpi_card("Equity-Only Sharpe", f"{r_eq.sharpe_ratio:.2f}", f"Vol: {format_pct(r_eq.expected_volatility, 1)}")
                    with k2:
                        render_kpi_card("Multi-Asset Sharpe", f"{r_mu.sharpe_ratio:.2f}", f"Vol: {format_pct(r_mu.expected_volatility, 1)}", "pos" if r_mu.sharpe_ratio >= r_eq.sharpe_ratio else "neutral")
                    with k3:
                        render_kpi_card("Volatility Change", format_pct(r_mu.expected_volatility - r_eq.expected_volatility, 2, signed=True), "Negative = lower risk", "pos" if r_mu.expected_volatility <= r_eq.expected_volatility else "warn")
                    with k4:
                        render_kpi_card("Max DD Change", format_pct(me_m["max_drawdown"] - me_e["max_drawdown"], 2, signed=True), f"Multi-Asset DD: {format_pct(me_m['max_drawdown'], 1)}", "pos" if me_m["max_drawdown"] >= me_e["max_drawdown"] else "warn")

                    # Cumulative growth comparison
                    fig_ms = go.Figure()
                    fig_ms.add_trace(go.Scatter(x=al_mu.index, y=(1.0 + pr_e.loc[al_mu.index]).cumprod() * 100, name="Equity-Only (NIFTY 50)", line=dict(color="#3b82f6", width=2.0)))
                    fig_ms.add_trace(go.Scatter(x=al_mu.index, y=(1.0 + pr_m.loc[al_mu.index]).cumprod() * 100, name="Multi-Asset (+Gold/Bond/Global)", line=dict(color=t["accent"], width=2.4)))
                    style_plotly_fig(fig_ms, height=350, title=f"Cumulative Growth Comparison ({study_strat}, Base = 100)", y_title="Indexed Value")
                    st.plotly_chart(fig_ms, width="stretch")

                    # Correlation of hedge assets to NIFTY 50
                    corr_rows = []
                    for h in [x for x in hedge_pool if x in al_mu.columns]:
                        al_hb = pd.concat([al_mu[h].rename("h"), bundle["bench_returns"].reindex(al_mu.index).rename("b")], axis=1, sort=True).dropna()
                        c_val = float(al_hb["h"].corr(al_hb["b"])) if len(al_hb) > 20 else np.nan
                        corr_rows.append({
                            "Hedge Asset": h,
                            "Sector / Class": sector_map.get(h, "Hedge"),
                            "Corr vs NIFTY 50": f"{c_val:+.2f}" if pd.notna(c_val) else "N/A",
                            "Multi-Asset Weight": format_pct(r_mu.weights.get(h, 0.0), 1),
                        })
                    st.markdown("**Diversification Proof: Low Correlation of Non-Equity Hedges vs NIFTY 50**")
                    st.dataframe(pd.DataFrame(corr_rows), width="stretch", hide_index=True)

    render_disclaimer()
