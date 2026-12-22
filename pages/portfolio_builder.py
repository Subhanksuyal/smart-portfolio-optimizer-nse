"""Page 4: Personalised Portfolio Builder (Primary Interactive Feature)."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from modules.formatters import format_inr, format_pct
from modules.health_score import compute_portfolio_health_score
from modules.optimizer import OptimizationConstraints, compute_portfolio_scenarios, optimize_portfolio
from modules.preprocessing import align_returns_for_optimization
from modules.return_estimation import compute_factor_scores, estimate_expected_returns
from modules.risk_analysis import compute_asset_metrics, compute_covariance_matrix, compute_portfolio_returns
from modules.risk_profile import QUESTIONNAIRE, score_risk_questionnaire
from modules.ui_components import (
    CHART_COLORS,
    render_disclaimer,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)


def render(bundle: Dict) -> None:
    render_page_header(
        "Portfolio Builder",
        "Personalise your capital, SIP, horizon, risk tolerance, sector rules, and transaction-cost assumptions to construct an optimised portfolio.",
        badge="Primary Feature",
    )

    available = bundle["available_symbols"]
    sector_map = bundle["sector_map"]
    company_map = bundle["company_map"]
    all_sectors = sorted({sector_map.get(s, "Other") for s in available})
    cfg = st.session_state["builder_config"]

    # Interactive Risk Assessment Questionnaire
    with st.expander("Interactive Risk Assessment Questionnaire (Recommended)", expanded=False):
        st.caption("Answer 5 short questions to classify your risk tolerance and auto-suggest portfolio constraints.")
        q_answers = {}
        cols_q = st.columns(2)
        for i, q in enumerate(QUESTIONNAIRE):
            with cols_q[i % 2]:
                labels = [opt[0] for opt in q["options"]]
                chosen = st.radio(q["question"], options=labels, index=1, key=f"rq_{q['id']}")
                score_val = dict(q["options"])[chosen]
                q_answers[q["id"]] = score_val

        res_q = score_risk_questionnaire(q_answers)
        st.success(res_q["explanation"])
        if st.button("Apply Recommended Risk Profile & Constraints", type="primary", key="apply_rq"):
            p = res_q["profile"]
            cfg["risk_profile"] = res_q["profile_key"]
            cfg["max_stock_weight"] = p["max_stock_weight"]
            cfg["max_sector_weight"] = p["max_sector_weight"]
            cfg["portfolio_size"] = max(cfg["portfolio_size"], p["min_stocks"])
            st.toast(f"Applied {res_q['profile_key']} risk profile constraints!")
            st.rerun()

    # Main Builder Form
    st.subheader("1. Investment Parameters & Constraints")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        initial_capital = st.number_input("Initial Investment (₹)", min_value=5000.0, max_value=100_000_000.0, value=float(cfg["initial_capital"]), step=25000.0, key="pb_cap")
    with c2:
        monthly_sip = st.number_input("Monthly SIP (₹)", min_value=0.0, max_value=5_000_000.0, value=float(cfg["monthly_sip"]), step=2500.0, key="pb_sip")
    with c3:
        horizon_years = st.slider("Investment Duration (Years)", min_value=1, max_value=30, value=int(cfg["horizon_years"]), key="pb_years")
    with c4:
        risk_profile = st.selectbox("Risk Tolerance", list(config.RISK_PROFILES.keys()), index=list(config.RISK_PROFILES.keys()).index(cfg["risk_profile"]), key="pb_risk")

    prof_info = config.RISK_PROFILES[risk_profile]
    st.caption(f"**{risk_profile} Profile:** {prof_info['description']}")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        mode = st.selectbox(
            "Stock Selection Mode",
            ["Auto-select from eligible universe", "Manually select stocks"],
            index=0 if cfg["mode"].startswith("Auto") else 1,
            key="pb_mode",
        )
    with c6:
        portfolio_size = st.slider("Desired Portfolio Size", min_value=3, max_value=25, value=int(cfg["portfolio_size"]), key="pb_size")
    with c7:
        max_stock_w = st.slider("Max % per Stock", min_value=5, max_value=50, value=int(round(cfg["max_stock_weight"] * 100)), key="pb_max_stk") / 100.0
    with c8:
        max_sector_w = st.slider("Max Sector Exposure %", min_value=15, max_value=100, value=int(round(cfg["max_sector_weight"] * 100)), key="pb_max_sec") / 100.0

    c9, c10, c11, c12 = st.columns(4)
    with c9:
        lookback_years = st.selectbox("Historical Estimation Period", [1, 2, 3, 5], index=[1, 2, 3, 5].index(int(cfg["lookback_years"])) if int(cfg["lookback_years"]) in [1, 2, 3, 5] else 2, format_func=lambda y: f"{y} Year{'s' if y>1 else ''}", key="pb_lb")
    with c10:
        rebal_freq = st.selectbox("Rebalancing Frequency", config.REBALANCE_FREQUENCIES, index=1, key="pb_rebal")
    with c11:
        txn_bps = st.number_input("Total One-Way Txn Cost (bps)", min_value=0.0, max_value=200.0, value=float(st.session_state["brokerage_bps"] + st.session_state["statutory_cost_bps"] + st.session_state["slippage_bps"]), step=1.0, help="Brokerage + STT/taxes + slippage in basis points (100 bps = 1%)", key="pb_bps")
    with c12:
        ret_method = st.selectbox("Return Estimation Model", ["Shrinkage (Bayes-Stein)", "Historical Mean", "CAGR", "EWMA", "CAPM"], key="pb_ret_m")

    asset_class_map = bundle.get("asset_class_map", {})
    all_classes = sorted({asset_class_map.get(s, "NIFTY 50 Equity") for s in available})
    sc0, sc1, sc2 = st.columns([1.4, 1.2, 1.2])
    with sc0:
        sel_classes = st.multiselect(
            "Include Asset Classes",
            options=all_classes,
            default=all_classes,
            help="Include Gold & Silver ETFs or Bond/G-Sec ETFs alongside Equities for true multi-asset diversification!",
            key="pb_classes",
        )
    with sc1:
        pref_sectors = st.multiselect("Preferred Sectors (optional)", options=all_sectors, default=[], key="pb_pref_sec")
    with sc2:
        excl_sectors = st.multiselect("Excluded Sectors (optional)", options=all_sectors, default=[], key="pb_excl_sec")

    # Eligible universe based on asset class & sector preferences
    eligible = [
        s for s in available
        if (not sel_classes or asset_class_map.get(s, "NIFTY 50 Equity") in sel_classes)
        and sector_map.get(s, "Other") not in excl_sectors
    ]
    if pref_sectors:
        pref_pool = [s for s in eligible if sector_map.get(s, "Other") in pref_sectors]
        if pref_pool:
            eligible = pref_pool

    if mode == "Manually select stocks":
        default_manual = [s for s in cfg["preferred_stocks"] if s in eligible][:portfolio_size]
        selected_stocks = st.multiselect(
            "Choose Stocks Manually",
            options=eligible,
            default=default_manual,
            format_func=lambda s: f"{s} ({sector_map.get(s, '')})",
            key="pb_manual_stocks",
        )
    else:
        st.caption(f"System will rank **{len(eligible)}** eligible stocks using multi-factor composite scores (momentum, low-volatility, Sharpe quality, trend) and select the top **{min(portfolio_size, len(eligible))}** diversified stocks.")
        selected_stocks = eligible

    strategy = st.selectbox("Optimisation Strategy", config.OPTIMIZATION_METHODS, index=config.OPTIMIZATION_METHODS.index(prof_info["default_strategy"]) if prof_info["default_strategy"] in config.OPTIMIZATION_METHODS else 2, key="pb_strat")
    port_name = st.text_input("Portfolio Name", value=st.session_state.get("active_portfolio_name", f"{risk_profile} NIFTY 50 Portfolio"), key="pb_name")

    build_clicked = st.button("Construct & Optimise Portfolio", type="primary", width="stretch", key="pb_build_btn")

    if build_clicked:
        if len(selected_stocks) < 2:
            st.error("Please ensure at least 2 eligible stocks are selected.")
            return

        with st.spinner("Aligning historical returns and solving constrained optimisation..."):
            aligned_all, kept_all, dropped = align_returns_for_optimization(
                bundle["price_matrix"], selected_stocks, min_history_days=60, lookback_years=lookback_years
            )
            if aligned_all.empty or len(kept_all) < 2:
                st.error("Insufficient overlapping historical data for the selected stocks and lookback period.")
                return

            # Slice price_matrix strictly to the aligned estimation window (no out-of-window leakage!)
            pm_window_all = bundle["price_matrix"].reindex(aligned_all.index)[kept_all]

            # If auto-select mode, select top `portfolio_size` stocks by factor score
            if mode.startswith("Auto"):
                fdf = compute_factor_scores(aligned_all, price_matrix=pm_window_all, risk_free_rate=st.session_state["risk_free_rate"])
                chosen = fdf.head(min(portfolio_size, len(fdf))).index.tolist() if not fdf.empty else kept_all[:portfolio_size]
                aligned = aligned_all[chosen]
                kept = chosen
            else:
                aligned = aligned_all
                kept = kept_all

            pm_window = bundle["price_matrix"].reindex(aligned.index)[kept]
            rebal_yr_map = {"Monthly": 12.0, "Quarterly": 4.0, "Semi-Annual": 2.0, "Annual": 1.0, "Threshold-Based": 4.0}
            mu = estimate_expected_returns(
                aligned, method=ret_method,
                risk_free_rate=st.session_state["risk_free_rate"],
                benchmark_returns=bundle["bench_returns"].reindex(aligned.index),
            )
            cov = compute_covariance_matrix(aligned, method="Ledoit-Wolf", annualize=True)
            cons = OptimizationConstraints(
                max_stock_weight=max_stock_w,
                min_stock_weight=0.0,
                max_sector_weight=max_sector_w,
                risk_aversion=prof_info["risk_aversion"],
                risk_free_rate=st.session_state["risk_free_rate"],
                transaction_cost_bps=txn_bps,
                rebalances_per_year=rebal_yr_map.get(rebal_freq, 4.0),
            )
            res = optimize_portfolio(
                strategy, aligned, mu, cov,
                sector_map=sector_map,
                company_map=company_map,
                latest_prices=bundle["latest_prices"],
                capital=initial_capital,
                constraints=cons,
                price_matrix=pm_window,
            )

            if not res.success:
                st.error(res.message)
                st.warning("Your constraints were NOT silently modified. Please adjust stock count, max stock %, max sector %, or excluded sectors above.")
                return

            # Persist in session state for all downstream pages
            cfg.update({
                "initial_capital": initial_capital,
                "monthly_sip": monthly_sip,
                "horizon_years": horizon_years,
                "risk_profile": risk_profile,
                "mode": mode,
                "portfolio_size": portfolio_size,
                "max_stock_weight": max_stock_w,
                "max_sector_weight": max_sector_w,
                "rebalance_freq": rebal_freq,
                "lookback_years": lookback_years,
                "return_est_method": ret_method,
            })
            st.session_state["active_portfolio_name"] = port_name
            st.session_state["active_portfolio"] = {
                "result": res,
                "aligned_returns": aligned,
                "expected_returns": mu,
                "cov_df": cov,
                "eligible_symbols": kept_all,
                "capital": initial_capital,
                "monthly_sip": monthly_sip,
                "horizon_years": horizon_years,
                "constraints": cons,
                "risk_profile": risk_profile,
            }
            if dropped:
                st.info(f"Excluded due to insufficient history in {lookback_years}Y window: {', '.join(dropped[:10])}")
            for w_msg in res.warnings:
                st.warning(w_msg)
            st.success(f"Portfolio '{port_name}' constructed using **{strategy}** ({res.solver_status}, weight sum = {res.weight_sum*100:.4f}%).")

    # Display active portfolio results & Expected Returns / Profit Simulator
    ap = st.session_state.get("active_portfolio")
    if ap and ap["result"].success:
        res = ap["result"]
        cap = ap["capital"]
        yrs = ap["horizon_years"]
        port_rets = compute_portfolio_returns(ap["aligned_returns"], res.weights)
        pm = compute_asset_metrics(port_rets, bundle["bench_returns"], risk_free_rate=st.session_state["risk_free_rate"])
        hs = compute_portfolio_health_score(
            sharpe_ratio=res.sharpe_ratio,
            max_drawdown=pm["max_drawdown"],
            diversification=res.diversification,
            turnover=res.turnover,
            cost_pct_annual=res.annualized_cost_rate or res.estimated_cost_rate,
            volatility=res.expected_volatility,
        )
        scenarios = compute_portfolio_scenarios(cap, res.expected_return, res.expected_volatility, yrs, port_rets)

        st.divider()
        st.subheader(f"2. Portfolio Summary — {st.session_state.get('active_portfolio_name', '')}")
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_kpi_card("Hist. Est. Ann. Return", format_pct(res.expected_return), f"Arith. | Net (1× deploy): {format_pct(res.net_expected_return)}", "pos" if res.expected_return >= 0 else "neg")
        with k2:
            render_kpi_card("Portfolio Risk (Vol)", format_pct(res.expected_volatility), f"Max DD: {format_pct(pm['max_drawdown'])}", "warn" if res.expected_volatility > 0.2 else "neutral", "Volatility")
        with k3:
            render_kpi_card("Sharpe Ratio", f"{res.sharpe_ratio:.2f}", f"Sortino: {pm['sortino_ratio']:.2f}", "pos" if res.sharpe_ratio > 0.5 else "neutral", "Sharpe Ratio")
        with k4:
            render_kpi_card("Total Allocated", format_inr(res.total_allocated_actual, 0), f"Residual Cash: {format_inr(res.residual_cash, 0)}")
        with k5:
            render_kpi_card("Health Score*", f"{hs['total_score']:.1f}/100", hs["grade"], "pos" if hs["total_score"] >= 65 else "warn")

        # Expected Returns & Profit Simulator (Illustrative GBM Scenarios — NOT Forecasts)
        st.subheader("3. Illustrative Forward Scenarios (From Historical Estimates, Not Forecasts)")
        sc_a, sc_b, sc_c, sc_d, sc_e = st.columns(5)
        with sc_a:
            render_kpi_card(
                "Total Invested / P(Loss)",
                format_inr(cap, 0),
                f"P(Loss): {format_pct(scenarios['prob_capital_loss'], 1)} ({yrs}Y)",
                "neg" if scenarios["prob_capital_loss"] > 0.20 else ("warn" if scenarios["prob_capital_loss"] > 0.05 else "neutral"),
            )
        with sc_b:
            render_kpi_card("Severe Downside (P5)", format_inr(scenarios["future_value_severe_p5"], 0), f"Gain/Loss: {format_inr(scenarios['gain_severe_p5'], 0)} ({format_pct(scenarios['severe_p5_rate'])})", "neg" if scenarios["gain_severe_p5"] < 0 else "warn")
        with sc_c:
            render_kpi_card("Pessimistic (P25)", format_inr(scenarios["future_value_pessimistic"], 0), f"Gain/Loss: {format_inr(scenarios['gain_pessimistic'], 0)} ({format_pct(scenarios['pessimistic_rate'])})", "neg" if scenarios["gain_pessimistic"] < 0 else "warn")
        with sc_d:
            render_kpi_card("GBM Median (P50)", format_inr(scenarios["future_value_base"], 0), f"CAGR: {format_pct(scenarios['base_rate'])} | Mean FV: {format_inr(scenarios['expected_mean_fv'], compact=True)}", "pos" if scenarios["gain_base"] >= 0 else "neg")
        with sc_e:
            render_kpi_card("Optimistic (P75)", format_inr(scenarios["future_value_optimistic"], 0), f"Gain: {format_inr(scenarios['gain_optimistic'], 0)} ({format_pct(scenarios['optimistic_rate'])})", "pos")
        st.caption(f"*{scenarios['assumptions']}  Daily 95% historical VaR estimate: **{format_inr(scenarios['daily_var95_inr'], 0)}**.*")

        # Allocation table & chart
        col_t, col_c = st.columns([3, 2])
        with col_t:
            st.subheader("4. Recommended Holdings & Whole-Share Sizing")
            ad = res.allocations_df.copy()
            ad_disp = pd.DataFrame({
                "Symbol": ad["Symbol"],
                "Sector": ad["Sector"],
                "Weight %": ad["Allocation_Pct"].map(lambda v: f"{v:.2f}%"),
                "Allocated (₹)": ad["Allocated_Amount"].map(lambda v: format_inr(v, 0)),
                "Price (₹)": ad["Latest_Price"].map(lambda v: format_inr(v, 2)),
                "Shares": ad["Whole_Shares"],
                "Est. Ret": ad["Est_Annual_Return"].map(lambda v: format_pct(v, 1)),
                "Risk %": ad["Risk_Contribution_Pct"].map(lambda v: format_pct(v, 1)),
            })
            st.dataframe(ad_disp, width="stretch", hide_index=True)
        with col_c:
            fig_pie = px.pie(ad, names="Symbol", values="Weight", hole=0.46, color_discrete_sequence=CHART_COLORS)
            style_plotly_fig(fig_pie, height=340, title="Capital Allocation Weights")
            fig_pie.update_traces(textposition="inside", textinfo="label+percent")
            st.plotly_chart(fig_pie, width="stretch")

        # Save to SQLite button
        if st.button("Save This Portfolio to Database", key="pb_save_db"):
            from modules.database import save_portfolio
            pid = save_portfolio(
                user_key=st.session_state["user_key"],
                name=st.session_state.get("active_portfolio_name", "My Portfolio"),
                strategy=res.method,
                initial_capital=cap,
                holdings_df=res.allocations_df,
                risk_profile=ap["risk_profile"],
                monthly_sip=ap["monthly_sip"],
                horizon_years=yrs,
                expected_return=res.expected_return,
                expected_volatility=res.expected_volatility,
                sharpe_ratio=res.sharpe_ratio,
                max_drawdown=pm["max_drawdown"],
                health_score=hs["total_score"],
                constraints_dict={
                    "max_stock_weight": ap["constraints"].max_stock_weight,
                    "max_sector_weight": ap["constraints"].max_sector_weight,
                    "transaction_cost_bps": ap["constraints"].transaction_cost_bps,
                },
            )
            st.success(f"Saved portfolio **#{pid}: {st.session_state['active_portfolio_name']}** to SQLite database!")

        st.caption("*Health Score is a project-defined educational analytical metric, NOT a certified investment rating.")

    render_disclaimer()
