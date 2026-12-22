"""Page 10: Historical Walk-Forward Backtesting (Zero Look-Ahead Bias)."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.backtesting import run_walk_forward_backtest
from modules.database import log_simulation
from modules.formatters import format_inr, format_pct
from modules.ui_components import (
    CHART_COLORS,
    get_or_build_default_portfolio,
    render_disclaimer,
    render_page_header,
    style_plotly_fig,
)


def render(bundle: Dict) -> None:
    render_page_header(
        "Historical Backtesting",
        "Strict chronological out-of-sample walk-forward backtest with rolling training windows, weight drift, single-pass transaction costs, and NIFTY 50 comparison.",
        badge="Walk-Forward OOS",
    )

    ap = get_or_build_default_portfolio(bundle)
    available = bundle["available_symbols"]
    default_syms = list(ap["aligned_returns"].columns) if ap else available[:10]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        sel_syms = st.multiselect("Universe Stocks", options=available, default=default_syms, key="bt_syms")
    with c2:
        train_days = st.selectbox("Rolling Train Window", [126, 252, 504], index=1, format_func=lambda d: f"{d} trading days (~{d/252:.1f}Y)", key="bt_train")
    with c3:
        rebal_freq = st.selectbox("Rebalancing Frequency", ["Monthly", "Quarterly", "Semi-Annual", "Annual"], index=1, key="bt_freq")
    with c4:
        init_cap = st.number_input("Starting Capital (₹)", 50000.0, 50_000_000.0, float(ap["capital"] if ap else 500000.0), step=50000.0, key="bt_cap")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        txn_bps = st.number_input("One-Way Txn Cost (bps)", 0.0, 150.0, float(st.session_state["brokerage_bps"] + st.session_state["statutory_cost_bps"] + st.session_state["slippage_bps"]), step=1.0, key="bt_bps")
    with c6:
        max_w = st.slider("Max Stock Weight %", 10, 50, 25, key="bt_mw") / 100.0
    with c7:
        max_sec = st.slider("Max Sector Weight %", 20, 100, 40, key="bt_ms") / 100.0
    with c8:
        show_gross = st.checkbox("Overlay Gross (pre-cost) curve?", value=False, key="bt_gross")

    strat_opts = ["Equal Weight", "Minimum Variance", "Maximum Sharpe Ratio", "Risk Parity", "Transaction-Cost-Aware"]
    sel_strats = st.multiselect("Strategies to Backtest", options=strat_opts, default=strat_opts, key="bt_strats")

    dc1, dc2 = st.columns([1.4, 2.6])
    with dc1:
        use_dyn = st.checkbox("Dynamic causal top-N selection at each rebalance?", value=False, key="bt_use_dyn")
    with dc2:
        dyn_n = st.slider("Top N stocks per rebalance", 3, max(4, len(sel_syms)), min(8, max(4, len(sel_syms))), disabled=not use_dyn, key="bt_dyn_n") if len(sel_syms) >= 4 else len(sel_syms)

    if st.button("Run Walk-Forward Backtest", type="primary", width="stretch", key="bt_run"):
        if len(sel_syms) < 3:
            st.error("Please select at least 3 stocks.")
            return
        if not sel_strats:
            st.error("Please select at least 1 strategy.")
            return

        with st.spinner("Running chronological walk-forward optimisations across out-of-sample windows..."):
            try:
                bt_res = run_walk_forward_backtest(
                    bundle["returns_df"][sel_syms],
                    bundle["bench_returns"],
                    bundle["sector_map"],
                    strategies=sel_strats,
                    train_window_days=train_days,
                    rebalance_freq=rebal_freq,
                    initial_capital=init_cap,
                    transaction_cost_bps=txn_bps,
                    max_stock_weight=max_w,
                    max_sector_weight=max_sec,
                    risk_free_rate=st.session_state["risk_free_rate"],
                    top_n_select=dyn_n if (use_dyn and dyn_n < len(sel_syms)) else None,
                )
                st.session_state["last_backtest"] = bt_res
                log_simulation(
                    user_key=st.session_state["user_key"],
                    sim_type="Walk-Forward Backtest",
                    name=f"{len(sel_syms)} stocks • {rebal_freq} • {train_days}d",
                    params={"symbols": sel_syms, "train_days": train_days, "freq": rebal_freq, "cost_bps": txn_bps, "dynamic_top_n": dyn_n if use_dyn else None},
                    summary={"eval_start": bt_res["eval_start"], "eval_end": bt_res["eval_end"], "strategies": sel_strats},
                )
            except Exception as exc:
                st.error(f"Backtest error: {exc}")
                return

    bt = st.session_state.get("last_backtest")
    if not bt:
        st.info("Configure parameters above and click **Run Walk-Forward Backtest** to execute an out-of-sample simulation.")
        return

    st.success(
        f"Out-of-sample evaluation window: **{bt['eval_start']} → {bt['eval_end']}** | "
        f"Rebalance: **{bt['rebalance_freq']}** | Train: **{bt['train_window_days']}d** | "
        f"Cost: **{bt['transaction_cost_bps']:.1f} bps** one-way | "
        f"Selection: **{'Dynamic causal top-N' if bt.get('dynamic_selection') else 'Static pool'}**."
    )
    if bt.get("limiting_symbols"):
        st.caption(f"History alignment note: {bt.get('dropped_pre_ipo_days', 0)} earlier session(s) dropped because of shorter listing history in: **{', '.join(bt['limiting_symbols'][:8])}**.")

    # Equity curves chart
    fig_bt = go.Figure()
    net_c = bt["net_curves"]
    gross_c = bt["gross_curves"]
    for i, col in enumerate(net_c.columns):
        is_bench = col == "NIFTY 50"
        fig_bt.add_trace(
            go.Scatter(
                x=net_c.index,
                y=net_c[col],
                mode="lines",
                name=f"{col}" if is_bench else f"{col} (Net)",
                line=dict(
                    color="#e2e8f0" if (is_bench and st.session_state.get("theme") == "dark") else ("#0f172a" if is_bench else CHART_COLORS[i % len(CHART_COLORS)]),
                    width=2.5 if is_bench else 2.0,
                    dash="dash" if is_bench else "solid",
                ),
            )
        )
        if show_gross and not is_bench and col in gross_c.columns:
            fig_bt.add_trace(
                go.Scatter(
                    x=gross_c.index,
                    y=gross_c[col],
                    mode="lines",
                    name=f"{col} (Gross)",
                    line=dict(color=CHART_COLORS[i % len(CHART_COLORS)], width=1.1, dash="dot"),
                    opacity=0.65,
                )
            )
    style_plotly_fig(fig_bt, height=440, title="Out-of-Sample Portfolio Growth (₹)", y_title="Portfolio Value (₹)")
    st.plotly_chart(fig_bt, width="stretch")

    # Strategy Comparison & Examiner Diagnostics Tabs
    from modules.risk_analysis import compute_max_drawdown
    from modules.statistical_tests import compare_vs_benchmark_tests, monthly_returns_matrix
    import plotly.express as px
    import numpy as np

    bt_t1, bt_t2, bt_t3, bt_t4 = st.tabs([
        "Strategy Table & Significance",
        "Underwater Drawdown Curves",
        "Rolling 6M Sharpe Ratio",
        "Monthly Returns Heatmap",
    ])

    with bt_t1:
        sdf = bt["summary"].copy()
        excess_col = "Excess_CAGR_vs_NIFTY" if "Excess_CAGR_vs_NIFTY" in sdf.columns else "Alpha_vs_NIFTY"
        disp = pd.DataFrame({
            "Strategy": sdf["Strategy"],
            "Final Value": sdf["Final_Value_Net"].map(lambda v: format_inr(v, 0)),
            "Gross Ret": sdf["Gross_Return"].map(lambda v: format_pct(v, 1, signed=True)),
            "Net Ret": sdf["Net_Return"].map(lambda v: format_pct(v, 1, signed=True)),
            "CAGR (Net)": sdf["CAGR_Net"].map(lambda v: format_pct(v, 1, signed=True)),
            "Excess CAGR": sdf[excess_col].map(lambda v: format_pct(v, 1, signed=True)),
            "CAPM Alpha": sdf["CAPM_Alpha"].map(lambda v: format_pct(v, 1, signed=True) if pd.notna(v) else "—") if "CAPM_Alpha" in sdf.columns else "—",
            "Vol": sdf["Volatility"].map(lambda v: format_pct(v, 1)),
            "Sharpe": sdf["Sharpe_Net"].map(lambda v: f"{v:.2f}"),
            "Max DD": sdf["Max_Drawdown"].map(lambda v: format_pct(v, 1)),
            "Txn Costs": sdf["Total_Txn_Costs"].map(lambda v: format_inr(v, 0)),
            "Turnover": sdf["Total_Turnover"].map(lambda v: format_pct(v, 1)),
        })
        st.dataframe(disp, width="stretch", hide_index=True)

        st.markdown("**Out-of-Sample Statistical Significance vs NIFTY 50** (Paired t-test & Memmel Sharpe-Difference z-test)")
        sig_rows = []
        rf = st.session_state["risk_free_rate"]
        daily_net = bt["daily_net_returns"]
        b_eval = bt["benchmark_returns"]
        for col in daily_net.columns:
            res_t = compare_vs_benchmark_tests(daily_net[col], b_eval, risk_free_rate=rf)
            if res_t.get("valid"):
                sig_rows.append({
                    "Strategy": col,
                    "Ann. Excess": format_pct(res_t["ann_excess_return"], 2, signed=True),
                    "t-stat": f"{res_t['active_t_stat']:+.2f}",
                    "t p-val": f"{res_t['active_p_value']:.4f}",
                    "Sharpe z-stat": f"{res_t['sharpe_z_stat']:+.2f}",
                    "z p-val": f"{res_t['sharpe_p_value']:.4f}",
                    "Significant (α=0.05)?": "Yes" if (res_t["active_significant"] or res_t["sharpe_significant"]) else "No",
                })
        if sig_rows:
            st.dataframe(pd.DataFrame(sig_rows), width="stretch", hide_index=True)

    with bt_t2:
        fig_dd = go.Figure()
        for i, col in enumerate(net_c.columns):
            is_bench = col == "NIFTY 50"
            rets_s = net_c[col].pct_change().dropna()
            _, dd_s, _, _ = compute_max_drawdown(rets_s)
            fig_dd.add_trace(
                go.Scatter(
                    x=dd_s.index,
                    y=dd_s * 100,
                    mode="lines",
                    name=col,
                    line=dict(
                        color="#94a3b8" if is_bench else CHART_COLORS[i % len(CHART_COLORS)],
                        width=2.1 if is_bench else 1.8,
                        dash="dash" if is_bench else "solid",
                    ),
                )
            )
        style_plotly_fig(fig_dd, height=370, title="Out-of-Sample Drawdown (Peak-to-Trough Underwater Curves)", y_title="Drawdown (%)")
        st.plotly_chart(fig_dd, width="stretch")

    with bt_t3:
        rf_d = st.session_state["risk_free_rate"] / 252.0
        fig_rs = go.Figure()
        daily_net = bt["daily_net_returns"]
        win = 126  # ~6 months
        for i, col in enumerate(daily_net.columns):
            s = daily_net[col]
            roll_mean = (s - rf_d).rolling(win).mean()
            roll_std = s.rolling(win).std()
            roll_sh = (roll_mean / roll_std.replace(0, np.nan)) * np.sqrt(252.0)
            fig_rs.add_trace(go.Scatter(x=roll_sh.index, y=roll_sh, mode="lines", name=col, line=dict(color=CHART_COLORS[i % len(CHART_COLORS)], width=1.9)))
        fig_rs.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
        style_plotly_fig(fig_rs, height=370, title="Rolling 6-Month Annualised Sharpe Ratio (Out-of-Sample)", y_title="Rolling Sharpe")
        st.plotly_chart(fig_rs, width="stretch")

    with bt_t4:
        hm_strat = st.selectbox("Select Strategy for Monthly Heatmap", list(bt["daily_net_returns"].columns) + ["NIFTY 50"], key="bt_hm_strat")
        ser_hm = bt["benchmark_returns"] if hm_strat == "NIFTY 50" else bt["daily_net_returns"][hm_strat]
        m_mat = monthly_returns_matrix(ser_hm)
        if not m_mat.empty:
            fig_hm = px.imshow(
                m_mat * 100,
                text_auto=".1f",
                color_continuous_scale="RdYlGn",
                zmin=-10,
                zmax=10,
                aspect="auto",
                labels=dict(color="Return (%)"),
            )
            style_plotly_fig(fig_hm, height=320, title=f"Calendar Monthly & Annual Returns Heatmap (%) — {hm_strat}")
            fig_hm.update_layout(hovermode="closest")
            st.plotly_chart(fig_hm, width="stretch")

    st.info(bt["survivorship_bias_disclosure"])
    render_disclaimer()
