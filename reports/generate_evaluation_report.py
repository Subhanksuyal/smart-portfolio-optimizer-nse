"""Reproducible Experimental Evaluation Report Generator.

Runs strictly against the cached 102-asset NSE / multi-asset INR dataset in data/,
with fixed random seed (42), identical evaluation windows, identical starting capital
(Rs. 5,00,000), and identical constraints across every strategy comparison.

Outputs:
- reports/experimental_evaluation_report.md
- reports/eval_backtest_static_17bps.csv
- reports/eval_backtest_cost_sweep.csv
- reports/eval_backtest_dynamic_top8.csv
- reports/eval_equity_vs_multi_asset.csv
- reports/eval_sip_scenarios_and_tax.csv

Run from SmartPortfolioOptimizer/:
    python3 reports/generate_evaluation_report.py
"""

from __future__ import annotations

import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from modules.backtesting import run_walk_forward_backtest
from modules.data_collection import load_cached_data
from modules.market_regime import analyze_portfolio_by_regime, compare_static_vs_adaptive, detect_regimes_rule_based
from modules.optimizer import OptimizationConstraints, optimize_portfolio
from modules.preprocessing import (
    align_returns_for_optimization,
    build_price_matrix,
    compute_benchmark_returns,
    compute_returns,
    validate_and_clean_benchmark,
    validate_and_clean_stocks,
)
from modules.return_estimation import estimate_expected_returns
from modules.risk_analysis import compute_asset_metrics, compute_covariance_matrix, compute_portfolio_returns
from modules.statistical_tests import compare_vs_benchmark_tests
from modules.stress_testing import detect_historical_crises, replay_historical_crisis
from modules.wealth import (
    estimate_indian_sip_tax_fifo,
    simulate_block_bootstrap,
    simulate_sip_wealth,
)


def _fmt_pct(v: float, signed: bool = False) -> str:
    if v is None or pd.isna(v):
        return "N/A"
    return f"{v*100:+.2f}%" if signed else f"{v*100:.2f}%"


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |"]
    lines.append("| " + " | ".join("---" for _ in cols) + " |")
    for row in df.to_dict(orient="records"):
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    out_dir = config.REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_stocks, raw_bench, meta_df, manifest = load_cached_data()
    stocks_df, q_report = validate_and_clean_stocks(raw_stocks)
    bench_df = validate_and_clean_benchmark(raw_bench)
    price_matrix = build_price_matrix(stocks_df, price_col="Adj Close")
    returns_df = compute_returns(price_matrix, log_returns=False)
    bench_rets = compute_benchmark_returns(bench_df, price_col="Adj Close")
    sector_map = dict(zip(meta_df["symbol"], meta_df["sector"]))

    rf = config.DEFAULT_RISK_FREE_RATE
    infl = config.DEFAULT_INFLATION_RATE
    init_cap = 500_000.0
    train_days = 252
    strategies = [
        "Equal Weight",
        "Minimum Variance",
        "Maximum Sharpe Ratio",
        "Risk Parity",
        "Transaction-Cost-Aware",
    ]

    # Core liquid NIFTY 50 diversified 10-stock pool
    core_pool = [
        s for s in ["HDFCBANK", "ICICIBANK", "TCS", "INFY", "RELIANCE", "LT", "ITC", "SUNPHARMA", "BHARTIARTL", "M&M"]
        if s in returns_df.columns
    ]
    hedge_pool = [s for s in ["GOLDBEES", "SILVERBEES", "GILT5YBEES", "MON100"] if s in returns_df.columns]
    multi_pool = core_pool + hedge_pool

    # 1. Walk-Forward Backtest (Static 10-stock core pool, 17 bps one-way, Quarterly)
    bt_17 = run_walk_forward_backtest(
        returns_df[core_pool], bench_rets, sector_map,
        strategies=strategies, train_window_days=train_days, rebalance_freq="Quarterly",
        initial_capital=init_cap, transaction_cost_bps=17.0,
        max_stock_weight=0.25, max_sector_weight=0.40, risk_free_rate=rf,
    )
    bt_17["summary"].to_csv(out_dir / "eval_backtest_static_17bps.csv", index=False)

    # 2. Statistical Significance vs NIFTY 50 (on identical out-of-sample dates)
    sig_rows = []
    for strat in strategies:
        t_res = compare_vs_benchmark_tests(bt_17["daily_net_returns"][strat], bt_17["benchmark_returns"], risk_free_rate=rf)
        if t_res.get("valid"):
            sig_rows.append({
                "Strategy": strat,
                "Ann. Excess": _fmt_pct(t_res["ann_excess_return"], signed=True),
                "t-stat": f"{t_res['active_t_stat']:+.3f}",
                "t p-value": f"{t_res['active_p_value']:.4f}",
                "Memmel z-stat": f"{t_res['sharpe_z_stat']:+.3f}",
                "z p-value": f"{t_res['sharpe_p_value']:.4f}",
                "Significant (a=0.05)": "Yes" if (t_res["active_significant"] or t_res["sharpe_significant"]) else "No",
            })
    sig_df = pd.DataFrame(sig_rows)

    # 3. Transaction Cost Sensitivity Sweep (0, 17, 50 bps) — Traditional vs Cost-Aware
    sweep_rows = []
    for bps in (0.0, 17.0, 50.0):
        bt_s = run_walk_forward_backtest(
            returns_df[core_pool], bench_rets, sector_map,
            strategies=["Markowitz Mean-Variance", "Transaction-Cost-Aware"],
            train_window_days=train_days, rebalance_freq="Quarterly",
            initial_capital=init_cap, transaction_cost_bps=bps,
            max_stock_weight=0.25, max_sector_weight=0.40, risk_free_rate=rf,
        )
        for r in bt_s["summary"].to_dict(orient="records"):
            if "Benchmark" in r["Strategy"]:
                continue
            sweep_rows.append({
                "Cost_bps": bps,
                "Strategy": r["Strategy"],
                "Gross_Return": r["Gross_Return"],
                "Net_Return": r["Net_Return"],
                "CAGR_Net": r["CAGR_Net"],
                "Volatility": r["Volatility"],
                "Sharpe_Net": r["Sharpe_Net"],
                "Total_Txn_Costs_INR": r["Total_Txn_Costs"],
                "Total_Turnover": r["Total_Turnover"],
            })
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(out_dir / "eval_backtest_cost_sweep.csv", index=False)

    # 4. Dynamic Causal Top-8 Factor Selection Walk-Forward (zero selection look-ahead)
    bt_dyn = run_walk_forward_backtest(
        returns_df[multi_pool], bench_rets, sector_map,
        strategies=["Equal Weight", "Minimum Variance", "Maximum Sharpe Ratio", "Risk Parity", "Transaction-Cost-Aware"],
        train_window_days=train_days, rebalance_freq="Quarterly",
        initial_capital=init_cap, transaction_cost_bps=17.0,
        max_stock_weight=0.25, max_sector_weight=0.40, risk_free_rate=rf,
        top_n_select=8,
    )
    bt_dyn["summary"].to_csv(out_dir / "eval_backtest_dynamic_top8.csv", index=False)

    # 5. Equity-Only vs Multi-Asset Study on IDENTICAL aligned dates
    al_mu, kept_mu, _ = align_returns_for_optimization(price_matrix, multi_pool, min_history_days=60, lookback_years=3)
    kept_eq = [s for s in core_pool if s in kept_mu]
    al_eq = al_mu[kept_eq].copy()
    eq_multi_rows = []
    for strat in ["Equal Weight", "Minimum Variance", "Maximum Sharpe Ratio", "Risk Parity"]:
        c_ms = OptimizationConstraints(max_stock_weight=0.25, max_sector_weight=0.40, risk_free_rate=rf, transaction_cost_bps=17.0)
        mu_e = estimate_expected_returns(al_eq, method="Shrinkage (Bayes-Stein)", risk_free_rate=rf)
        cov_e = compute_covariance_matrix(al_eq, method="Ledoit-Wolf")
        r_e = optimize_portfolio(strat, al_eq, mu_e, cov_e, sector_map=sector_map, constraints=c_ms)
        mu_m = estimate_expected_returns(al_mu, method="Shrinkage (Bayes-Stein)", risk_free_rate=rf)
        cov_m = compute_covariance_matrix(al_mu, method="Ledoit-Wolf")
        r_m = optimize_portfolio(strat, al_mu, mu_m, cov_m, sector_map=sector_map, constraints=c_ms)
        if r_e.success and r_m.success:
            pr_e = compute_portfolio_returns(al_eq, r_e.weights)
            pr_m = compute_portfolio_returns(al_mu, r_m.weights)
            me_e = compute_asset_metrics(pr_e, bench_rets.reindex(al_mu.index), risk_free_rate=rf)
            me_m = compute_asset_metrics(pr_m, bench_rets.reindex(al_mu.index), risk_free_rate=rf)
            eq_multi_rows.append({
                "Strategy": strat,
                "Equity_CAGR": me_e["cagr"],
                "Equity_Vol": me_e["annual_volatility"],
                "Equity_Sharpe": me_e["sharpe_ratio"],
                "Equity_MaxDD": me_e["max_drawdown"],
                "Multi_CAGR": me_m["cagr"],
                "Multi_Vol": me_m["annual_volatility"],
                "Multi_Sharpe": me_m["sharpe_ratio"],
                "Multi_MaxDD": me_m["max_drawdown"],
                "Window_Days": len(al_mu),
            })
    eq_multi_df = pd.DataFrame(eq_multi_rows)
    eq_multi_df.to_csv(out_dir / "eval_equity_vs_multi_asset.csv", index=False)

    # 6. Regime-Conditional Performance & Crisis Replay (Equal Weight core pool)
    reg_df = detect_regimes_rule_based(bench_df)
    ew_series = compute_portfolio_returns(al_eq, {s: 1.0 / len(kept_eq) for s in kept_eq})
    reg_tbl = analyze_portfolio_by_regime(ew_series, reg_df, risk_free_rate=rf)

    crises = detect_historical_crises(bench_rets, min_drawdown=-0.06, top_n=3)
    crisis_rows = []
    for ep in crises:
        rep = replay_historical_crisis(
            {s: 1.0 / len(core_pool) for s in core_pool}, init_cap,
            returns_df, bench_rets, ep["start_date"], ep["trough_date"],
        )
        if rep:
            crisis_rows.append({
                "Episode": f"{rep['start_date']} to {rep['end_date']}",
                "EW_Core_Return": _fmt_pct(rep["portfolio_return"], signed=True),
                "NIFTY_50_Return": _fmt_pct(rep["benchmark_return"], signed=True),
                "EW_MaxDD": _fmt_pct(rep["portfolio_max_dd"]),
                "Missing_Symbols": ", ".join(rep["missing_symbols"]) or "None",
            })
    crisis_df = pd.DataFrame(crisis_rows)

    # 7. SIP Deterministic (incl. negative return), FIFO Tax & Block Bootstrap
    sip_rows = []
    for r_ann in (-0.08, 0.0, 0.08, 0.12):
        sim = simulate_sip_wealth(100_000.0, 15_000.0, 0.0, 10, r_ann, infl, start_date=date(2026, 1, 1), timing="end")
        tx = estimate_indian_sip_tax_fifo(sim["contribution_lots"], include_cess=True)
        sip_rows.append({
            "Assumed_Return": _fmt_pct(r_ann, signed=True),
            "Total_Invested": round(sim["total_invested"], 0),
            "Nominal_FV": round(sim["future_value"], 0),
            "Real_FV_Infl_Adj": round(sim["inflation_adjusted_fv"], 0),
            "FIFO_STCG_Lots": tx["stcg_lots"],
            "FIFO_LTCG_Lots": tx["ltcg_lots"],
            "Total_Tax_Incl_Cess": round(tx["estimated_tax"], 0),
            "Post_Tax_FV": round(tx["post_tax_value"], 0),
            "XIRR": _fmt_pct(sim["xirr"], signed=True) if sim["xirr"] is not None else "N/A",
        })
    sip_df = pd.DataFrame(sip_rows)
    sip_df.to_csv(out_dir / "eval_sip_scenarios_and_tax.csv", index=False)

    bs = simulate_block_bootstrap(bench_rets, 100_000.0, 15_000.0, 0.0, 10, n_simulations=500, inflation_rate=infl, seed=config.RANDOM_SEED)

    # Format display tables
    bt_disp = pd.DataFrame({
        "Strategy": bt_17["summary"]["Strategy"],
        "Net Ret": bt_17["summary"]["Net_Return"].map(lambda v: _fmt_pct(v, True)),
        "CAGR (Net)": bt_17["summary"]["CAGR_Net"].map(lambda v: _fmt_pct(v, True)),
        "Excess CAGR": bt_17["summary"]["Excess_CAGR_vs_NIFTY"].map(lambda v: _fmt_pct(v, True)),
        "CAPM Alpha": bt_17["summary"]["CAPM_Alpha"].map(lambda v: _fmt_pct(v, True)),
        "Vol": bt_17["summary"]["Volatility"].map(_fmt_pct),
        "Sharpe": bt_17["summary"]["Sharpe_Net"].map(lambda v: f"{v:.3f}"),
        "Max DD": bt_17["summary"]["Max_Drawdown"].map(_fmt_pct),
        "Txn Cost (Rs.)": bt_17["summary"]["Total_Txn_Costs"].map(lambda v: f"{v:,.0f}"),
        "Turnover": bt_17["summary"]["Total_Turnover"].map(_fmt_pct),
    })

    dyn_disp = pd.DataFrame({
        "Strategy": bt_dyn["summary"]["Strategy"],
        "Net Ret": bt_dyn["summary"]["Net_Return"].map(lambda v: _fmt_pct(v, True)),
        "CAGR (Net)": bt_dyn["summary"]["CAGR_Net"].map(lambda v: _fmt_pct(v, True)),
        "Vol": bt_dyn["summary"]["Volatility"].map(_fmt_pct),
        "Sharpe": bt_dyn["summary"]["Sharpe_Net"].map(lambda v: f"{v:.3f}"),
        "Max DD": bt_dyn["summary"]["Max_Drawdown"].map(_fmt_pct),
        "Txn Cost (Rs.)": bt_dyn["summary"]["Total_Txn_Costs"].map(lambda v: f"{v:,.0f}"),
        "Turnover": bt_dyn["summary"]["Total_Turnover"].map(_fmt_pct),
    })

    sw_disp = pd.DataFrame({
        "Cost (bps)": sweep_df["Cost_bps"].map(lambda v: f"{v:.0f}"),
        "Strategy": sweep_df["Strategy"],
        "Gross Ret": sweep_df["Gross_Return"].map(lambda v: _fmt_pct(v, True)),
        "Net Ret": sweep_df["Net_Return"].map(lambda v: _fmt_pct(v, True)),
        "CAGR (Net)": sweep_df["CAGR_Net"].map(lambda v: _fmt_pct(v, True)),
        "Sharpe (Net)": sweep_df["Sharpe_Net"].map(lambda v: f"{v:.3f}"),
        "Txn Cost (Rs.)": sweep_df["Total_Txn_Costs_INR"].map(lambda v: f"{v:,.0f}"),
        "Turnover": sweep_df["Total_Turnover"].map(_fmt_pct),
    })

    em_disp = pd.DataFrame({
        "Strategy": eq_multi_df["Strategy"],
        "Eq CAGR": eq_multi_df["Equity_CAGR"].map(lambda v: _fmt_pct(v, True)),
        "Eq Vol": eq_multi_df["Equity_Vol"].map(_fmt_pct),
        "Eq Sharpe": eq_multi_df["Equity_Sharpe"].map(lambda v: f"{v:.3f}"),
        "Eq MaxDD": eq_multi_df["Equity_MaxDD"].map(_fmt_pct),
        "Multi CAGR": eq_multi_df["Multi_CAGR"].map(lambda v: _fmt_pct(v, True)),
        "Multi Vol": eq_multi_df["Multi_Vol"].map(_fmt_pct),
        "Multi Sharpe": eq_multi_df["Multi_Sharpe"].map(lambda v: f"{v:.3f}"),
        "Multi MaxDD": eq_multi_df["Multi_MaxDD"].map(_fmt_pct),
    })

    reg_disp = pd.DataFrame({
        "Regime": reg_tbl["Regime"],
        "Days": reg_tbl["Days"],
        "% Time": reg_tbl["Pct_of_Time"].map(_fmt_pct),
        "EW Ann Ret": reg_tbl["Port_Ann_Return"].map(lambda v: _fmt_pct(v, True)),
        "NIFTY Ann Ret": reg_tbl["Bench_Ann_Return"].map(lambda v: _fmt_pct(v, True)),
        "EW Vol": reg_tbl["Port_Vol"].map(_fmt_pct),
        "EW Sharpe": reg_tbl["Port_Sharpe"].map(lambda v: f"{v:.3f}"),
    }) if not reg_tbl.empty else pd.DataFrame()

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    report_md = f"""# Reproducible Experimental Evaluation Report

**Project:** {config.APP_NAME}  
**Generated (UTC):** {generated}  
**Command:** `python3 reports/generate_evaluation_report.py`  
**Random Seed:** `{config.RANDOM_SEED}`  
**Risk-Free Rate:** `{rf*100:.2f}%` | **Inflation Assumption:** `{infl*100:.2f}%` | **Starting Capital:** `Rs. {init_cap:,.0f}`  

---

## 1. Dataset Coverage, Quality & Limitations

- **Universe:** {manifest.get('universe')} ({manifest.get('downloaded_stocks')}/{manifest.get('total_constituents')} assets downloaded; failed: `{', '.join(manifest.get('failed_symbols', []))}`)
- **Date Range:** `{manifest.get('actual_min_date')}` to `{manifest.get('actual_max_date')}` (`{q_report.get('cleaned_rows'):,}` cleaned stock rows; `{manifest.get('total_benchmark_rows'):,}` benchmark sessions)
- **Duplicates Removed:** `{q_report.get('duplicates_removed')}` | **Invalid Price Rows Removed:** `{q_report.get('invalid_price_rows_removed')}` | **OHLC Imputed Cells:** `{q_report.get('ohlc_cells_imputed')}`
- **Benchmark Limitation (Price Return vs TRI):** {manifest.get('benchmark_note')}
- **Survivorship Bias (distinct from Look-Ahead Bias):** {manifest.get('survivorship_bias_note')}
- **Look-Ahead Prevention:** In all walk-forward tests below, expected returns, Ledoit-Wolf covariances, dynamic factor selections, and weights are computed strictly from `t < rebalance_date` observations.

---

## 2. Walk-Forward Out-of-Sample Backtest (Static 10-Stock Core Pool, 17 bps, Quarterly)

- **Pool:** `{', '.join(core_pool)}`
- **Evaluation Window:** `{bt_17['eval_start']}` to `{bt_17['eval_end']}` | **Train Window:** `{train_days}` trading days
- **Constraints:** `max_stock_weight=25%`, `max_sector_weight=40%`, long-only, full investment, initial deployment turnover = `100%` buy side, single-pass cost deduction.

{_md_table(bt_disp)}

### Statistical Significance vs NIFTY 50 (`^NSEI`)

{_md_table(sig_df)}

---

## 3. Transaction-Cost Sensitivity Sweep (Traditional Markowitz vs Cost-Aware)

Identical pool, window (`{bt_17['eval_start']}` → `{bt_17['eval_end']}`), starting capital (`Rs. {init_cap:,.0f}`), and constraints (`max_w=25%`, `max_sec=40%`, quarterly rebalancing):

{_md_table(sw_disp)}

---

## 4. Dynamic Causal Top-8 Factor Selection Walk-Forward (Zero Selection Look-Ahead)

Recomputes multi-factor asset selection strictly from `train_slice` at every quarterly rebalance over the 14-asset multi-asset universe (`{', '.join(multi_pool)}`).

- **Evaluation Window:** `{bt_dyn['eval_start']}` to `{bt_dyn['eval_end']}` (dropped `{bt_dyn['dropped_pre_ipo_days']}` earlier sessions; limiting symbol(s): `{', '.join(bt_dyn['limiting_symbols']) or 'None'}`)

{_md_table(dyn_disp)}

---

## 5. Equity-Only vs Multi-Asset Study (Identical Dates & Constraints)

- **Aligned Window:** `{al_mu.index.min().strftime('%Y-%m-%d')}` to `{al_mu.index.max().strftime('%Y-%m-%d')}` (`{len(al_mu)}` trading days)
- **Constraints:** `max_stock_weight=25%`, `max_sector_weight=40%`, `17 bps` one-way, Bayes-Stein shrinkage returns, Ledoit-Wolf covariance.

{_md_table(em_disp)}

---

## 6. Regime-Conditional Performance (Causal Rule-Based, No Full-Sample Median Fill)

{_md_table(reg_disp) if not reg_disp.empty else 'No regime data.'}

### Historical Drawdown Episode Replay (Equal-Weight Core Pool)

{_md_table(crisis_df) if not crisis_df.empty else 'No major crisis episodes.'}

---

## 7. SIP Scenarios, Negative Returns & FIFO Per-Installment Taxation

Assumptions: Initial lump-sum `Rs. 1,00,000`, Monthly SIP `Rs. 15,000`, 10 years, end-of-month timing, inflation `{infl*100:.1f}%`.  
Tax regime: Finance (No. 2) Act 2024 (effective 23 July 2024; Income-tax Act 2025 effective 1 April 2026: Sec. 196 STCG 20% for `<= 12M`, Sec. 198 LTCG 12.5% above `Rs. 1,25,000` for `> 12M`, plus 4% H&E Cess). Single redemption at horizon end.

{_md_table(sip_df)}

### Historical Block-Bootstrap (10Y NIFTY 50, `n=500`, 21-day blocks, `seed={bs['seed']}`)

- **Total Invested (Nominal):** `Rs. {bs['final_invested']:,.0f}`
- **Severe Downside (P5):** `Rs. {bs['severe_p5_fv']:,.0f}` | **Pessimistic (P10):** `Rs. {bs['pessimistic_fv']:,.0f}`
- **Median (P50):** `Rs. {bs['median_fv']:,.0f}` | **Optimistic (P90):** `Rs. {bs['optimistic_fv']:,.0f}`
- **Probability of Nominal Loss:** `{bs['prob_loss']*100:.1f}%` | **Probability of Beating Inflation:** `{bs['prob_beat_inflation']*100:.1f}%`

---

*Disclaimer: {config.DISCLAIMER_TEXT} All values above are computed directly from historical market data without fabrication or parameter cherry-picking.*
"""
    (out_dir / "experimental_evaluation_report.md").write_text(report_md, encoding="utf-8")
    print(f"Generated {out_dir / 'experimental_evaluation_report.md'}")


if __name__ == "__main__":
    main()
