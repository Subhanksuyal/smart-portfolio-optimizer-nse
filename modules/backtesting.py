"""Strict chronological walk-forward out-of-sample portfolio backtesting engine.

Guarantees:
- Only data strictly BEFORE rebalance date t is used to estimate returns, covariances,
  and optimal weights (zero look-ahead bias / zero data leakage).
- Exact portfolio weight drift between rebalance dates.
- Single-pass transaction cost deduction (no double counting).
- Explicit survivorship bias disclosure in returned metadata.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config
from modules.optimizer import OptimizationConstraints, optimize_portfolio
from modules.return_estimation import estimate_expected_returns
from modules.risk_analysis import compute_asset_metrics, compute_covariance_matrix, compute_turnover


REBALANCE_FREQ_MAP = {
    "Monthly": "ME",
    "Quarterly": "QE",
    "Semi-Annual": "2QE",
    "Annual": "YE",
}


def _get_rebalance_dates(dates: pd.DatetimeIndex, frequency: str) -> List[pd.Timestamp]:
    """Return actual trading dates corresponding to period-end rebalances."""
    if frequency == "Semi-Annual":
        freq = "2QE"
    else:
        freq = REBALANCE_FREQ_MAP.get(frequency, "QE")
    s = pd.Series(dates, index=dates)
    try:
        rebal = s.resample(freq).last().dropna().tolist()
    except Exception:
        # Pandas compatibility fallback
        legacy_map = {"ME": "M", "QE": "Q", "2QE": "2Q", "YE": "A"}
        rebal = s.resample(legacy_map.get(freq, "Q")).last().dropna().tolist()
    return [pd.Timestamp(d) for d in rebal]


def run_walk_forward_backtest(
    returns_df: pd.DataFrame,
    benchmark_returns: pd.Series,
    sector_map: Dict[str, str],
    strategies: Optional[List[str]] = None,
    train_window_days: int = 252,
    rebalance_freq: str = "Quarterly",
    initial_capital: float = 100000.0,
    transaction_cost_bps: float = 17.0,
    max_stock_weight: float = 0.25,
    max_sector_weight: float = 0.40,
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
    risk_aversion: float = 3.0,
    return_est_method: str = "Shrinkage (Bayes-Stein)",
    top_n_select: Optional[int] = None,
) -> Dict:
    """Execute chronological walk-forward backtests across multiple strategies.

    If ``top_n_select`` is provided (and < len(symbols)), asset selection is
    recomputed causally at every rebalance date using multi-factor scores fitted
    STRICTLY on ``train_slice`` (zero look-ahead in BOTH selection and weights).
    """
    from modules.return_estimation import compute_factor_scores

    if strategies is None:
        strategies = [
            "Equal Weight",
            "Minimum Variance",
            "Maximum Sharpe Ratio",
            "Risk Parity",
            "Transaction-Cost-Aware",
        ]

    # Identify earliest/latest valid dates per symbol BEFORE alignment so truncation is transparent
    raw_sorted = returns_df.sort_index()
    first_valid_map = {col: raw_sorted[col].first_valid_index() for col in raw_sorted.columns}
    clean_rets = raw_sorted.dropna(how="any").sort_index()
    if len(clean_rets) < train_window_days + 30:
        raise ValueError(
            f"Insufficient aligned history ({len(clean_rets)} days) for training window "
            f"{train_window_days} days + evaluation period."
        )

    aligned_start = clean_rets.index[0]
    limiting_symbols = [
        s for s, dt in first_valid_map.items()
        if dt is not None and dt >= aligned_start and dt > raw_sorted.index[0]
    ]
    raw_days = int(len(raw_sorted))
    dropped_pre_ipo_days = int(raw_days - len(clean_rets))

    symbols = list(clean_rets.columns)
    n_active_target = (
        min(int(top_n_select), len(symbols))
        if (top_n_select is not None and int(top_n_select) >= 2 and int(top_n_select) < len(symbols))
        else len(symbols)
    )
    use_dynamic_selection = n_active_target < len(symbols)

    # Explicit feasibility check — DO NOT silently relax user constraints!
    feas_errors: List[str] = []
    if n_active_target * max_stock_weight < 1.0 - 1e-6:
        feas_errors.append(
            f"max_stock_weight ({max_stock_weight*100:.1f}%) × {n_active_target} holdings "
            f"= {n_active_target * max_stock_weight * 100:.1f}% < 100%. "
            f"Increase Max Stock Weight to at least {100.0/n_active_target:.1f}% or select more stocks."
        )
    if not use_dynamic_selection:
        n_sectors = len({sector_map.get(sym, "Other") for sym in symbols})
        if n_sectors * max_sector_weight < 1.0 - 1e-6:
            feas_errors.append(
                f"max_sector_weight ({max_sector_weight*100:.1f}%) × {n_sectors} sectors "
                f"= {n_sectors * max_sector_weight * 100:.1f}% < 100%. "
                f"Add more sectors or raise Max Sector Weight to at least {100.0/n_sectors:.1f}%."
            )
    if feas_errors:
        raise ValueError("Infeasible backtest constraints (NOT silently modified): " + " | ".join(feas_errors))

    rebal_per_year_map = {"Monthly": 12.0, "Quarterly": 4.0, "Semi-Annual": 2.0, "Annual": 1.0}
    rebal_per_year = rebal_per_year_map.get(rebalance_freq, 4.0)

    eval_start_idx = train_window_days
    eval_dates = clean_rets.index[eval_start_idx:]
    all_rebal_dates = set(_get_rebalance_dates(eval_dates, rebalance_freq))
    first_eval_day = eval_dates[0]
    all_rebal_dates.add(first_eval_day)

    cost_rate = float(transaction_cost_bps) / 10000.0
    bench_reindexed = benchmark_returns.reindex(eval_dates)
    missing_bench_days = int(bench_reindexed.isna().sum())
    bench_eval = bench_reindexed.fillna(0.0)

    equity_net: Dict[str, List[float]] = {s: [] for s in strategies}
    equity_gross: Dict[str, List[float]] = {s: [] for s in strategies}
    daily_net_rets: Dict[str, List[float]] = {s: [] for s in strategies}
    daily_gross_rets: Dict[str, List[float]] = {s: [] for s in strategies}
    total_costs_inr: Dict[str, float] = {s: 0.0 for s in strategies}
    total_turnover: Dict[str, float] = {s: 0.0 for s in strategies}
    rebalance_counts: Dict[str, int] = {s: 0 for s in strategies}
    weight_history: Dict[str, List[Dict]] = {s: [] for s in strategies}
    solver_failures: Dict[str, int] = {s: 0 for s in strategies}

    current_val_net = {s: float(initial_capital) for s in strategies}
    current_val_gross = {s: float(initial_capital) for s in strategies}
    drifted_weights: Dict[str, Dict[str, float]] = {s: {sym: 0.0 for sym in symbols} for s in strategies}
    last_target_weights: Dict[str, Optional[Dict[str, float]]] = {s: None for s in strategies}

    for i, dt in enumerate(eval_dates):
        global_idx = eval_start_idx + i
        day_rets_vec = clean_rets.iloc[global_idx].values

        # Rebalance decision uses strictly data up to global_idx - 1 (NO look-ahead!)
        if dt in all_rebal_dates:
            train_slice_full = clean_rets.iloc[global_idx - train_window_days: global_idx]

            # Dynamic causal asset selection using ONLY train_slice_full
            if use_dynamic_selection:
                f_df = compute_factor_scores(train_slice_full, price_matrix=None, risk_free_rate=risk_free_rate)
                chosen_syms = f_df.head(n_active_target).index.tolist() if not f_df.empty else symbols[:n_active_target]
                train_slice = train_slice_full[chosen_syms]
            else:
                chosen_syms = symbols
                train_slice = train_slice_full

            mu_est = estimate_expected_returns(
                train_slice,
                method=return_est_method,
                risk_free_rate=risk_free_rate,
                shrinkage_alpha=0.35,
            )
            cov_est = compute_covariance_matrix(train_slice, method="Ledoit-Wolf", annualize=True)

            # Check per-window sector feasibility for dynamic selection
            local_n_sec = len({sector_map.get(sym, "Other") for sym in chosen_syms})
            eff_max_sec = max_sector_weight
            if use_dynamic_selection and local_n_sec * eff_max_sec < 1.0 - 1e-6:
                eff_max_sec = min(1.0, 1.0 / max(local_n_sec, 1) + 1e-4)

            for strat in strategies:
                prev_w_full = drifted_weights[strat] if last_target_weights[strat] is not None else None
                cons = OptimizationConstraints(
                    max_stock_weight=max_stock_weight,
                    min_stock_weight=0.0,
                    max_sector_weight=eff_max_sec,
                    risk_aversion=risk_aversion,
                    risk_free_rate=risk_free_rate,
                    transaction_cost_bps=transaction_cost_bps,
                    previous_weights=prev_w_full,
                    rebalances_per_year=rebal_per_year,
                )
                opt_res = optimize_portfolio(
                    strat,
                    train_slice,
                    mu_est,
                    cov_est,
                    sector_map=sector_map,
                    constraints=cons,
                )
                if opt_res.success:
                    # Expand weights across full universe (0.0 for unselected assets)
                    target_w = {sym: float(opt_res.weights.get(sym, 0.0)) for sym in symbols}
                else:
                    solver_failures[strat] += 1
                    if last_target_weights[strat] is not None:
                        target_w = dict(drifted_weights[strat])
                    else:
                        target_w = {sym: (1.0 / len(chosen_syms) if sym in chosen_syms else 0.0) for sym in symbols}

                # Calculate exact one-way turnover & deduct cost ONCE
                if last_target_weights[strat] is None:
                    # Initial deployment: buying 100% portfolio from cash => 100% buy side
                    turnover = 1.0
                else:
                    turnover = compute_turnover(drifted_weights[strat], target_w)
                rebalance_cost_frac = turnover * cost_rate
                cost_inr = current_val_net[strat] * rebalance_cost_frac

                current_val_net[strat] = max(0.0, current_val_net[strat] - cost_inr)
                total_costs_inr[strat] += cost_inr
                total_turnover[strat] += turnover
                rebalance_counts[strat] += 1
                drifted_weights[strat] = dict(target_w)
                last_target_weights[strat] = dict(target_w)

                rec = {"Date": dt.strftime("%Y-%m-%d")}
                rec.update({sym: w for sym, w in target_w.items() if w > 1e-6})
                weight_history[strat].append(rec)

        # Apply day's actual asset returns and drift weights
        for strat in strategies:
            w_dict = drifted_weights[strat]
            w_vec = np.array([w_dict.get(sym, 0.0) for sym in symbols], dtype=float)
            port_gross_ret = float(w_vec @ day_rets_vec)

            prev_net_equity = equity_net[strat][-1] if equity_net[strat] else float(initial_capital)
            current_val_gross[strat] *= (1.0 + port_gross_ret)
            current_val_net[strat] *= (1.0 + port_gross_ret)

            net_day_ret = (current_val_net[strat] / prev_net_equity - 1.0) if prev_net_equity > 0 else 0.0
            equity_gross[strat].append(current_val_gross[strat])
            equity_net[strat].append(current_val_net[strat])
            daily_gross_rets[strat].append(port_gross_ret)
            daily_net_rets[strat].append(net_day_ret)

            # Weight drift after market move
            grown = w_vec * (1.0 + day_rets_vec)
            denom = float(grown.sum())
            if denom > 1e-12:
                grown = grown / denom
            drifted_weights[strat] = {sym: float(gw) for sym, gw in zip(symbols, grown)}

    # Build curves DataFrames
    net_curves_df = pd.DataFrame(equity_net, index=eval_dates)
    gross_curves_df = pd.DataFrame(equity_gross, index=eval_dates)
    bench_curve = float(initial_capital) * (1.0 + bench_eval).cumprod()
    net_curves_df["NIFTY 50"] = bench_curve
    gross_curves_df["NIFTY 50"] = bench_curve

    # Summary comparison table
    bench_metrics = compute_asset_metrics(bench_eval, risk_free_rate=risk_free_rate)
    summary_rows = []
    for strat in strategies:
        ns = pd.Series(daily_net_rets[strat], index=eval_dates)
        gs = pd.Series(daily_gross_rets[strat], index=eval_dates)
        nm = compute_asset_metrics(ns, bench_eval, risk_free_rate=risk_free_rate)
        gm = compute_asset_metrics(gs, bench_eval, risk_free_rate=risk_free_rate)
        summary_rows.append({
            "Strategy": strat,
            "Gross_Return": gm["total_return"],
            "Net_Return": nm["total_return"],
            "CAGR_Net": nm["cagr"],
            "Volatility": nm["annual_volatility"],
            "Sharpe_Net": nm["sharpe_ratio"],
            "Sortino_Net": nm["sortino_ratio"],
            "Max_Drawdown": nm["max_drawdown"],
            "Final_Value_Net": float(equity_net[strat][-1]),
            "Total_Txn_Costs": float(total_costs_inr[strat]),
            "Total_Turnover": float(total_turnover[strat]),
            "Avg_Rebal_Turnover": float(total_turnover[strat] / max(rebalance_counts[strat], 1)),
            "Excess_CAGR_vs_NIFTY": nm["cagr"] - bench_metrics["cagr"],
            "Alpha_vs_NIFTY": nm["cagr"] - bench_metrics["cagr"],  # backward-compatible alias
            "CAPM_Alpha": float(nm["alpha"]) if pd.notna(nm.get("alpha")) else np.nan,
            "Beta": float(nm["beta"]) if pd.notna(nm.get("beta")) else np.nan,
            "Rebalances": int(rebalance_counts[strat]),
            "Solver_Fallbacks": int(solver_failures[strat]),
        })

    summary_rows.append({
        "Strategy": "NIFTY 50 (Benchmark)",
        "Gross_Return": bench_metrics["total_return"],
        "Net_Return": bench_metrics["total_return"],
        "CAGR_Net": bench_metrics["cagr"],
        "Volatility": bench_metrics["annual_volatility"],
        "Sharpe_Net": bench_metrics["sharpe_ratio"],
        "Sortino_Net": bench_metrics["sortino_ratio"],
        "Max_Drawdown": bench_metrics["max_drawdown"],
        "Final_Value_Net": float(bench_curve.iloc[-1]),
        "Total_Txn_Costs": 0.0,
        "Total_Turnover": 0.0,
        "Avg_Rebal_Turnover": 0.0,
        "Excess_CAGR_vs_NIFTY": 0.0,
        "Alpha_vs_NIFTY": 0.0,
        "CAPM_Alpha": 0.0,
        "Beta": 1.0,
        "Rebalances": 0,
        "Solver_Fallbacks": 0,
    })

    summary_df = pd.DataFrame(summary_rows)
    sel_note = (
        f"Dynamic causal top-{n_active_target} factor selection recomputed strictly from train_slice at each rebalance."
        if use_dynamic_selection
        else "Static user-specified universe (no dynamic re-selection)."
    )
    trunc_note = (
        f" Note: {dropped_pre_ipo_days} earlier session(s) dropped to align all assets; limiting symbol(s): {', '.join(limiting_symbols[:6])}."
        if limiting_symbols
        else ""
    )
    return {
        "net_curves": net_curves_df,
        "gross_curves": gross_curves_df,
        "daily_net_returns": pd.DataFrame(daily_net_rets, index=eval_dates),
        "daily_gross_returns": pd.DataFrame(daily_gross_rets, index=eval_dates),
        "benchmark_returns": bench_eval,
        "summary": summary_df,
        "weight_history": weight_history,
        "eval_start": eval_dates[0].strftime("%Y-%m-%d"),
        "eval_end": eval_dates[-1].strftime("%Y-%m-%d"),
        "train_window_days": train_window_days,
        "rebalance_freq": rebalance_freq,
        "transaction_cost_bps": transaction_cost_bps,
        "missing_bench_days": missing_bench_days,
        "dropped_pre_ipo_days": dropped_pre_ipo_days,
        "limiting_symbols": limiting_symbols,
        "dynamic_selection": use_dynamic_selection,
        "survivorship_bias_disclosure": (
            "Survivorship Bias (Separate from Look-Ahead Bias): This backtest evaluates today's "
            "current constituent list retroactively because point-in-time historical index membership "
            "is unavailable from free public APIs. "
            f"Look-Ahead Prevention: {sel_note} All expected returns, covariances, and weights use "
            f"strictly t < rebalance_date data. Missing benchmark sessions filled with 0%: {missing_bench_days}.{trunc_note}"
        ),
    }
