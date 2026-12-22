"""Explainable Portfolio Intelligence engine grounded strictly in computed metrics."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config
from modules.optimizer import OptimizationConstraints, OptimizationResult, optimize_portfolio
from modules.risk_analysis import compute_asset_metrics, compute_risk_contributions


def generate_portfolio_insights(
    result: OptimizationResult,
    returns_df: pd.DataFrame,
    expected_returns: pd.Series,
    cov_df: pd.DataFrame,
    sector_map: Dict[str, str],
    eligible_universe: List[str],
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
) -> Dict:
    """Produce structured, metric-backed explanations for portfolio decisions."""
    if not result.success or not result.weights:
        return {"summary": [], "stock_reasons": [], "excluded_reasons": [], "risk_drivers": [], "sector_warnings": []}

    weights = result.weights
    selected = [s for s, w in weights.items() if w > 0.005]
    excluded = [s for s in eligible_universe if weights.get(s, 0.0) <= 0.005]

    rc_df = result.risk_contrib_df.copy()
    if rc_df.empty and selected:
        syms = list(weights.keys())
        w_arr = np.array([weights[s] for s in syms])
        rc_df = compute_risk_contributions(w_arr, cov_df.loc[syms, syms].values, syms)
    rc_map = rc_df.set_index("Symbol").to_dict(orient="index") if not rc_df.empty else {}

    # Top risk contributor
    top_rc_row = rc_df.sort_values("Risk_Contribution_Pct", ascending=False).iloc[0] if not rc_df.empty else None
    summary = []
    if top_rc_row is not None:
        summary.append(
            f"**Highest Risk Contributor:** `{top_rc_row['Symbol']}` carries "
            f"**{top_rc_row['Weight']*100:.1f}%** capital weight but drives "
            f"**{top_rc_row['Risk_Contribution_Pct']*100:.1f}%** of total portfolio variance "
            f"(individual volatility: {top_rc_row['Individual_Vol']*100:.1f}%)."
        )

    div = result.diversification
    if div:
        summary.append(
            f"**Diversification Effect:** Effective number of equal-sized bets is "
            f"**{div.get('effective_n', 0):.1f}** (Stock HHI: **{div.get('hhi_stock', 0):.0f}**) "
            f"with a Diversification Ratio of **{div.get('diversification_ratio', 1):.2f}x** "
            f"(values >1.0 confirm correlation reduces combined volatility)."
        )

    # Sector concentration warnings
    sector_warnings = []
    sec_weights = div.get("sector_weights", {}) if div else {}
    for sec, sw in sorted(sec_weights.items(), key=lambda x: x[1], reverse=True):
        if sw >= 0.30:
            sector_warnings.append(
                f"**{sec}** represents **{sw*100:.1f}%** of capital — elevated concentration risk. "
                f"A 20% drawdown in {sec} alone would shave roughly **{-sw*20:.1f}%** off total portfolio value."
            )
    if sec_weights:
        top_sec, top_sw = max(sec_weights.items(), key=lambda x: x[1])
        summary.append(
            f"**Largest Sector Exposure:** `{top_sec}` accounts for **{top_sw*100:.1f}%** across "
            f"**{div.get('n_sectors', 0)}** active sector(s)."
        )

    # Why each stock was selected & weighted (compute correlation matrix once)
    sel_cols = [s for s in selected if s in returns_df.columns]
    corr_mat = returns_df[sel_cols].corr() if len(sel_cols) > 1 else pd.DataFrame()
    stock_reasons = []
    for sym in sorted(selected, key=lambda s: weights[s], reverse=True):
        wt = weights[sym]
        er = float(expected_returns.get(sym, 0.0))
        iv = float(rc_map.get(sym, {}).get("Individual_Vol", 0.0))
        rc_p = float(rc_map.get(sym, {}).get("Risk_Contribution_Pct", 0.0))
        sh = (er - risk_free_rate) / iv if iv > 1e-10 else 0.0
        sec = sector_map.get(sym, "Other")

        if not corr_mat.empty and sym in corr_mat.columns:
            avg_corr = float(corr_mat[sym].drop(sym, errors="ignore").mean())
        elif sym in returns_df.columns and len(selected) == 1:
            avg_corr = 1.0
        else:
            avg_corr = np.nan

        if result.method == "Minimum Variance":
            driver = f"Low volatility ({iv*100:.1f}%) and average correlation ({avg_corr:.2f}) reduce portfolio variance."
        elif result.method == "Risk Parity":
            driver = f"Inverse-risk sizing achieves {rc_p*100:.1f}% risk contribution (vol: {iv*100:.1f}%)."
        elif result.method == "Equal Weight":
            driver = "Baseline equal-allocation rule across all eligible holdings."
        else:
            driver = (
                f"Estimated return {er*100:.1f}%, vol {iv*100:.1f}% (Sharpe {sh:.2f}), "
                f"avg correlation {avg_corr:.2f}. Drives {rc_p*100:.1f}% of portfolio risk."
            )
        stock_reasons.append({
            "Symbol": sym,
            "Sector": sec,
            "Weight": wt,
            "Est_Return": er,
            "Volatility": iv,
            "Sharpe": sh,
            "Avg_Corr": avg_corr,
            "Risk_Share": rc_p,
            "Reason": driver,
        })

    # Why other eligible stocks were excluded / near-zero weight
    excluded_reasons = []
    med_sharpe = float(np.median([r["Sharpe"] for r in stock_reasons])) if stock_reasons else 0.0
    med_vol = float(np.median([r["Volatility"] for r in stock_reasons])) if stock_reasons else 0.2
    max_excluded_display = 25
    for sym in excluded[:max_excluded_display]:
        er = float(expected_returns.get(sym, 0.0))
        iv = float(np.sqrt(max(float(cov_df.loc[sym, sym]), 0.0))) if (sym in cov_df.columns) else (
            float(returns_df[sym].std() * np.sqrt(config.TRADING_DAYS_PER_YEAR)) if sym in returns_df.columns else 0.0
        )
        sh = (er - risk_free_rate) / iv if iv > 1e-10 else 0.0
        sec = sector_map.get(sym, "Other")
        reasons = []
        if sh < med_sharpe - 0.15:
            reasons.append(f"lower risk-adjusted return (Sharpe {sh:.2f} vs portfolio median {med_sharpe:.2f})")
        if iv > med_vol * 1.15:
            reasons.append(f"higher volatility ({iv*100:.1f}% vs {med_vol*100:.1f}%)")
        if sec_weights.get(sec, 0.0) >= 0.25:
            reasons.append(f"sector `{sec}` already holds {sec_weights[sec]*100:.1f}% exposure")
        if not reasons:
            reasons.append("dominated by higher-scoring correlated peers under active constraints")
        excluded_reasons.append({
            "Symbol": sym,
            "Sector": sec,
            "Est_Return": er,
            "Volatility": iv,
            "Sharpe": sh,
            "Exclusion_Reason": "; ".join(reasons).capitalize() + ".",
        })

    return {
        "summary": summary,
        "stock_reasons": stock_reasons,
        "excluded_reasons": excluded_reasons,
        "excluded_omitted_count": max(0, len(excluded) - max_excluded_display),
        "risk_drivers": rc_df.sort_values("Risk_Contribution_Pct", ascending=False).to_dict(orient="records") if not rc_df.empty else [],
        "sector_warnings": sector_warnings,
    }


def leave_one_out_impact(
    weights: Dict[str, float],
    expected_returns: pd.Series,
    cov_df: pd.DataFrame,
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
) -> pd.DataFrame:
    """Measure exact change in return, volatility, and Sharpe if each holding is removed and renormalised."""
    active = {s: w for s, w in weights.items() if w > 0.005 and s in cov_df.columns and s in expected_returns.index}
    if len(active) < 2:
        return pd.DataFrame()

    syms = list(active.keys())
    w_base = np.array([active[s] for s in syms], dtype=float)
    w_base = w_base / w_base.sum()
    mu_b = expected_returns.loc[syms].values
    cov_b = cov_df.loc[syms, syms].values

    base_ret = float(mu_b @ w_base)
    base_vol = float(np.sqrt(max(float(w_base.T @ cov_b @ w_base), 0.0)))
    base_sharpe = (base_ret - risk_free_rate) / base_vol if base_vol > 1e-10 else 0.0

    rows = []
    for drop_sym in syms:
        rem = [s for s in syms if s != drop_sym]
        w_r = np.array([active[s] for s in rem], dtype=float)
        w_r = w_r / w_r.sum()
        r_new = float(expected_returns.loc[rem].values @ w_r)
        v_new = float(np.sqrt(max(float(w_r.T @ cov_df.loc[rem, rem].values @ w_r), 0.0)))
        s_new = (r_new - risk_free_rate) / v_new if v_new > 1e-10 else 0.0
        rows.append({
            "Removed_Stock": drop_sym,
            "Original_Weight": active[drop_sym],
            "New_Return": r_new,
            "Delta_Return": r_new - base_ret,
            "New_Vol": v_new,
            "Delta_Vol": v_new - base_vol,
            "New_Sharpe": s_new,
            "Delta_Sharpe": s_new - base_sharpe,
        })
    return pd.DataFrame(rows).sort_values("Delta_Sharpe", ascending=True).reset_index(drop=True)


def run_sensitivity_analysis(
    method: str,
    returns_df: pd.DataFrame,
    expected_returns: pd.Series,
    cov_df: pd.DataFrame,
    sector_map: Dict[str, str],
    base_constraints: OptimizationConstraints,
    rf_values: Optional[List[float]] = None,
    max_weight_values: Optional[List[float]] = None,
) -> Dict[str, pd.DataFrame]:
    """Evaluate portfolio sensitivity to changes in risk-free rate and max stock weight."""
    if rf_values is None:
        rf_values = [0.04, 0.055, 0.068, 0.08, 0.095]
    if max_weight_values is None:
        max_weight_values = [0.12, 0.15, 0.20, 0.25, 0.35]

    rf_rows = []
    for rf in rf_values:
        c = OptimizationConstraints(
            max_stock_weight=base_constraints.max_stock_weight,
            min_stock_weight=base_constraints.min_stock_weight,
            max_sector_weight=base_constraints.max_sector_weight,
            min_holdings=base_constraints.min_holdings,
            max_turnover=base_constraints.max_turnover,
            volatility_cap=base_constraints.volatility_cap,
            risk_aversion=base_constraints.risk_aversion,
            risk_free_rate=rf,
            transaction_cost_bps=base_constraints.transaction_cost_bps,
            previous_weights=base_constraints.previous_weights,
            rebalances_per_year=base_constraints.rebalances_per_year,
        )
        res = optimize_portfolio(method, returns_df, expected_returns, cov_df, sector_map, constraints=c)
        if res.success:
            rf_rows.append({
                "Risk_Free_Rate": rf,
                "Expected_Return": res.expected_return,
                "Volatility": res.expected_volatility,
                "Sharpe_Ratio": res.sharpe_ratio,
                "Effective_N": res.diversification.get("effective_n", 0.0),
            })

    mw_rows = []
    for mw in max_weight_values:
        c = OptimizationConstraints(
            max_stock_weight=mw,
            min_stock_weight=base_constraints.min_stock_weight,
            max_sector_weight=base_constraints.max_sector_weight,
            min_holdings=base_constraints.min_holdings,
            max_turnover=base_constraints.max_turnover,
            volatility_cap=base_constraints.volatility_cap,
            risk_aversion=base_constraints.risk_aversion,
            risk_free_rate=base_constraints.risk_free_rate,
            transaction_cost_bps=base_constraints.transaction_cost_bps,
            previous_weights=base_constraints.previous_weights,
            rebalances_per_year=base_constraints.rebalances_per_year,
        )
        res = optimize_portfolio(method, returns_df, expected_returns, cov_df, sector_map, constraints=c)
        if res.success:
            mw_rows.append({
                "Max_Stock_Weight": mw,
                "Expected_Return": res.expected_return,
                "Volatility": res.expected_volatility,
                "Sharpe_Ratio": res.sharpe_ratio,
                "Effective_N": res.diversification.get("effective_n", 0.0),
                "Max_Actual_Weight": res.diversification.get("max_stock_weight", 0.0),
            })

    return {
        "rf_sensitivity": pd.DataFrame(rf_rows),
        "max_weight_sensitivity": pd.DataFrame(mw_rows),
    }
