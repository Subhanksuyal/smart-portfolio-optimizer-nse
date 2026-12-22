"""Market crash, sector shock, individual stock shock, and historical crisis stress testing."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config
from modules.risk_analysis import compute_beta_alpha, compute_max_drawdown


def apply_stress_scenario(
    weights: Dict[str, float],
    portfolio_value: float,
    sector_map: Dict[str, str],
    returns_df: pd.DataFrame,
    benchmark_returns: pd.Series,
    market_shock: float = 0.0,
    sector_shocks: Optional[Dict[str, float]] = None,
    stock_shocks: Optional[Dict[str, float]] = None,
    use_beta_scaling: bool = True,
    vol_multiplier: float = 1.0,
) -> Dict:
    """Apply combined market, sector, and individual-stock stress shocks.

    Shock values are negative decimals for declines (e.g. -0.20 means -20% crash).
    """
    sector_shocks = sector_shocks or {}
    stock_shocks = stock_shocks or {}

    rows = []
    total_loss_inr = 0.0
    for sym, w in weights.items():
        if w <= 1e-6:
            continue
        sec = sector_map.get(sym, "Other")
        holding_val = float(w) * float(portfolio_value)

        # Estimate beta for market shock propagation
        beta = 1.0
        if use_beta_scaling and sym in returns_df.columns and len(benchmark_returns) > 20:
            ba = compute_beta_alpha(returns_df[sym], benchmark_returns)
            if not np.isnan(ba["beta"]):
                beta = float(np.clip(ba["beta"], -1.0, 2.5))

        mkt_impact = market_shock * beta if market_shock != 0 else 0.0
        sec_impact = float(sector_shocks.get(sec, 0.0))
        stk_impact = float(stock_shocks.get(sym, 0.0))

        # Multiplicative compounding prevents impossible < -100% loss on single stock
        combined_factor = (1.0 + mkt_impact) * (1.0 + sec_impact) * (1.0 + stk_impact)
        net_shock = max(-0.99, combined_factor - 1.0)
        # Apply optional high-volatility tail stress amplifier
        if vol_multiplier > 1.0 and net_shock < 0:
            net_shock = max(-0.99, net_shock * (1.0 + 0.25 * (vol_multiplier - 1.0)))

        pnl = holding_val * net_shock
        total_loss_inr += pnl

        rows.append({
            "Symbol": sym,
            "Sector": sec,
            "Weight": float(w),
            "Beta": beta,
            "Initial_Value": holding_val,
            "Shock_Pct": net_shock,
            "Estimated_PnL": pnl,
            "Remaining_Value": holding_val + pnl,
        })

    stock_df = pd.DataFrame(rows).sort_values("Estimated_PnL", ascending=True).reset_index(drop=True) if rows else pd.DataFrame()

    sector_df = pd.DataFrame()
    if not stock_df.empty:
        sector_df = (
            stock_df.groupby("Sector", as_index=False)
            .agg(
                Weight=("Weight", "sum"),
                Initial_Value=("Initial_Value", "sum"),
                Estimated_PnL=("Estimated_PnL", "sum"),
                Remaining_Value=("Remaining_Value", "sum"),
            )
            .sort_values("Estimated_PnL", ascending=True)
            .reset_index(drop=True)
        )
        sector_df["Impact_Pct"] = sector_df["Estimated_PnL"] / sector_df["Initial_Value"].replace(0, np.nan)

    remaining_val = portfolio_value + total_loss_inr
    port_shock_pct = total_loss_inr / portfolio_value if portfolio_value > 0 else 0.0
    bench_loss_inr = portfolio_value * market_shock

    # Vulnerability score 0-100 based on stressed loss magnitude vs benchmark
    vuln_score = float(np.clip(abs(min(0.0, port_shock_pct)) / 0.40 * 100.0, 0.0, 100.0))
    if vuln_score < 25:
        vuln_label = "Low Vulnerability"
    elif vuln_score < 55:
        vuln_label = "Moderate Vulnerability"
    else:
        vuln_label = "High Vulnerability"

    return {
        "initial_value": float(portfolio_value),
        "estimated_pnl": float(total_loss_inr),
        "estimated_return_pct": float(port_shock_pct),
        "remaining_value": float(remaining_val),
        "benchmark_shock_pct": float(market_shock),
        "benchmark_pnl": float(bench_loss_inr),
        "relative_impact_pct": float(port_shock_pct - market_shock),
        "vulnerability_score": vuln_score,
        "vulnerability_label": vuln_label,
        "stock_impact": stock_df,
        "sector_impact": sector_df,
    }


def detect_historical_crises(
    benchmark_returns: pd.Series,
    min_drawdown: float = -0.07,
    top_n: int = 5,
) -> List[Dict]:
    """Automatically detect major historical peak-to-trough drawdowns in the benchmark dataset."""
    s = benchmark_returns.dropna().sort_index()
    if len(s) < 30:
        return []
    wealth = (1.0 + s).cumprod()
    running_max = wealth.cummax()
    dd = (wealth / running_max) - 1.0

    # Identify distinct drawdown episodes where dd <= min_drawdown
    episodes: List[Dict] = []
    in_dd = False
    ep_start = None
    ep_trough = None
    ep_min = 0.0

    for dt, val in dd.items():
        if val < -0.01 and not in_dd:
            in_dd = True
            ep_start = dt
            ep_trough = dt
            ep_min = val
        elif in_dd:
            if val < ep_min:
                ep_min = val
                ep_trough = dt
            if val >= -0.005:
                if ep_min <= min_drawdown:
                    episodes.append({
                        "start_date": ep_start,
                        "trough_date": ep_trough,
                        "recovery_date": dt,
                        "max_drawdown": float(ep_min),
                    })
                in_dd = False

    # Capture ongoing drawdown at end of dataset
    if in_dd and ep_min <= min_drawdown:
        episodes.append({
            "start_date": ep_start,
            "trough_date": ep_trough,
            "recovery_date": s.index[-1],
            "max_drawdown": float(ep_min),
        })

    episodes = sorted(episodes, key=lambda e: e["max_drawdown"])[:top_n]
    for i, ep in enumerate(episodes):
        ep["label"] = (
            f"Episode {i+1}: {ep['start_date'].strftime('%b %Y')} → "
            f"{ep['trough_date'].strftime('%b %Y')} (NIFTY {ep['max_drawdown']*100:.1f}%)"
        )
    return episodes


def replay_historical_crisis(
    weights: Dict[str, float],
    portfolio_value: float,
    returns_df: pd.DataFrame,
    benchmark_returns: pd.Series,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> Dict:
    """Replay actual historical daily returns during a detected market drawdown window.

    Excludes holdings that had not listed yet (all-NaN in the window) and explicitly
    reports them in ``missing_symbols`` rather than fabricating 0% crisis returns.
    """
    syms = [s for s in weights.keys() if s in returns_df.columns and weights[s] > 0]
    if not syms:
        return {}
    raw_r = returns_df.loc[(returns_df.index >= start_date) & (returns_df.index <= end_date), syms]
    sub_b = benchmark_returns.loc[(benchmark_returns.index >= start_date) & (benchmark_returns.index <= end_date)].dropna()
    if raw_r.empty:
        return {}

    # Strictly align dates with benchmark when benchmark data exists
    if not sub_b.empty:
        common_idx = raw_r.index.intersection(sub_b.index)
        if not common_idx.empty:
            raw_r = raw_r.loc[common_idx]
            sub_b = sub_b.loc[common_idx]

    missing_symbols = [s for s in syms if raw_r[s].notna().sum() == 0]
    active_syms = [s for s in syms if s not in missing_symbols]
    if not active_syms:
        return {}

    partial_missing = [s for s in active_syms if raw_r[s].isna().any()]
    sub_r = raw_r[active_syms].fillna(0.0)

    w = np.array([weights[s] for s in active_syms], dtype=float)
    w = w / w.sum()
    port_r = pd.Series(sub_r.values @ w, index=sub_r.index)
    port_curve = portfolio_value * (1.0 + port_r).cumprod()
    bench_curve = portfolio_value * (1.0 + sub_b).cumprod() if not sub_b.empty else pd.Series(dtype=float)

    port_ret = float((1.0 + port_r).prod() - 1.0)
    bench_ret = float((1.0 + sub_b).prod() - 1.0) if not sub_b.empty else 0.0
    p_dd, _, _, _ = compute_max_drawdown(port_r)
    b_dd, _, _, _ = compute_max_drawdown(sub_b) if not sub_b.empty else (0.0, pd.Series(dtype=float), None, None)

    stock_losses = []
    for s, wt in zip(active_syms, w):
        sr = float((1.0 + sub_r[s]).prod() - 1.0)
        init_v = portfolio_value * wt
        stock_losses.append({
            "Symbol": s,
            "Weight": wt,
            "Initial_Value": init_v,
            "Period_Return": sr,
            "PnL": init_v * sr,
        })

    return {
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "portfolio_return": port_ret,
        "benchmark_return": bench_ret,
        "portfolio_pnl": portfolio_value * port_ret,
        "remaining_value": portfolio_value * (1.0 + port_ret),
        "portfolio_max_dd": p_dd,
        "benchmark_max_dd": b_dd,
        "port_curve": port_curve,
        "bench_curve": bench_curve,
        "stock_breakdown": pd.DataFrame(stock_losses).sort_values("PnL"),
        "missing_symbols": missing_symbols,
        "partial_missing_symbols": partial_missing,
        "rebalance_assumption": "Daily constant-weight portfolio replay across active holdings.",
    }
