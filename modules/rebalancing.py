"""Smart portfolio rebalancing drift tracker and trade-simulation module."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from modules.risk_analysis import compute_covariance_matrix, compute_diversification_metrics


def simulate_rebalancing(
    target_weights: Dict[str, float],
    current_values: Dict[str, float],
    latest_prices: Dict[str, float],
    sector_map: Dict[str, str],
    returns_df: Optional[pd.DataFrame] = None,
    cost_bps: float = 17.0,
    mode: str = "Threshold-Based",
    drift_threshold_pct: float = 0.03,
) -> Dict:
    """Compare target vs current drifted allocation and simulate cost-aware rebalancing trades.

    Does NOT execute real trades — purely analytical simulation.
    """
    all_syms = sorted(set(target_weights.keys()) | set(current_values.keys()))
    total_val = float(sum(max(0.0, current_values.get(s, 0.0)) for s in all_syms))
    if total_val <= 0:
        return {"error": "Total current portfolio value must be greater than zero."}

    # Normalise target weights
    t_sum = sum(max(0.0, target_weights.get(s, 0.0)) for s in all_syms)
    if t_sum <= 0:
        return {"error": "Target weights must sum to a positive value."}
    norm_target = {s: max(0.0, target_weights.get(s, 0.0)) / t_sum for s in all_syms}
    curr_weights = {s: max(0.0, current_values.get(s, 0.0)) / total_val for s in all_syms}

    cost_rate = float(cost_bps) / 10000.0
    max_abs_drift = max(abs(curr_weights[s] - norm_target[s]) for s in all_syms)
    needs_rebalance = True if mode != "Threshold-Based" else (max_abs_drift >= drift_threshold_pct)

    rows = []
    total_buy_value = 0.0
    total_sell_value = 0.0
    total_executed_abs_weight = 0.0
    whole_share_buy_val = 0.0
    whole_share_sell_val = 0.0

    for s in all_syms:
        tw = norm_target[s]
        cw = curr_weights[s]
        diff_w = tw - cw
        curr_v = max(0.0, current_values.get(s, 0.0))
        targ_v = tw * total_val
        trade_v = targ_v - curr_v
        price = float(latest_prices.get(s, 0.0))

        if mode == "Threshold-Based" and abs(diff_w) < drift_threshold_pct:
            action = "HOLD (Within band)"
            signed_trade = 0.0
            effective_trade = 0.0
            est_shares = 0
        elif trade_v > 10.0:
            action = "BUY (Increase)"
            signed_trade = trade_v
            effective_trade = trade_v
            est_shares = int(round(trade_v / price)) if price > 0 else 0
            total_buy_value += effective_trade
            total_executed_abs_weight += abs(diff_w)
            whole_share_buy_val += max(0, est_shares) * price
        elif trade_v < -10.0:
            action = "SELL (Reduce)"
            signed_trade = trade_v
            effective_trade = abs(trade_v)
            est_shares = int(round(trade_v / price)) if price > 0 else 0
            total_sell_value += effective_trade
            total_executed_abs_weight += abs(diff_w)
            whole_share_sell_val += abs(min(0, est_shares)) * price
        else:
            action = "HOLD"
            signed_trade = 0.0
            effective_trade = 0.0
            est_shares = 0

        est_cost = effective_trade * cost_rate
        rows.append({
            "Symbol": s,
            "Sector": sector_map.get(s, "Other"),
            "Target_Weight": tw,
            "Current_Weight": cw,
            "Drift": cw - tw,
            "Current_Value": curr_v,
            "Target_Value": targ_v,
            "Trade_Amount": signed_trade,
            "Latest_Price": price,
            "Est_Shares_Delta": est_shares,
            "Action": action,
            "Est_Trading_Cost": est_cost,
        })

    table = pd.DataFrame(rows).sort_values("Target_Weight", ascending=False).reset_index(drop=True)
    # Full theoretical one-way turnover to hit exact target weights
    target_one_way_turnover = 0.5 * sum(abs(norm_target[s] - curr_weights[s]) for s in all_syms)
    # Executed turnover strictly matches traded legs (buys + sells) / (2 * portfolio value)
    total_traded_value = total_buy_value + total_sell_value
    executed_one_way_turnover = 0.5 * total_traded_value / total_val
    total_cost = float(table["Est_Trading_Cost"].sum())
    # Cash imbalance if Threshold-Based skips some offsetting trades or due to share rounding
    net_cash_delta = total_sell_value - total_buy_value
    net_cash_after_shares_and_cost = (whole_share_sell_val - whole_share_buy_val) - total_cost

    # Before/after risk & diversification comparison (after reflects executed trades, not ignored HOLD rows)
    post_vals = {
        r["Symbol"]: max(0.0, r["Current_Value"] + r["Trade_Amount"])
        for r in table.to_dict(orient="records")
    }
    post_total = sum(post_vals.values())
    post_weights = {s: (post_vals.get(s, 0.0) / post_total if post_total > 0 else norm_target[s]) for s in all_syms}

    risk_before = {}
    risk_after = {}
    if returns_df is not None and not returns_df.empty:
        valid_syms = [s for s in all_syms if s in returns_df.columns]
        if len(valid_syms) >= 2:
            cov_df = compute_covariance_matrix(returns_df[valid_syms], method="Ledoit-Wolf", annualize=True)
            cov = cov_df.values
            w_b = np.array([curr_weights[s] for s in valid_syms])
            w_a = np.array([post_weights[s] for s in valid_syms])
            w_b = w_b / w_b.sum() if w_b.sum() > 0 else w_b
            w_a = w_a / w_a.sum() if w_a.sum() > 0 else w_a
            vol_b = float(np.sqrt(max(float(w_b.T @ cov @ w_b), 0.0)))
            vol_a = float(np.sqrt(max(float(w_a.T @ cov @ w_a), 0.0)))
            div_b = compute_diversification_metrics({s: float(w) for s, w in zip(valid_syms, w_b)}, sector_map, cov_df)
            div_a = compute_diversification_metrics({s: float(w) for s, w in zip(valid_syms, w_a)}, sector_map, cov_df)
            risk_before = {"volatility": vol_b, "hhi_stock": div_b["hhi_stock"], "max_sector": div_b["max_sector_weight"], "div_ratio": div_b["diversification_ratio"]}
            risk_after = {"volatility": vol_a, "hhi_stock": div_a["hhi_stock"], "max_sector": div_a["max_sector_weight"], "div_ratio": div_a["diversification_ratio"]}

    return {
        "total_value": total_val,
        "mode": mode,
        "drift_threshold_pct": drift_threshold_pct,
        "max_abs_drift": float(max_abs_drift),
        "needs_rebalance": needs_rebalance,
        "one_way_turnover": float(executed_one_way_turnover),
        "executed_turnover": float(executed_one_way_turnover),
        "target_one_way_turnover": float(target_one_way_turnover),
        "total_buy_value": float(total_buy_value),
        "total_sell_value": float(total_sell_value),
        "total_traded_value": float(total_traded_value),
        "net_cash_delta": float(net_cash_delta),
        "residual_cash_after_shares_and_cost": float(net_cash_after_shares_and_cost),
        "total_est_cost": total_cost,
        "cost_pct_of_portfolio": total_cost / total_val,
        "table": table,
        "risk_before": risk_before,
        "risk_after": risk_after,
    }


def simulate_drifted_values(
    target_weights: Dict[str, float],
    initial_capital: float,
    returns_df: pd.DataFrame,
    drift_days: int = 126,
) -> Dict[str, float]:
    """Compute realistic drifted holding values using the latest `drift_days` of market returns."""
    syms = [s for s in target_weights.keys() if target_weights[s] > 0]
    vals = {}
    tail = returns_df.tail(max(10, drift_days)) if returns_df is not None and not returns_df.empty else pd.DataFrame()
    for s in syms:
        base = initial_capital * target_weights[s]
        if s in tail.columns:
            growth = float((1.0 + tail[s].fillna(0.0)).prod())
            vals[s] = max(0.0, base * growth)
        else:
            vals[s] = base
    return vals
