"""Transparent Portfolio Health Score (0-100) — academic analytical metric only."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


COMPONENT_WEIGHTS = {
    "Diversification": 0.22,
    "Risk-Adjusted Performance": 0.24,
    "Sector Concentration": 0.16,
    "Drawdown Exposure": 0.16,
    "Allocation Stability": 0.12,
    "Transaction-Cost Efficiency": 0.10,
}


def compute_portfolio_health_score(
    sharpe_ratio: float,
    max_drawdown: float,
    diversification: Dict,
    turnover: float = 0.25,
    cost_pct_annual: float = 0.001,
    volatility: float = 0.16,
) -> Dict:
    """Compute a transparent, rule-based analytical health score out of 100.

    Clearly labeled as a project-defined educational metric — NOT a certified rating.
    """
    eff_n = float(diversification.get("effective_n", 1.0))
    max_stock_w = float(diversification.get("max_stock_weight", 1.0))
    max_sector_w = float(diversification.get("max_sector_weight", 1.0))
    n_sectors = int(diversification.get("n_sectors", 1))
    div_ratio = float(diversification.get("diversification_ratio", 1.0))

    # 1. Diversification (0-100): effective N + diversification ratio + max stock weight
    s_eff = float(np.clip((eff_n - 1.0) / 11.0 * 100.0, 0.0, 100.0))
    s_dr = float(np.clip((div_ratio - 1.0) / 0.6 * 100.0, 0.0, 100.0))
    s_ms = float(np.clip((0.40 - max_stock_w) / 0.30 * 100.0, 0.0, 100.0))
    div_score = 0.50 * s_eff + 0.30 * s_dr + 0.20 * s_ms

    # 2. Risk-Adjusted Performance (0-100): Sharpe scaled [-0.2, 1.8] -> [0, 100]
    sharpe_score = float(np.clip((sharpe_ratio + 0.2) / 2.0 * 100.0, 0.0, 100.0))

    # 3. Sector Concentration (0-100): penalise single-sector > 20% and reward >= 4 sectors
    sec_cap_score = float(np.clip((0.60 - max_sector_w) / 0.42 * 100.0, 0.0, 100.0))
    sec_cnt_score = float(np.clip((n_sectors - 1) / 5.0 * 100.0, 0.0, 100.0))
    sector_score = 0.65 * sec_cap_score + 0.35 * sec_cnt_score

    # 4. Drawdown Exposure (0-100): smaller abs(max_dd) -> higher score
    dd_abs = abs(float(max_drawdown))
    drawdown_score = float(np.clip((0.50 - dd_abs) / 0.40 * 100.0, 0.0, 100.0))

    # 5. Allocation Stability (0-100): combines turnover & volatility balance
    to_score = float(np.clip((1.0 - min(turnover, 1.0)) * 100.0, 0.0, 100.0))
    vol_score = float(np.clip((0.35 - volatility) / 0.25 * 100.0, 0.0, 100.0))
    stability_score = 0.60 * to_score + 0.40 * vol_score

    # 6. Transaction-Cost Efficiency (0-100): lower annualised cost drag -> higher score
    cost_score = float(np.clip((0.01 - min(cost_pct_annual, 0.01)) / 0.01 * 100.0, 0.0, 100.0))

    sub_scores = {
        "Diversification": div_score,
        "Risk-Adjusted Performance": sharpe_score,
        "Sector Concentration": sector_score,
        "Drawdown Exposure": drawdown_score,
        "Allocation Stability": stability_score,
        "Transaction-Cost Efficiency": cost_score,
    }

    total = sum(sub_scores[k] * COMPONENT_WEIGHTS[k] for k in COMPONENT_WEIGHTS)
    total = float(np.clip(total, 0.0, 100.0))

    if total >= 80:
        grade = "Strong"
    elif total >= 65:
        grade = "Healthy"
    elif total >= 50:
        grade = "Moderate"
    else:
        grade = "Needs Attention"

    # Identify weaknesses and improvement hints
    weaknesses: List[str] = []
    if div_score < 60:
        weaknesses.append(
            f"Low diversification (Effective N = {eff_n:.1f}, max stock = {max_stock_w*100:.1f}%). "
            "Try raising portfolio size or lowering max stock weight."
        )
    if sector_score < 60:
        weaknesses.append(
            f"Elevated sector concentration (max sector = {max_sector_w*100:.1f}% across {n_sectors} sectors). "
            "Try setting a tighter max sector cap (e.g. 25%–30%)."
        )
    if sharpe_score < 55:
        weaknesses.append(
            f"Suboptimal risk-adjusted return (Sharpe = {sharpe_ratio:.2f}). "
            "Compare Maximum Sharpe or Factor-Based strategies."
        )
    if drawdown_score < 55:
        weaknesses.append(
            f"High historical drawdown exposure ({max_drawdown*100:.1f}%). "
            "Consider Minimum Variance or Risk Parity weighting."
        )
    if cost_score < 65:
        weaknesses.append(
            f"High estimated transaction-cost drag ({cost_pct_annual*100:.2f}%). "
            "Try quarterly/threshold rebalancing or Cost-Aware optimisation."
        )

    explanations = {
        "Diversification": f"Effective N={eff_n:.1f}, Div Ratio={div_ratio:.2f}x, Max Stock={max_stock_w*100:.1f}%.",
        "Risk-Adjusted Performance": f"Sharpe ratio={sharpe_ratio:.2f} scaled from [-0.2, 1.8].",
        "Sector Concentration": f"Largest sector={max_sector_w*100:.1f}% across {n_sectors} active sector(s).",
        "Drawdown Exposure": f"Historical max drawdown={max_drawdown*100:.1f}%.",
        "Allocation Stability": f"One-way turnover={turnover*100:.1f}%, volatility={volatility*100:.1f}%.",
        "Transaction-Cost Efficiency": f"Estimated cost drag={cost_pct_annual*100:.3f}% per rebalance.",
    }

    return {
        "total_score": total,
        "grade": grade,
        "component_weights": COMPONENT_WEIGHTS,
        "sub_scores": sub_scores,
        "explanations": explanations,
        "weaknesses": weaknesses,
        "formula_text": (
            "Health Score = 0.22×Diversification + 0.24×Risk-Adjusted + 0.16×Sector Concentration "
            "+ 0.16×Drawdown Exposure + 0.12×Allocation Stability + 0.10×Cost Efficiency. "
            "(Project-defined educational analytical metric, NOT a certified investment rating.)"
        ),
    }
