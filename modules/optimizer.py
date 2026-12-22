"""Portfolio optimisation engine using SciPy SLSQP with strict constraint validation.

Implements all 8 strategies:
1. Markowitz Mean-Variance Optimisation
2. Minimum Variance Portfolio
3. Maximum Sharpe Ratio Portfolio
4. Constrained Maximum Return Portfolio
5. Equal Weight Portfolio
6. Risk Parity Portfolio (Equal Risk Contribution)
7. Factor-Based Portfolio Allocation
8. Transaction-Cost-Aware Portfolio Optimisation
Plus Efficient Frontier curve, feasible Monte Carlo simulation, whole-share sizing,
and explicit infeasibility diagnostics (never silently mutates user constraints).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import config
from modules.return_estimation import compute_factor_scores
from modules.risk_analysis import (
    compute_covariance_matrix,
    compute_diversification_metrics,
    compute_risk_contributions,
    compute_turnover,
)


@dataclass
class OptimizationConstraints:
    max_stock_weight: float = 0.25
    min_stock_weight: float = 0.0
    max_sector_weight: float = 0.35
    min_holdings: int = 1
    max_turnover: Optional[float] = None
    volatility_cap: Optional[float] = None
    risk_aversion: float = 3.0
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE
    # Total one-way cost in decimal (e.g. 0.0017 = 17 bps)
    transaction_cost_bps: float = (
        config.DEFAULT_BROKERAGE_BPS
        + config.DEFAULT_STATUTORY_COST_BPS
        + config.DEFAULT_SLIPPAGE_BPS
    )
    previous_weights: Optional[Dict[str, float]] = None
    target_return: Optional[float] = None
    # Number of rebalances per year used to annualize cost drag inside Transaction-Cost-Aware objective
    rebalances_per_year: float = 4.0


@dataclass
class OptimizationResult:
    success: bool
    method: str
    message: str
    weights: Dict[str, float] = field(default_factory=dict)
    expected_return: float = 0.0
    expected_volatility: float = 0.0
    sharpe_ratio: float = 0.0
    turnover: float = 0.0
    estimated_cost_rate: float = 0.0
    annualized_cost_rate: float = 0.0
    net_expected_return: float = 0.0
    residual_cash: float = 0.0
    total_allocated_actual: float = 0.0
    allocations_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    risk_contrib_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    diversification: Dict = field(default_factory=dict)
    solver_status: str = ""
    weight_sum: float = 0.0
    infeasibility_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def check_feasibility(
    symbols: List[str],
    sector_map: Dict[str, str],
    constraints: OptimizationConstraints,
) -> List[str]:
    """Check mathematical feasibility of basic linear constraints BEFORE calling solver."""
    reasons: List[str] = []
    n = len(symbols)
    if n == 0:
        reasons.append("No eligible stocks provided.")
        return reasons

    if constraints.max_stock_weight <= 0 or constraints.max_stock_weight > 1.0 + 1e-9:
        reasons.append(f"Maximum stock weight ({constraints.max_stock_weight*100:.1f}%) must be between 0% and 100%.")
    if constraints.min_stock_weight < 0 or constraints.min_stock_weight > constraints.max_stock_weight:
        reasons.append(
            f"Minimum stock weight ({constraints.min_stock_weight*100:.1f}%) cannot exceed "
            f"maximum stock weight ({constraints.max_stock_weight*100:.1f}%)."
        )

    if n * constraints.max_stock_weight < 1.0 - 1e-6:
        reasons.append(
            f"Infeasible max stock weight: {n} stocks × {constraints.max_stock_weight*100:.1f}% "
            f"= {n * constraints.max_stock_weight * 100:.1f}% < 100%. "
            f"Increase portfolio size or raise max stock weight to at least {100.0/n:.1f}%."
        )

    if n * constraints.min_stock_weight > 1.0 + 1e-6:
        reasons.append(
            f"Infeasible min stock weight: {n} stocks × {constraints.min_stock_weight*100:.1f}% "
            f"= {n * constraints.min_stock_weight * 100:.1f}% > 100%."
        )

    # Sector cap feasibility
    sectors = sorted({sector_map.get(s, "Other") for s in symbols})
    if len(sectors) * constraints.max_sector_weight < 1.0 - 1e-6:
        reasons.append(
            f"Infeasible max sector weight: {len(sectors)} distinct sector(s) × "
            f"{constraints.max_sector_weight*100:.1f}% = {len(sectors) * constraints.max_sector_weight * 100:.1f}% < 100%. "
            f"Add more sectors or raise max sector exposure to at least {100.0/len(sectors):.1f}%."
        )

    # Check per-sector stock-cap combined capacity
    total_capacity = 0.0
    for sec in sectors:
        cnt = sum(1 for s in symbols if sector_map.get(s, "Other") == sec)
        total_capacity += min(cnt * constraints.max_stock_weight, constraints.max_sector_weight)
    if total_capacity < 1.0 - 1e-6:
        reasons.append(
            f"Combined stock & sector caps allow at most {total_capacity*100:.1f}% invested (< 100%). "
            f"Relax max stock weight, max sector exposure, or add stocks from underrepresented sectors."
        )

    return reasons


def _build_scipy_constraints(
    symbols: List[str],
    sector_map: Dict[str, str],
    mu: np.ndarray,
    cov: np.ndarray,
    constraints: OptimizationConstraints,
    prev_w: Optional[np.ndarray] = None,
) -> List[Dict]:
    n = len(symbols)
    cons: List[Dict] = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}
    ]

    # Sector caps
    if 0 < constraints.max_sector_weight < 1.0 - 1e-9:
        sectors = sorted({sector_map.get(s, "Other") for s in symbols})
        for sec in sectors:
            idx = [i for i, s in enumerate(symbols) if sector_map.get(s, "Other") == sec]
            if len(idx) * constraints.max_stock_weight > constraints.max_sector_weight + 1e-9:
                mask = np.zeros(n)
                mask[idx] = 1.0
                cap = float(constraints.max_sector_weight)
                cons.append({
                    "type": "ineq",
                    "fun": lambda w, m=mask, c=cap: c - float(m @ w),
                    "jac": lambda w, m=mask: -m,
                })

    # Optional volatility cap
    if constraints.volatility_cap is not None and constraints.volatility_cap > 0:
        var_cap = float(constraints.volatility_cap) ** 2
        cons.append({
            "type": "ineq",
            "fun": lambda w, vc=var_cap, S=cov: vc - float(w.T @ S @ w),
            "jac": lambda w, S=cov: -2.0 * (S @ w),
        })

    # Optional target return constraint (used by Efficient Frontier)
    if constraints.target_return is not None:
        tr = float(constraints.target_return)
        cons.append({
            "type": "eq",
            "fun": lambda w, m=mu, t=tr: float(m @ w) - t,
            "jac": lambda w, m=mu: m,
        })

    # Optional one-way turnover constraint
    if constraints.max_turnover is not None and prev_w is not None and constraints.max_turnover < 1.0:
        max_to = float(constraints.max_turnover)
        cons.append({
            "type": "ineq",
            "fun": lambda w, pw=prev_w, mt=max_to: mt - 0.5 * float(np.sum(np.abs(w - pw))),
        })

    return cons


def _feasible_initial_guess(
    symbols: List[str],
    sector_map: Dict[str, str],
    constraints: OptimizationConstraints,
    rng: np.random.Generator,
    jitter: bool = False,
) -> np.ndarray:
    """Generate a weight vector satisfying bounds & sector caps as closely as possible."""
    n = len(symbols)
    w = np.full(n, 1.0 / n, dtype=float)
    if jitter:
        noise = rng.uniform(0.5, 1.5, size=n)
        w = noise / noise.sum()

    # Iterative clipping projection onto box + sector + sum=1
    sectors = sorted({sector_map.get(s, "Other") for s in symbols})
    for _ in range(40):
        w = np.clip(w, constraints.min_stock_weight, constraints.max_stock_weight)
        for sec in sectors:
            idx = [i for i, s in enumerate(symbols) if sector_map.get(s, "Other") == sec]
            sec_sum = float(w[idx].sum())
            if sec_sum > constraints.max_sector_weight and sec_sum > 0:
                w[idx] *= constraints.max_sector_weight / sec_sum
        s = float(w.sum())
        if s > 0:
            # Distribute residual to uncapped elements
            diff = 1.0 - s
            if abs(diff) < 1e-8:
                break
            free = (w < constraints.max_stock_weight - 1e-8) if diff > 0 else (w > constraints.min_stock_weight + 1e-8)
            if free.any():
                w[free] += diff / float(free.sum())
            else:
                w = w / s
    w = np.clip(w, constraints.min_stock_weight, constraints.max_stock_weight)
    return w / w.sum() if w.sum() > 0 else np.full(n, 1.0 / n)


def _validate_weights(
    w: np.ndarray,
    symbols: List[str],
    sector_map: Dict[str, str],
    cov: np.ndarray,
    constraints: OptimizationConstraints,
    prev_w: Optional[np.ndarray] = None,
    tol: float = 1e-3,
) -> List[str]:
    """Validate that solved weights actually obey all requested constraints."""
    violations: List[str] = []
    if np.any(np.isnan(w)) or np.any(np.isinf(w)):
        return ["Solver returned NaN/Inf weights."]
    if abs(float(w.sum()) - 1.0) > tol:
        violations.append(f"Weight sum is {w.sum()*100:.2f}% (expected 100%).")
    if float(w.min()) < constraints.min_stock_weight - tol:
        violations.append(f"Min weight violation: {w.min()*100:.2f}% < {constraints.min_stock_weight*100:.2f}%.")
    if float(w.max()) > constraints.max_stock_weight + tol:
        violations.append(f"Max weight violation: {w.max()*100:.2f}% > {constraints.max_stock_weight*100:.2f}%.")

    sectors = sorted({sector_map.get(s, "Other") for s in symbols})
    for sec in sectors:
        idx = [i for i, s in enumerate(symbols) if sector_map.get(s, "Other") == sec]
        sec_w = float(w[idx].sum())
        if sec_w > constraints.max_sector_weight + tol:
            violations.append(f"Sector cap violation for {sec}: {sec_w*100:.2f}% > {constraints.max_sector_weight*100:.2f}%.")

    if constraints.volatility_cap is not None and constraints.volatility_cap > 0:
        pvol = float(np.sqrt(max(float(w.T @ cov @ w), 0.0)))
        if pvol > constraints.volatility_cap + tol * 2:
            violations.append(
                f"Volatility cap infeasible/violated: {pvol*100:.2f}% > {constraints.volatility_cap*100:.2f}%."
            )

    if constraints.max_turnover is not None and prev_w is not None and constraints.max_turnover < 1.0:
        to = 0.5 * float(np.sum(np.abs(w - prev_w)))
        if to > constraints.max_turnover + tol * 2:
            violations.append(f"Turnover limit violated: {to*100:.2f}% > {constraints.max_turnover*100:.2f}%.")

    return violations


def _build_allocation_table(
    weights_dict: Dict[str, float],
    mu_series: pd.Series,
    cov_df: pd.DataFrame,
    sector_map: Dict[str, str],
    company_map: Dict[str, str],
    latest_prices: Dict[str, float],
    capital: float,
    method: str,
    prev_weights: Optional[Dict[str, float]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Create detailed holdings DataFrame including whole shares and residual cash."""
    syms = list(weights_dict.keys())
    w = np.array([weights_dict[s] for s in syms], dtype=float)
    cov = cov_df.loc[syms, syms].values
    rc_df = compute_risk_contributions(w, cov, syms)
    rc_map = rc_df.set_index("Symbol").to_dict(orient="index")

    rows = []
    total_spent = 0.0
    for s in syms:
        wt = float(weights_dict[s])
        if wt < 1e-5:
            continue
        alloc_amt = wt * capital
        price = float(latest_prices.get(s, 0.0))
        shares = int(alloc_amt // price) if price > 0 else 0
        invested = shares * price
        total_spent += invested
        indiv_ret = float(mu_series.get(s, 0.0))
        indiv_vol = float(rc_map[s]["Individual_Vol"])
        rc_pct = float(rc_map[s]["Risk_Contribution_Pct"])
        sec = sector_map.get(s, "Other")
        comp = company_map.get(s, s)

        # Data-grounded brief allocation explanation
        prev_w_s = prev_weights.get(s, 0.0) if prev_weights else None
        if method == "Equal Weight":
            reason = f"Equal-weight rule assigned ~{wt*100:.1f}% across eligible stocks."
        elif method == "Minimum Variance":
            reason = f"Low variance/correlation profile ({indiv_vol*100:.1f}% vol) reduces total portfolio risk."
        elif method == "Risk Parity":
            reason = f"Sized inversely to risk so it contributes {rc_pct*100:.1f}% of portfolio variance."
        elif method == "Factor-Based Allocation":
            reason = f"Tilted by composite momentum, low-volatility, quality & trend z-score."
        elif method == "Transaction-Cost-Aware" and prev_w_s is not None:
            reason = f"Balanced return/risk against trading cost from prior weight ({prev_w_s*100:.1f}% → {wt*100:.1f}%)."
        elif indiv_vol > 0:
            ratio = indiv_ret / indiv_vol
            reason = f"Ret/Vol {ratio:.2f} ({indiv_ret*100:.1f}% est. ret, {indiv_vol*100:.1f}% vol); {rc_pct*100:.1f}% risk share."
        else:
            reason = f"Allocated {wt*100:.1f}% under active constraints."

        rows.append({
            "Symbol": s,
            "Company": comp,
            "Sector": sec,
            "Weight": wt,
            "Allocation_Pct": wt * 100.0,
            "Allocated_Amount": alloc_amt,
            "Latest_Price": price,
            "Whole_Shares": shares,
            "Actual_Invested": invested,
            "Est_Annual_Return": indiv_ret,
            "Individual_Vol": indiv_vol,
            "Risk_Contribution_Pct": rc_pct,
            "Explanation": reason,
        })

    alloc_df = pd.DataFrame(rows)
    if not alloc_df.empty:
        alloc_df = alloc_df.sort_values("Weight", ascending=False).reset_index(drop=True)
    residual_cash = max(0.0, float(capital - total_spent))
    return alloc_df, rc_df, residual_cash


def optimize_portfolio(
    method: str,
    returns_df: pd.DataFrame,
    expected_returns: pd.Series,
    cov_df: Optional[pd.DataFrame] = None,
    sector_map: Optional[Dict[str, str]] = None,
    company_map: Optional[Dict[str, str]] = None,
    latest_prices: Optional[Dict[str, float]] = None,
    capital: float = 100000.0,
    constraints: Optional[OptimizationConstraints] = None,
    cov_method: str = "Ledoit-Wolf",
    price_matrix: Optional[pd.DataFrame] = None,
) -> OptimizationResult:
    """Run constrained portfolio optimisation for the specified strategy."""
    if constraints is None:
        constraints = OptimizationConstraints()
    if sector_map is None:
        sector_map = {}
    if company_map is None:
        company_map = {}
    if latest_prices is None:
        latest_prices = {}

    symbols = [s for s in expected_returns.index if s in returns_df.columns]
    if len(symbols) == 0:
        return OptimizationResult(False, method, "No overlapping stock symbols available.", infeasibility_reasons=["Empty universe"])

    if cov_df is None or cov_df.empty:
        cov_df = compute_covariance_matrix(returns_df[symbols], method=cov_method, annualize=True)
    cov_df = cov_df.loc[symbols, symbols]
    mu_series = expected_returns.loc[symbols].astype(float)
    mu = mu_series.values
    cov = cov_df.values
    n = len(symbols)

    # Pre-check feasibility strictly (never silently change user constraints)
    infeas = check_feasibility(symbols, sector_map, constraints)
    if infeas:
        return OptimizationResult(
            success=False,
            method=method,
            message="Constraints are mathematically infeasible: " + " | ".join(infeas),
            infeasibility_reasons=infeas,
            solver_status="INFEASIBLE_PRECHECK",
        )

    prev_w_dict = constraints.previous_weights or {}
    exited_turnover_weight = 0.0
    if prev_w_dict:
        prev_w = np.array([float(prev_w_dict.get(s, 0.0)) for s in symbols], dtype=float)
        # Account for positions held previously that are no longer in the active `symbols` slice
        exited_turnover_weight = float(sum(float(v) for k, v in prev_w_dict.items() if k not in symbols and float(v) > 0.0))
    else:
        prev_w = np.full(n, 1.0 / n, dtype=float)

    cost_rate = float(constraints.transaction_cost_bps) / 10000.0
    rebal_per_yr = max(1.0, float(getattr(constraints, "rebalances_per_year", 4.0)))
    rf = float(constraints.risk_free_rate)
    bounds = [(float(constraints.min_stock_weight), float(constraints.max_stock_weight)) for _ in range(n)]
    scipy_cons = _build_scipy_constraints(symbols, sector_map, mu, cov, constraints, prev_w if constraints.previous_weights else None)

    rng = np.random.default_rng(config.RANDOM_SEED)

    # Equal Weight special handling
    if method == "Equal Weight":
        w_eq = np.full(n, 1.0 / n, dtype=float)
        violations = _validate_weights(w_eq, symbols, sector_map, cov, constraints, prev_w if constraints.previous_weights else None)
        if not violations:
            best_w = w_eq
            solver_status = "ANALYTIC_EQUAL_WEIGHT"
        else:
            # Solve minimum deviation from 1/N subject to active constraints
            def obj_eq(w):
                return float(np.sum((w - w_eq) ** 2))
            res = minimize(obj_eq, _feasible_initial_guess(symbols, sector_map, constraints, rng), method="SLSQP", bounds=bounds, constraints=scipy_cons, options={"ftol": 1e-10, "maxiter": 600})
            if not res.success:
                return OptimizationResult(
                    success=False,
                    method=method,
                    message=f"Pure Equal Weight violates active constraints ({'; '.join(violations)}) and constrained Equal Weight solver failed: {res.message}",
                    infeasibility_reasons=violations,
                    solver_status="FAILED",
                )
            best_w = res.x
            solver_status = "CONSTRAINED_EQUAL_WEIGHT"
    else:
        # Define objective function for each method
        if method == "Minimum Variance":
            def obj(w):
                return float(w.T @ cov @ w)
        elif method == "Maximum Sharpe Ratio":
            def obj(w):
                ret = float(mu @ w)
                vol = float(np.sqrt(max(float(w.T @ cov @ w), 1e-12)))
                return -(ret - rf) / vol
        elif method == "Markowitz Mean-Variance":
            lam = float(constraints.risk_aversion)
            def obj(w):
                return -(float(mu @ w) - 0.5 * lam * float(w.T @ cov @ w))
        elif method == "Constrained Maximum Return":
            def obj(w):
                # Tiny variance tie-breaker for numerical stability
                return -float(mu @ w) + 1e-6 * float(w.T @ cov @ w)
        elif method == "Risk Parity":
            def obj(w):
                port_var = float(w.T @ cov @ w)
                if port_var <= 1e-12:
                    return 1e6
                mrc = cov @ w
                rc = w * mrc / port_var
                target = 1.0 / n
                return float(np.sum((rc - target) ** 2) * 1e4)
        elif method == "Factor-Based Allocation":
            scores_df = compute_factor_scores(returns_df[symbols], price_matrix=price_matrix, risk_free_rate=rf)
            if scores_df.empty:
                raw_score = np.zeros(n)
            else:
                raw_score = np.array([float(scores_df.loc[s, "Composite_Score"]) if s in scores_df.index else 0.0 for s in symbols])
            # Softmax target tilted toward high factor score
            exp_s = np.exp(np.clip(raw_score, -3.0, 3.0))
            target_w = exp_s / exp_s.sum()
            def obj(w):
                return float(np.sum((w - target_w) ** 2)) + 0.5 * float(w.T @ cov @ w)
        elif method == "Transaction-Cost-Aware":
            lam = float(constraints.risk_aversion)
            def obj(w):
                # Smooth L1 approximation for exact one-way turnover (including exited assets)
                eps = 1e-6
                active_to = 0.5 * (float(np.sum(np.sqrt((w - prev_w) ** 2 + eps))) + exited_turnover_weight)
                # Annualized transaction-cost drag matching annualized mu & cov
                ann_cost_drag = cost_rate * active_to * rebal_per_yr
                port_ret = float(mu @ w)
                port_var = float(w.T @ cov @ w)
                return -(port_ret - ann_cost_drag - 0.5 * lam * port_var)
        else:
            return OptimizationResult(False, method, f"Unknown optimisation method: {method}", solver_status="UNKNOWN_METHOD")

        # Multi-start SLSQP for robustness against local minima
        best_res = None
        n_starts = 4 if method in ("Maximum Sharpe Ratio", "Risk Parity", "Transaction-Cost-Aware") else 2
        for attempt in range(n_starts):
            x0 = _feasible_initial_guess(symbols, sector_map, constraints, rng, jitter=(attempt > 0))
            res = minimize(
                obj,
                x0,
                method="SLSQP",
                bounds=bounds,
                constraints=scipy_cons,
                options={"ftol": 1e-10, "maxiter": 800},
            )
            if res.success and not np.any(np.isnan(res.x)):
                if best_res is None or res.fun < best_res.fun:
                    best_res = res

        if best_res is None:
            # Try one last pass with relaxed ftol check only if last result actually satisfies constraints
            fallback = minimize(obj, _feasible_initial_guess(symbols, sector_map, constraints, rng), method="SLSQP", bounds=bounds, constraints=scipy_cons, options={"ftol": 1e-7, "maxiter": 1000})
            violations = _validate_weights(fallback.x, symbols, sector_map, cov, constraints, prev_w if constraints.previous_weights else None, tol=2e-3)
            if violations:
                return OptimizationResult(
                    success=False,
                    method=method,
                    message=f"Optimiser failed to find a feasible solution for '{method}': {fallback.message}. " + " | ".join(violations),
                    infeasibility_reasons=violations,
                    solver_status=f"FAILED ({fallback.status})",
                )
            best_w = fallback.x
            solver_status = "CONVERGED_FALLBACK"
        else:
            best_w = best_res.x
            solver_status = "CONVERGED"

    # Clean tiny numerical noise while keeping sum == 1.0 accurately
    best_w = np.clip(best_w, 0.0, 1.0)
    if best_w.sum() > 0:
        best_w = best_w / best_w.sum()

    violations = _validate_weights(best_w, symbols, sector_map, cov, constraints, prev_w if constraints.previous_weights else None, tol=2.5e-3)
    if violations:
        return OptimizationResult(
            success=False,
            method=method,
            message="Solved weights violated active constraints: " + " | ".join(violations),
            infeasibility_reasons=violations,
            solver_status="CONSTRAINT_VIOLATION",
        )

    weights_dict = {s: float(w) for s, w in zip(symbols, best_w)}
    exp_ret = float(mu @ best_w)
    exp_vol = float(np.sqrt(max(float(best_w.T @ cov @ best_w), 0.0)))
    sharpe = (exp_ret - rf) / exp_vol if exp_vol > 1e-10 else 0.0

    # Standardized turnover convention (matches backtesting.py):
    # - Rebalancing existing portfolio: exact one-way turnover = 0.5 * sum(|w_new - w_old|) over union of symbols
    # - Fresh cash deployment (previous_weights is None): 1.0 (100% buy side)
    if constraints.previous_weights:
        turnover = compute_turnover(constraints.previous_weights, weights_dict)
        ann_cost_rate = turnover * cost_rate * rebal_per_yr
    else:
        turnover = 1.0
        ann_cost_rate = turnover * cost_rate  # one-time initial purchase drag
    est_cost_rate = turnover * cost_rate
    net_ret = exp_ret - est_cost_rate

    alloc_df, rc_df, residual_cash = _build_allocation_table(
        weights_dict, mu_series, cov_df, sector_map, company_map, latest_prices, capital, method, constraints.previous_weights
    )
    total_actual = float(alloc_df["Actual_Invested"].sum()) if (not alloc_df.empty and "Actual_Invested" in alloc_df.columns) else float(capital - residual_cash)
    div_metrics = compute_diversification_metrics(weights_dict, sector_map, cov_df)

    opt_warnings: List[str] = []
    active_count = sum(1 for w in weights_dict.values() if w > 1e-3)
    if constraints.min_holdings > 1 and active_count < constraints.min_holdings:
        opt_warnings.append(
            f"Continuous SLSQP produced {active_count} active holding(s) (>0.1%), below requested min_holdings={constraints.min_holdings}."
        )
    if not constraints.previous_weights and method == "Transaction-Cost-Aware":
        opt_warnings.append(
            "No previous_weights provided; Transaction-Cost-Aware used an equal-weight reference inside the objective while reporting 100% initial buy turnover."
        )

    return OptimizationResult(
        success=True,
        method=method,
        message=f"Optimal '{method}' portfolio converged ({solver_status}).",
        weights=weights_dict,
        expected_return=exp_ret,
        expected_volatility=exp_vol,
        sharpe_ratio=sharpe,
        turnover=turnover,
        estimated_cost_rate=est_cost_rate,
        annualized_cost_rate=ann_cost_rate,
        net_expected_return=net_ret,
        residual_cash=float(residual_cash),
        total_allocated_actual=total_actual,
        allocations_df=alloc_df,
        risk_contrib_df=rc_df,
        diversification=div_metrics,
        solver_status=solver_status,
        weight_sum=float(sum(weights_dict.values())),
        warnings=opt_warnings,
    )


def compute_efficient_frontier(
    returns_df: pd.DataFrame,
    expected_returns: pd.Series,
    cov_df: pd.DataFrame,
    sector_map: Dict[str, str],
    constraints: OptimizationConstraints,
    n_points: int = 25,
    n_mc: int = 1200,
) -> Dict:
    """Compute feasible Monte Carlo portfolios and Efficient Frontier curve."""
    symbols = [s for s in expected_returns.index if s in returns_df.columns and s in cov_df.columns]
    mu = expected_returns.loc[symbols].values
    cov = cov_df.loc[symbols, symbols].values
    n = len(symbols)
    rf = float(constraints.risk_free_rate)

    if n < 2:
        return {"frontier": pd.DataFrame(), "monte_carlo": pd.DataFrame(), "min_var": None, "max_sharpe": None}

    # Find Min Variance and Max Return anchors
    mv_res = optimize_portfolio("Minimum Variance", returns_df[symbols], expected_returns.loc[symbols], cov_df, sector_map, constraints=constraints)
    mr_res = optimize_portfolio("Constrained Maximum Return", returns_df[symbols], expected_returns.loc[symbols], cov_df, sector_map, constraints=constraints)
    ms_res = optimize_portfolio("Maximum Sharpe Ratio", returns_df[symbols], expected_returns.loc[symbols], cov_df, sector_map, constraints=constraints)

    frontier_rows = []
    if mv_res.success and mr_res.success:
        r_min = mv_res.expected_return
        r_max = max(mr_res.expected_return, r_min + 1e-4)
        targets = np.linspace(r_min, r_max, n_points)
        bounds = [(float(constraints.min_stock_weight), float(constraints.max_stock_weight)) for _ in range(n)]
        for t in targets:
            c_t = OptimizationConstraints(
                max_stock_weight=constraints.max_stock_weight,
                min_stock_weight=constraints.min_stock_weight,
                max_sector_weight=constraints.max_sector_weight,
                volatility_cap=None,
                risk_free_rate=rf,
                target_return=float(t),
            )
            cons = _build_scipy_constraints(symbols, sector_map, mu, cov, c_t)
            x0 = np.array([mv_res.weights.get(s, 1.0 / n) for s in symbols])
            res = minimize(lambda w: float(w.T @ cov @ w), x0, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-9, "maxiter": 500})
            if res.success and not np.any(np.isnan(res.x)):
                w = np.clip(res.x, 0.0, 1.0)
                w = w / w.sum()
                pret = float(mu @ w)
                pvol = float(np.sqrt(max(float(w.T @ cov @ w), 0.0)))
                psharpe = (pret - rf) / pvol if pvol > 1e-10 else 0.0
                top3 = sorted(zip(symbols, w), key=lambda x: x[1], reverse=True)[:4]
                top_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in top3 if v > 0.005)
                frontier_rows.append({
                    "Return": pret,
                    "Volatility": pvol,
                    "Sharpe": psharpe,
                    "Top_Weights": top_str,
                })

    # Feasible Monte Carlo cloud (respecting stock & sector caps approximately/strictly)
    rng = np.random.default_rng(config.RANDOM_SEED)
    mc_rows = []
    sectors = sorted({sector_map.get(s, "Other") for s in symbols})
    attempts = 0
    max_attempts = n_mc * 8
    while len(mc_rows) < n_mc and attempts < max_attempts:
        attempts += 1
        alpha = rng.uniform(0.3, 2.0, size=n)
        w = rng.dirichlet(alpha)
        if w.max() > constraints.max_stock_weight + 1e-4:
            continue
        sec_ok = True
        for sec in sectors:
            idx = [i for i, s in enumerate(symbols) if sector_map.get(s, "Other") == sec]
            if float(w[idx].sum()) > constraints.max_sector_weight + 1e-4:
                sec_ok = False
                break
        if not sec_ok:
            continue
        pret = float(mu @ w)
        pvol = float(np.sqrt(max(float(w.T @ cov @ w), 0.0)))
        psharpe = (pret - rf) / pvol if pvol > 1e-10 else 0.0
        top3 = sorted(zip(symbols, w), key=lambda x: x[1], reverse=True)[:3]
        mc_rows.append({
            "Return": pret,
            "Volatility": pvol,
            "Sharpe": psharpe,
            "Top_Weights": ", ".join(f"{k}: {v*100:.1f}%" for k, v in top3),
        })

    return {
        "frontier": pd.DataFrame(frontier_rows).sort_values("Volatility").reset_index(drop=True) if frontier_rows else pd.DataFrame(),
        "monte_carlo": pd.DataFrame(mc_rows),
        "min_var": mv_res if mv_res.success else None,
        "max_sharpe": ms_res if ms_res.success else None,
        "max_return": mr_res if mr_res.success else None,
        "frontier_note": (
            "Note: Standard Efficient Frontier traces unconstrained-turnover / unconstrained-volatility "
            "stock-and-sector-capped minimum-variance portfolios across target returns."
            if (constraints.volatility_cap is not None or constraints.max_turnover is not None)
            else ""
        ),
    }


def compute_portfolio_scenarios(
    initial_amount: float,
    exp_annual_return: float,
    exp_annual_vol: float,
    years: float,
    historical_portfolio_returns: Optional[pd.Series] = None,
) -> Dict:
    """Compute illustrative forward log-normal (GBM) wealth scenarios from historical inputs.

    Exact discrete-to-continuous conversion:
      - Input ``exp_annual_return`` (R_a) is the discrete annualized arithmetic expected
        return such that E[S_T / S_0] = (1 + R_a)^T.
      - Continuous expected drift: mu_c = ln(1 + R_a)
      - Continuous log-return median drift (Ito's lemma): m = mu_c - 0.5 * sigma^2
      - Implied median annualized CAGR: g_50 = exp(m) - 1 = (1 + R_a) * exp(-0.5 * sigma^2) - 1
      - Probability of capital loss: P(S_T < S_0) = Phi(-m * sqrt(T) / sigma)

    Historical estimates are used strictly as illustrative model inputs — NOT forecasts
    or guarantees of future returns.
    """
    from scipy.stats import norm

    init = float(initial_amount)
    t = max(float(years), 1.0 / 12.0)
    mu_a = float(exp_annual_return)
    if mu_a <= -1.0:
        raise ValueError("exp_annual_return must be greater than -100% (-1.0).")
    if init < 0.0:
        raise ValueError("initial_amount cannot be negative.")
    sigma_ann = max(0.0, float(exp_annual_vol))

    # Exact discrete-to-continuous conversion so E[S_T] = S_0 * (1 + mu_a)^T
    mu_c = float(np.log1p(mu_a))
    median_log_drift = mu_c - 0.5 * (sigma_ann ** 2)
    sqrt_t = float(np.sqrt(t))
    z_25 = 0.67448975   # 25th / 75th percentile
    z_05 = 1.64485363   # 5th percentile (severe downside)

    fv_mean = float(init * np.exp(mu_c * t))  # exact S_0 * (1 + mu_a)^T
    fv_base = float(init * np.exp(median_log_drift * t))
    fv_opt = float(init * np.exp(median_log_drift * t + z_25 * sigma_ann * sqrt_t))
    fv_pess = float(init * np.exp(median_log_drift * t - z_25 * sigma_ann * sqrt_t))
    fv_p5 = float(init * np.exp(median_log_drift * t - z_05 * sigma_ann * sqrt_t))

    # Equivalent annualized CAGR implied by each terminal quantile
    def _cagr(fv: float) -> float:
        return float((fv / init) ** (1.0 / t) - 1.0) if init > 0 else mu_a

    base_rate = _cagr(fv_base)
    opt_rate = _cagr(fv_opt)
    pess_rate = _cagr(fv_pess)
    p5_rate = _cagr(fv_p5)

    # Exact closed-form GBM probability of ending below initial capital
    if sigma_ann <= 1e-12:
        prob_loss = 1.0 if mu_a < 0.0 else 0.0
    else:
        prob_loss = float(norm.cdf((-median_log_drift * sqrt_t) / sigma_ann))

    one_year_base = init * base_rate
    daily_var95_inr = None
    if historical_portfolio_returns is not None and len(historical_portfolio_returns) > 30:
        daily_var95_inr = float(np.percentile(historical_portfolio_returns.dropna().values, 5) * init)

    return {
        "initial_amount": init,
        "years": t,
        "historical_arithmetic_return": mu_a,
        "continuous_drift": mu_c,
        "median_log_drift": float(median_log_drift),
        "volatility": sigma_ann,
        "expected_mean_fv": fv_mean,
        "base_rate": base_rate,
        "optimistic_rate": opt_rate,
        "pessimistic_rate": pess_rate,
        "severe_p5_rate": p5_rate,
        "est_annual_profit_base": float(one_year_base),
        "future_value_base": fv_base,
        "future_value_optimistic": fv_opt,
        "future_value_pessimistic": fv_pess,
        "future_value_severe_p5": fv_p5,
        "gain_base": fv_base - init,
        "gain_optimistic": fv_opt - init,
        "gain_pessimistic": fv_pess - init,
        "gain_severe_p5": fv_p5 - init,
        "prob_capital_loss": prob_loss,
        "daily_var95_inr": daily_var95_inr,
        "assumptions": (
            f"Illustrative forward GBM scenarios (NOT a future prediction) derived from historical "
            f"estimates: discrete arithmetic mean {mu_a*100:.2f}% -> continuous drift ln(1+R)={mu_c*100:.2f}%, "
            f"volatility {sigma_ann*100:.2f}%, median log drift m=μc−½σ²={median_log_drift*100:.2f}% "
            f"(median CAGR {base_rate*100:.2f}% p.a., E[FV] matches {mu_a*100:.2f}% p.a.). "
            f"P(capital loss over {t:.1f}Y)={prob_loss*100:.1f}%. Past data does not guarantee future returns."
        ),
    }
