"""SIP, lump-sum, step-up, XIRR, inflation-adjusted wealth, historical replay & block-bootstrap simulator."""

from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import config


def compute_xirr(cashflows: List[Tuple[date, float]]) -> Optional[float]:
    """Compute exact XIRR (annualised internal rate of return) for dated cash flows.

    Negative amounts = investments (outflows); positive = final/redemption value (inflow).
    """
    if len(cashflows) < 2:
        return None
    amounts = [cf[1] for cf in cashflows]
    if not (any(a < 0 for a in amounts) and any(a > 0 for a in amounts)):
        return None

    t0 = cashflows[0][0]
    years = np.array([(cf[0] - t0).days / 365.25 for cf in cashflows], dtype=float)
    vals = np.array(amounts, dtype=float)

    def npv(rate: float) -> float:
        return float(np.sum(vals / ((1.0 + rate) ** years)))

    try:
        return float(brentq(npv, -0.95, 10.0, xtol=1e-7, maxiter=300))
    except Exception:
        # Fallback bracket search
        for hi in (2.0, 5.0, 20.0):
            try:
                if npv(-0.90) * npv(hi) < 0:
                    return float(brentq(npv, -0.90, hi, xtol=1e-6, maxiter=300))
            except Exception:
                pass
        return None


def simulate_sip_wealth(
    initial_investment: float = 100000.0,
    monthly_sip: float = 10000.0,
    annual_step_up: float = 0.0,
    years: int = 10,
    annual_return: float = 0.12,
    inflation_rate: float = config.DEFAULT_INFLATION_RATE,
    start_date: Optional[date] = None,
) -> Dict:
    """Deterministic month-by-month lump-sum + step-up SIP wealth simulator."""
    if start_date is None:
        start_date = date.today()
    months = max(1, int(years * 12))
    monthly_rate = (1.0 + annual_return) ** (1.0 / 12.0) - 1.0

    balance = float(initial_investment)
    total_invested = float(initial_investment)
    current_sip = float(monthly_sip)

    cashflows: List[Tuple[date, float]] = []
    if initial_investment > 0:
        cashflows.append((start_date, -float(initial_investment)))

    yearly_rows = []
    year_invested = float(initial_investment)
    for m in range(1, months + 1):
        # Step up at beginning of each new year after Year 1
        if m > 1 and (m - 1) % 12 == 0 and annual_step_up > 0:
            current_sip *= (1.0 + annual_step_up)

        balance = balance * (1.0 + monthly_rate) + current_sip
        total_invested += current_sip
        year_invested += current_sip

        cf_date = (pd.Timestamp(start_date) + pd.DateOffset(months=m)).date()
        if current_sip > 0:
            cashflows.append((cf_date, -float(current_sip)))

        if m % 12 == 0 or m == months:
            yr = int(np.ceil(m / 12))
            real_value = balance / ((1.0 + inflation_rate) ** (m / 12.0))
            real_gain = real_value - total_invested
            yearly_rows.append({
                "Year": yr,
                "Monthly_SIP": float(current_sip),
                "Annual_Contribution": float(year_invested),
                "Total_Invested": float(total_invested),
                "Estimated_Gain": float(balance - total_invested),
                "Nominal_Value": float(balance),
                "Inflation_Adjusted_Value": float(real_value),
                "Real_Gain_vs_Nominal_Inv": float(real_gain),
            })
            year_invested = 0.0

    final_date = (pd.Timestamp(start_date) + pd.DateOffset(months=months)).date()
    cashflows.append((final_date, float(balance)))
    xirr = compute_xirr(cashflows)
    real_fv = balance / ((1.0 + inflation_rate) ** (months / 12.0))

    return {
        "total_invested": float(total_invested),
        "future_value": float(balance),
        "estimated_gain": float(balance - total_invested),
        "inflation_adjusted_fv": float(real_fv),
        "wealth_multiple": float(balance / total_invested) if total_invested > 0 else 0.0,
        "xirr": xirr,
        "schedule": pd.DataFrame(yearly_rows),
    }


def simulate_block_bootstrap(
    historical_daily_returns: pd.Series,
    initial_investment: float,
    monthly_sip: float,
    annual_step_up: float,
    years: int,
    n_simulations: int = 300,
    block_size_days: int = 21,
    inflation_rate: float = config.DEFAULT_INFLATION_RATE,
    seed: int = config.RANDOM_SEED,
) -> Dict:
    """Historical moving-block bootstrap simulation preserving volatility clustering.

    Generates pessimistic (10th), median (50th), and optimistic (90th) wealth bands.
    """
    rets = historical_daily_returns.dropna().values
    if len(rets) < block_size_days * 2:
        return {}

    rng = np.random.default_rng(seed)
    months = max(1, int(years * 12))
    # Build monthly blocks from daily returns
    n_blocks_total = max(1, len(rets) - block_size_days)
    yearly_paths = np.zeros((n_simulations, years))
    final_invested = 0.0

    for sim in range(n_simulations):
        bal = float(initial_investment)
        inv = float(initial_investment)
        sip = float(monthly_sip)
        for m in range(1, months + 1):
            if m > 1 and (m - 1) % 12 == 0 and annual_step_up > 0:
                sip *= (1.0 + annual_step_up)
            idx = int(rng.integers(0, n_blocks_total))
            block = rets[idx: idx + block_size_days]
            m_ret = float(np.prod(1.0 + block) - 1.0)
            bal = max(0.0, bal * (1.0 + m_ret) + sip)
            inv += sip
            if m % 12 == 0:
                yearly_paths[sim, m // 12 - 1] = bal
        if sim == 0:
            final_invested = inv

    yr_axis = np.arange(1, years + 1)
    p10 = np.percentile(yearly_paths, 10, axis=0)
    p25 = np.percentile(yearly_paths, 25, axis=0)
    p50 = np.percentile(yearly_paths, 50, axis=0)
    p75 = np.percentile(yearly_paths, 75, axis=0)
    p90 = np.percentile(yearly_paths, 90, axis=0)

    bands_df = pd.DataFrame({
        "Year": yr_axis,
        "P10_Pessimistic": p10,
        "P25": p25,
        "P50_Median": p50,
        "P75": p75,
        "P90_Optimistic": p90,
        "Real_Median": p50 / ((1.0 + inflation_rate) ** yr_axis),
    })

    return {
        "bands": bands_df,
        "final_invested": float(final_invested),
        "pessimistic_fv": float(p10[-1]),
        "median_fv": float(p50[-1]),
        "optimistic_fv": float(p90[-1]),
        "prob_profit": float((yearly_paths[:, -1] > final_invested).mean()),
        "n_simulations": n_simulations,
        "block_size_days": block_size_days,
    }


def replay_historical_sip(
    daily_returns: pd.Series,
    initial_investment: float = 50000.0,
    monthly_sip: float = 10000.0,
    annual_step_up: float = 0.0,
) -> Dict:
    """Replay actual historical SIP investments on daily return data."""
    s = daily_returns.dropna().sort_index()
    if len(s) < 30:
        return {}

    bal = float(initial_investment)
    total_inv = float(initial_investment)
    sip = float(monthly_sip)
    prev_month = s.index[0].to_period("M")
    start_year = s.index[0].year
    last_step_year = start_year

    cashflows: List[Tuple[date, float]] = []
    if initial_investment > 0:
        cashflows.append((s.index[0].date(), -float(initial_investment)))

    hist_rows = []
    for dt, r in s.items():
        cur_month = dt.to_period("M")
        if cur_month != prev_month:
            if dt.year > last_step_year and annual_step_up > 0:
                sip *= (1.0 + annual_step_up)
                last_step_year = dt.year
            bal += sip
            total_inv += sip
            if sip > 0:
                cashflows.append((dt.date(), -float(sip)))
            prev_month = cur_month
        bal *= (1.0 + float(r))
        hist_rows.append({"Date": dt, "Invested": total_inv, "Portfolio_Value": bal})

    cashflows.append((s.index[-1].date(), float(bal)))
    xirr = compute_xirr(cashflows)
    hist_df = pd.DataFrame(hist_rows).set_index("Date")
    return {
        "history": hist_df,
        "total_invested": float(total_inv),
        "final_value": float(bal),
        "gain": float(bal - total_inv),
        "return_pct": float((bal / total_inv - 1.0) if total_inv > 0 else 0.0),
        "xirr": xirr,
        "start_date": s.index[0].strftime("%Y-%m-%d"),
        "end_date": s.index[-1].strftime("%Y-%m-%d"),
    }


def compare_sip_scenarios(
    initial_investment: float,
    base_monthly_sip: float,
    base_years: int,
    annual_return: float,
    annual_step_up: float = 0.0,
) -> pd.DataFrame:
    """Compare different monthly contribution amounts and durations."""
    amounts = sorted({max(1000, int(base_monthly_sip * m)) for m in (0.5, 1.0, 1.5, 2.0)})
    durations = sorted({max(3, base_years - 5), base_years, base_years + 5})
    rows = []
    for amt in amounts:
        for yr in durations:
            sim = simulate_sip_wealth(initial_investment, amt, annual_step_up, yr, annual_return)
            rows.append({
                "Monthly_SIP": amt,
                "Years": yr,
                "Total_Invested": sim["total_invested"],
                "Estimated_Gain": sim["estimated_gain"],
                "Future_Value": sim["future_value"],
                "Wealth_Multiple": sim["wealth_multiple"],
            })
    return pd.DataFrame(rows)


def estimate_indian_equity_tax(
    total_invested: float,
    future_value: float,
    holding_years: float,
    stcg_rate: float = 0.20,
    ltcg_rate: float = 0.125,
    ltcg_exemption: float = 125_000.0,
) -> Dict:
    """Educational estimator for Indian listed-equity capital gains tax (Union Budget 2024+ rules).

    - Holding period > 1 year: LTCG @ 12.5% on gains above ₹1,25,000 annual exemption.
    - Holding period <= 1 year: STCG @ 20% flat.
    Assumes single redemption at end of horizon (no annual tax-gain harvesting).
    Note: Debt/Gold ETFs and surcharge/cess (4% H&E cess optional) may differ in practice.
    """
    gain = max(0.0, float(future_value) - float(total_invested))
    if gain <= 0:
        return {
            "tax_type": "No Tax (Capital Loss / Breakeven)",
            "gross_gain": float(future_value - total_invested),
            "exemption_used": 0.0,
            "taxable_gain": 0.0,
            "estimated_tax": 0.0,
            "post_tax_value": float(future_value),
            "post_tax_gain": float(future_value - total_invested),
            "effective_tax_rate_on_gain": 0.0,
        }

    if holding_years > 1.0:
        tax_type = f"LTCG ({ltcg_rate*100:.1f}% above ₹{ltcg_exemption:,.0f})"
        exemption_used = min(gain, float(ltcg_exemption))
        taxable_gain = max(0.0, gain - exemption_used)
        est_tax = taxable_gain * float(ltcg_rate)
    else:
        tax_type = f"STCG ({stcg_rate*100:.1f}% flat)"
        exemption_used = 0.0
        taxable_gain = gain
        est_tax = taxable_gain * float(stcg_rate)

    return {
        "tax_type": tax_type,
        "gross_gain": float(gain),
        "exemption_used": float(exemption_used),
        "taxable_gain": float(taxable_gain),
        "estimated_tax": float(est_tax),
        "post_tax_value": float(future_value - est_tax),
        "post_tax_gain": float(gain - est_tax),
        "effective_tax_rate_on_gain": float(est_tax / gain) if gain > 0 else 0.0,
    }
