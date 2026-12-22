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
    timing: str = "end",
) -> Dict:
    """Deterministic month-by-month lump-sum + step-up SIP wealth simulator.

    Supports negative return scenarios as long as ``annual_return > -1.0``.
    ``timing='end'`` models ordinary annuity (SIP paid at month-end).
    ``timing='start'`` models annuity due (SIP paid at month-start).
    """
    if float(annual_return) <= -1.0:
        raise ValueError("annual_return must be greater than -100% (-1.0).")
    if float(inflation_rate) <= -1.0:
        raise ValueError("inflation_rate must be greater than -100% (-1.0).")
    if float(initial_investment) < 0 or float(monthly_sip) < 0:
        raise ValueError("Investment amounts cannot be negative.")
    if years <= 0:
        raise ValueError("Investment duration (years) must be positive.")

    if start_date is None:
        start_date = date.today()
    months = max(1, int(round(years * 12)))
    monthly_rate = (1.0 + float(annual_return)) ** (1.0 / 12.0) - 1.0

    balance = float(initial_investment)
    total_invested = float(initial_investment)
    current_sip = float(monthly_sip)

    cashflows: List[Tuple[date, float]] = []
    contribution_lots: List[Dict] = []
    if initial_investment > 0:
        cashflows.append((start_date, -float(initial_investment)))
        contribution_lots.append({
            "date": start_date,
            "amount": float(initial_investment),
            "months_compounded": months,
            "lot_type": "Lump Sum",
        })

    yearly_rows = []
    year_invested = float(initial_investment)
    for m in range(1, months + 1):
        # Step up at beginning of each new 12-month cycle after Year 1
        if m > 1 and (m - 1) % 12 == 0 and annual_step_up > 0:
            current_sip *= (1.0 + float(annual_step_up))

        if timing == "start":
            cf_date = (pd.Timestamp(start_date) + pd.DateOffset(months=m - 1)).date()
            balance = max(0.0, (balance + current_sip) * (1.0 + monthly_rate))
            months_comp = months - (m - 1)
        else:
            cf_date = (pd.Timestamp(start_date) + pd.DateOffset(months=m)).date()
            balance = max(0.0, balance * (1.0 + monthly_rate) + current_sip)
            months_comp = months - m

        total_invested += current_sip
        year_invested += current_sip

        if current_sip > 0:
            cashflows.append((cf_date, -float(current_sip)))
            contribution_lots.append({
                "date": cf_date,
                "amount": float(current_sip),
                "months_compounded": int(months_comp),
                "lot_type": f"SIP #{m}",
            })

        if m % 12 == 0 or m == months:
            yr = int(np.ceil(m / 12))
            real_value = balance / ((1.0 + float(inflation_rate)) ** (m / 12.0))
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
    real_fv = balance / ((1.0 + float(inflation_rate)) ** (months / 12.0))

    # Attach exact per-lot grown value under constant monthly_rate (consistent with total balance)
    for lot in contribution_lots:
        lot["future_value"] = lot["amount"] * ((1.0 + monthly_rate) ** lot["months_compounded"])
        lot["holding_days"] = int((final_date - lot["date"]).days)

    return {
        "total_invested": float(total_invested),
        "future_value": float(balance),
        "estimated_gain": float(balance - total_invested),
        "inflation_adjusted_fv": float(real_fv),
        "wealth_multiple": float(balance / total_invested) if total_invested > 0 else 0.0,
        "xirr": xirr,
        "schedule": pd.DataFrame(yearly_rows),
        "contribution_lots": contribution_lots,
        "redemption_date": final_date,
        "timing": timing,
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

    Generates pessimistic (P5/P10), median (P50), optimistic (P90) wealth bands,
    probability of nominal loss, and probability of beating inflation (real profit).
    """
    rets = historical_daily_returns.dropna().values
    if len(rets) < block_size_days * 2 or years < 1:
        return {}

    rng = np.random.default_rng(int(seed))
    years_i = int(years)
    months = years_i * 12
    # Include the very last valid starting index (len - block_size_days)
    max_start = len(rets) - block_size_days
    yearly_paths = np.zeros((n_simulations, years_i))
    final_invested = 0.0

    # Track real purchasing-power value of contributions for inflation-adjusted loss prob
    real_invested_end = float(initial_investment)
    sip_track = float(monthly_sip)
    for m in range(1, months + 1):
        if m > 1 and (m - 1) % 12 == 0 and annual_step_up > 0:
            sip_track *= (1.0 + annual_step_up)
        # Future value of each rupee inflated to horizon end
        rem_yrs = (months - m) / 12.0
        real_invested_end += sip_track * ((1.0 + float(inflation_rate)) ** rem_yrs)
    # Also grow initial investment by inflation to horizon end
    infl_adj_cost_basis = float(initial_investment) * ((1.0 + float(inflation_rate)) ** years_i) + (
        real_invested_end - float(initial_investment)
    )

    for sim in range(n_simulations):
        bal = float(initial_investment)
        inv = float(initial_investment)
        sip = float(monthly_sip)
        for m in range(1, months + 1):
            if m > 1 and (m - 1) % 12 == 0 and annual_step_up > 0:
                sip *= (1.0 + annual_step_up)
            idx = int(rng.integers(0, max_start + 1))
            block = rets[idx: idx + block_size_days]
            m_ret = float(np.prod(1.0 + block) - 1.0)
            bal = max(0.0, bal * (1.0 + m_ret) + sip)
            inv += sip
            if m % 12 == 0:
                yearly_paths[sim, m // 12 - 1] = bal
        if sim == 0:
            final_invested = inv

    yr_axis = np.arange(1, years_i + 1)
    p5 = np.percentile(yearly_paths, 5, axis=0)
    p10 = np.percentile(yearly_paths, 10, axis=0)
    p25 = np.percentile(yearly_paths, 25, axis=0)
    p50 = np.percentile(yearly_paths, 50, axis=0)
    p75 = np.percentile(yearly_paths, 75, axis=0)
    p90 = np.percentile(yearly_paths, 90, axis=0)

    bands_df = pd.DataFrame({
        "Year": yr_axis,
        "P5_Severe": p5,
        "P10_Pessimistic": p10,
        "P25": p25,
        "P50_Median": p50,
        "P75": p75,
        "P90_Optimistic": p90,
        "Real_Median": p50 / ((1.0 + float(inflation_rate)) ** yr_axis),
    })

    terminal_vals = yearly_paths[:, -1]
    prob_profit = float((terminal_vals > final_invested).mean())
    prob_loss = float((terminal_vals < final_invested).mean())
    prob_beat_inflation = float((terminal_vals > infl_adj_cost_basis).mean())

    return {
        "bands": bands_df,
        "final_invested": float(final_invested),
        "infl_adjusted_cost_basis": float(infl_adj_cost_basis),
        "severe_p5_fv": float(p5[-1]),
        "pessimistic_fv": float(p10[-1]),
        "median_fv": float(p50[-1]),
        "optimistic_fv": float(p90[-1]),
        "worst_path_fv": float(terminal_vals.min()),
        "best_path_fv": float(terminal_vals.max()),
        "prob_profit": prob_profit,
        "prob_loss": prob_loss,
        "prob_beat_inflation": prob_beat_inflation,
        "n_simulations": int(n_simulations),
        "block_size_days": int(block_size_days),
        "seed": int(seed),
    }


def replay_historical_sip(
    daily_returns: pd.Series,
    initial_investment: float = 50000.0,
    monthly_sip: float = 10000.0,
    annual_step_up: float = 0.0,
) -> Dict:
    """Replay actual historical SIP investments on daily return data.

    Applies annual step-up on each 12-month anniversary of the start month
    (not calendar-year rollover) and returns per-installment contribution lots.
    """
    s = daily_returns.dropna().sort_index()
    if len(s) < 30:
        return {}

    bal = float(initial_investment)
    total_inv = float(initial_investment)
    sip = float(monthly_sip)
    prev_month = s.index[0].to_period("M")
    start_dt = s.index[0].date()
    months_elapsed = 0

    cashflows: List[Tuple[date, float]] = []
    lots: List[Dict] = []
    # Track cumulative unit NAV (start = 1.0) so FIFO lot value matches exact replay balance
    nav = 1.0
    if initial_investment > 0:
        cashflows.append((start_dt, -float(initial_investment)))
        lots.append({"date": start_dt, "amount": float(initial_investment), "units": float(initial_investment) / nav, "lot_type": "Lump Sum"})

    hist_rows = []
    for dt, r in s.items():
        cur_month = dt.to_period("M")
        if cur_month != prev_month:
            months_elapsed += 1
            if months_elapsed > 0 and months_elapsed % 12 == 0 and annual_step_up > 0:
                sip *= (1.0 + annual_step_up)
            if sip > 0:
                bal += sip
                total_inv += sip
                cashflows.append((dt.date(), -float(sip)))
                lots.append({"date": dt.date(), "amount": float(sip), "units": float(sip) / nav, "lot_type": f"SIP #{months_elapsed}"})
            prev_month = cur_month
        nav *= (1.0 + float(r))
        bal *= (1.0 + float(r))
        hist_rows.append({"Date": dt, "Invested": total_inv, "Portfolio_Value": bal})

    end_dt = s.index[-1].date()
    for lot in lots:
        lot["future_value"] = lot["units"] * nav
        lot["holding_days"] = int((end_dt - lot["date"]).days)

    cashflows.append((end_dt, float(bal)))
    xirr = compute_xirr(cashflows)
    hist_df = pd.DataFrame(hist_rows).set_index("Date")
    return {
        "history": hist_df,
        "total_invested": float(total_inv),
        "final_value": float(bal),
        "gain": float(bal - total_inv),
        "return_pct": float((bal / total_inv - 1.0) if total_inv > 0 else 0.0),
        "xirr": xirr,
        "contribution_lots": lots,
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


TAX_RULE_NOTES = (
    "Indian Listed Equity / Equity-Oriented ETF & Mutual Fund Tax Rules "
    "(Finance (No. 2) Act, 2024 effective 23 July 2024; unchanged in Budgets 2025 & 2026; "
    "renumbered under Income-tax Act, 2025 effective 1 April 2026: Sec. 111A -> Sec. 196, Sec. 112A -> Sec. 198). "
    "STCG (<= 12 months): 20% flat. LTCG (> 12 months): 12.5% above Rs. 1,25,000 aggregate annual exemption "
    "(no indexation). Health & Education Cess: 4% on tax (optional toggle). Surcharge (> Rs. 50L income) excluded. "
    "Gold/Silver ETFs (listed, from FY 2025-26): LTCG > 12M at 12.5% with NO Rs. 1.25L exemption; STCG at slab rate. "
    "Debt ETFs (>65% debt, acquired on/after 1 Apr 2023): Sec. 50AA (Sec. 76) deemed STCG at slab rate."
)


def estimate_indian_equity_tax(
    total_invested: float,
    future_value: float,
    holding_years: float,
    stcg_rate: float = 0.20,
    ltcg_rate: float = 0.125,
    ltcg_exemption: float = 125_000.0,
    include_cess: bool = False,
    cess_rate: float = 0.04,
) -> Dict:
    """Educational estimator for Indian listed-equity capital gains tax (single lump-sum lot)."""
    gain = max(0.0, float(future_value) - float(total_invested))
    if gain <= 0:
        return {
            "tax_type": "No Tax (Capital Loss / Breakeven)",
            "gross_gain": float(future_value - total_invested),
            "exemption_used": 0.0,
            "taxable_gain": 0.0,
            "base_tax": 0.0,
            "cess": 0.0,
            "estimated_tax": 0.0,
            "post_tax_value": float(future_value),
            "post_tax_gain": float(future_value - total_invested),
            "effective_tax_rate_on_gain": 0.0,
            "notes": TAX_RULE_NOTES,
        }

    if holding_years > 1.0:
        tax_type = f"LTCG ({ltcg_rate*100:.1f}% above ₹{ltcg_exemption:,.0f})"
        exemption_used = min(gain, float(ltcg_exemption))
        taxable_gain = max(0.0, gain - exemption_used)
        base_tax = taxable_gain * float(ltcg_rate)
    else:
        tax_type = f"STCG ({stcg_rate*100:.1f}% flat)"
        exemption_used = 0.0
        taxable_gain = gain
        base_tax = taxable_gain * float(stcg_rate)

    cess = base_tax * float(cess_rate) if include_cess else 0.0
    est_tax = base_tax + cess

    return {
        "tax_type": tax_type,
        "gross_gain": float(gain),
        "exemption_used": float(exemption_used),
        "taxable_gain": float(taxable_gain),
        "base_tax": float(base_tax),
        "cess": float(cess),
        "estimated_tax": float(est_tax),
        "post_tax_value": float(future_value - est_tax),
        "post_tax_gain": float(gain - est_tax),
        "effective_tax_rate_on_gain": float(est_tax / gain) if gain > 0 else 0.0,
        "notes": TAX_RULE_NOTES,
    }


def estimate_indian_sip_tax_fifo(
    contribution_lots: List[Dict],
    stcg_rate: float = 0.20,
    ltcg_rate: float = 0.125,
    ltcg_exemption: float = 125_000.0,
    include_cess: bool = True,
    cess_rate: float = 0.04,
    lt_holding_days: int = 365,
) -> Dict:
    """Compute Indian listed-equity capital gains tax for SIP + lump-sum using per-lot FIFO holding periods.

    Each element of ``contribution_lots`` must include:
      - ``amount``: INR cost basis of the installment
      - ``future_value``: INR value of that installment at redemption
      - ``holding_days``: calendar days held between purchase and redemption
    Lots held ``<= lt_holding_days`` (12 months) are classified as STCG (20%);
    lots held ``> lt_holding_days`` are classified as LTCG (12.5% above one annual
    aggregate ``ltcg_exemption`` of ₹1,25,000 on full single-date redemption).
    Short-term losses offset STCG first, then LTCG; long-term losses offset only LTCG
    per Indian Income-tax set-off rules.
    """
    st_gain_raw = 0.0
    lt_gain_raw = 0.0
    st_cost = 0.0
    lt_cost = 0.0
    st_lots = 0
    lt_lots = 0
    total_invested = 0.0
    total_fv = 0.0

    for lot in contribution_lots:
        cost = float(lot.get("amount", 0.0))
        fv = float(lot.get("future_value", cost))
        days = int(lot.get("holding_days", 0))
        gain = fv - cost
        total_invested += cost
        total_fv += fv
        if days > lt_holding_days:
            lt_gain_raw += gain
            lt_cost += cost
            lt_lots += 1
        else:
            st_gain_raw += gain
            st_cost += cost
            st_lots += 1

    # Statutory set-off: STCL can offset both STCG and LTCG; LTCL offsets only LTCG.
    st_net = st_gain_raw
    lt_net = lt_gain_raw
    if st_net < 0 and lt_net > 0:
        offset = min(abs(st_net), lt_net)
        st_net += offset
        lt_net -= offset

    taxable_stcg = max(0.0, st_net)
    exemption_used = min(max(0.0, lt_net), float(ltcg_exemption))
    taxable_ltcg = max(0.0, lt_net - exemption_used)

    stcg_tax = taxable_stcg * float(stcg_rate)
    ltcg_tax = taxable_ltcg * float(ltcg_rate)
    base_tax = stcg_tax + ltcg_tax
    cess = base_tax * float(cess_rate) if include_cess else 0.0
    total_tax = base_tax + cess

    net_gain = total_fv - total_invested
    return {
        "method": "FIFO Per-Installment Lot Calculation",
        "total_invested": float(total_invested),
        "future_value": float(total_fv),
        "gross_gain": float(net_gain),
        "stcg_lots": int(st_lots),
        "ltcg_lots": int(lt_lots),
        "stcg_cost": float(st_cost),
        "ltcg_cost": float(lt_cost),
        "stcg_gain": float(st_gain_raw),
        "ltcg_gain": float(lt_gain_raw),
        "taxable_stcg": float(taxable_stcg),
        "exemption_used": float(exemption_used),
        "taxable_ltcg": float(taxable_ltcg),
        "stcg_tax": float(stcg_tax),
        "ltcg_tax": float(ltcg_tax),
        "base_tax": float(base_tax),
        "cess": float(cess),
        "estimated_tax": float(total_tax),
        "post_tax_value": float(total_fv - total_tax),
        "post_tax_gain": float(net_gain - total_tax),
        "effective_tax_rate_on_gain": float(total_tax / net_gain) if net_gain > 0 else 0.0,
        "include_cess": bool(include_cess),
        "notes": TAX_RULE_NOTES,
    }
