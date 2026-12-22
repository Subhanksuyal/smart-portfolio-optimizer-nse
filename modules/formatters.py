"""Formatting helpers and financial term glossary tooltips."""

from __future__ import annotations

import math
from typing import Optional


def format_inr(value: Optional[float], decimals: int = 2, compact: bool = False) -> str:
    """Format a numeric value using the Indian numbering system (Lakhs/Crores)."""
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "N/A"
    sign = "-" if value < 0 else ""
    abs_val = abs(float(value))

    if compact:
        if abs_val >= 1e7:
            return f"{sign}₹{abs_val / 1e7:,.2f} Cr"
        if abs_val >= 1e5:
            return f"{sign}₹{abs_val / 1e5:,.2f} L"
        if abs_val >= 1e3:
            return f"{sign}₹{abs_val / 1e3:,.2f} K"
        return f"{sign}₹{abs_val:,.{decimals}f}"

    if decimals > 0:
        formatted = f"{abs_val:.{decimals}f}"
        int_part, dec_part = formatted.split(".")
        dec_str = f".{dec_part}"
    else:
        int_part = f"{round(abs_val):.0f}"
        dec_str = ""

    # Indian grouping: last 3 digits, then pairs of 2 digits
    if len(int_part) > 3:
        last_three = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        int_grouped = ",".join(groups) + "," + last_three
    else:
        int_grouped = int_part

    return f"{sign}₹{int_grouped}{dec_str}"


def format_pct(value: Optional[float], decimals: int = 2, signed: bool = False) -> str:
    """Format a decimal fraction (e.g. 0.1234) as a percentage string."""
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "N/A"
    pct = float(value) * 100.0
    if signed:
        return f"{pct:+.{decimals}f}%"
    return f"{pct:.{decimals}f}%"


def format_num(value: Optional[float], decimals: int = 2) -> str:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "N/A"
    return f"{float(value):,.{decimals}f}"


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator is None or abs(denominator) < 1e-12:
        return default
    return float(numerator) / float(denominator)


GLOSSARY = {
    "CAGR": "Compound Annual Growth Rate: the geometric annualised rate of return over a period.",
    "Volatility": "Annualised standard deviation of daily returns, measuring total price dispersion/risk.",
    "Sharpe Ratio": "Excess return over the risk-free rate per unit of total volatility: (Rp - Rf) / σp.",
    "Sortino Ratio": "Excess return over the risk-free rate per unit of downside deviation (penalises only negative returns).",
    "Beta": "Sensitivity of a stock or portfolio's returns to movements in the NIFTY 50 benchmark.",
    "Alpha": "Annualised return in excess of what CAPM predicts given the portfolio's Beta.",
    "Maximum Drawdown": "Largest peak-to-trough percentage decline observed during the selected period.",
    "VaR": "Value at Risk (95%): the daily loss threshold exceeded in the worst 5% of historical sessions.",
    "CVaR": "Conditional VaR (Expected Shortfall): average loss on days when losses exceed the VaR threshold.",
    "HHI": "Herfindahl-Hirschman Index: sum of squared weights (0–10,000 scale). Lower values indicate better diversification.",
    "Risk Parity": "Allocation strategy where every stock contributes equally to total portfolio variance.",
    "Efficient Frontier": "Curve of optimal portfolios offering the highest expected return for each level of risk.",
    "Turnover": "Half the sum of absolute weight changes during rebalancing (one-way turnover).",
    "XIRR": "Extended Internal Rate of Return: annualised return accounting for irregular cash-flow dates such as SIPs.",
    "RSI": "Relative Strength Index (14-day): momentum oscillator (0–100). >70 suggests overbought; <30 oversold.",
    "MACD": "Moving Average Convergence Divergence: difference between 12-day and 26-day EMAs, plotted with a 9-day signal line.",
    "Tracking Error": "Annualised standard deviation of active returns (portfolio minus benchmark).",
    "Diversification Ratio": "Weighted sum of individual volatilities divided by portfolio volatility (>1 indicates diversification benefit).",
    "Survivorship Bias": "Using today's index constituents to backtest past years omits companies that were removed from the index.",
}
