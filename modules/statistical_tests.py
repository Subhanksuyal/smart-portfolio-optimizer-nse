"""Statistical validation, hypothesis testing, and confidence intervals (NumPy/SciPy only).

Designed for rigorous B.Sc. Data Science empirical evaluation of financial return series:
- Jarque-Bera normality test (skewness & fat tails / kurtosis)
- Ljung-Box autocorrelation test (weak-form market efficiency proxy)
- Paired t-test & Jobson-Korkie-Memmel Sharpe-difference test vs benchmark
- Moving-block bootstrap 95% confidence intervals for Return, Volatility & Sharpe
- Monthly returns calendar matrix for heatmap visualisations
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats

import config


def jarque_bera_test(returns: pd.Series) -> Dict:
    """Test H0: daily returns follow a Normal distribution."""
    s = returns.dropna().values
    if len(s) < 20:
        return {"valid": False, "reason": "Insufficient observations (<20)."}

    jb_stat, p_val = stats.jarque_bera(s)
    skew = float(stats.skew(s, bias=False))
    ex_kurt = float(stats.kurtosis(s, fisher=True, bias=False))
    is_normal = bool(p_val >= 0.05)
    verdict = (
        "Consistent with Normality (fail to reject H₀ at α=0.05)"
        if is_normal
        else "Non-Normal / Fat-Tailed (reject H₀ at α=0.05 — Historical VaR/CVaR preferred over Gaussian VaR)"
    )
    return {
        "valid": True,
        "n_obs": int(len(s)),
        "skewness": skew,
        "excess_kurtosis": ex_kurt,
        "jb_stat": float(jb_stat),
        "p_value": float(p_val),
        "is_normal": is_normal,
        "verdict": verdict,
    }


def ljung_box_test(returns: pd.Series, max_lag: int = 10) -> Dict:
    """Compute lag-1 autocorrelation and Ljung-Box Q statistic for serial correlation."""
    s = returns.dropna().values
    n = len(s)
    if n < max_lag + 15:
        return {"valid": False, "reason": "Insufficient observations for Ljung-Box test."}

    mu = float(np.mean(s))
    denom = float(np.sum((s - mu) ** 2))
    if denom <= 1e-18:
        return {"valid": False, "reason": "Zero variance series."}

    acfs = []
    for k in range(1, max_lag + 1):
        num = float(np.sum((s[k:] - mu) * (s[:-k] - mu)))
        acfs.append(num / denom)

    q_stat = float(n * (n + 2) * sum((acfs[k - 1] ** 2) / (n - k) for k in range(1, max_lag + 1)))
    p_val = float(1.0 - stats.chi2.cdf(q_stat, df=max_lag))
    independent = bool(p_val >= 0.05)
    return {
        "valid": True,
        "max_lag": int(max_lag),
        "lag1_acf": float(acfs[0]),
        "q_stat": q_stat,
        "p_value": p_val,
        "is_white_noise": independent,
        "verdict": (
            "No significant autocorrelation (consistent with weak-form EMH at α=0.05)"
            if independent
            else "Significant serial correlation detected (reject H₀ at α=0.05)"
        ),
    }


def compare_vs_benchmark_tests(
    port_returns: pd.Series,
    bench_returns: pd.Series,
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
    annual_factor: int = config.TRADING_DAYS_PER_YEAR,
) -> Dict:
    """Paired t-test on excess returns and Memmel (2003) Sharpe-ratio difference test."""
    df = pd.concat([port_returns.rename("p"), bench_returns.rename("b")], axis=1, sort=True).dropna()
    n = len(df)
    if n < 30:
        return {"valid": False, "reason": "Insufficient overlapping days (<30)."}

    p = df["p"].values
    b = df["b"].values
    diff = p - b
    ann_excess = float(np.mean(diff) * annual_factor)
    t_stat, t_pval = stats.ttest_1samp(diff, 0.0)

    # Jobson-Korkie (1981) with Memmel (2003) correction for Sharpe equality
    rf_d = risk_free_rate / annual_factor
    ex_p = p - rf_d
    ex_b = b - rf_d
    mu_p, mu_b = float(np.mean(ex_p)), float(np.mean(ex_b))
    sd_p, sd_b = float(np.std(ex_p, ddof=1)), float(np.std(ex_b, ddof=1))
    rho = float(np.corrcoef(ex_p, ex_b)[0, 1]) if sd_p > 1e-12 and sd_b > 1e-12 else 0.0

    sr_p_d = mu_p / sd_p if sd_p > 1e-12 else 0.0
    sr_b_d = mu_b / sd_b if sd_b > 1e-12 else 0.0
    theta_num = (
        2.0 * (1.0 - rho)
        + 0.5 * (sr_p_d ** 2 + sr_b_d ** 2 - 2.0 * sr_p_d * sr_b_d * (rho ** 2))
    )
    if theta_num > 1e-12:
        z_stat = float((sr_p_d - sr_b_d) / np.sqrt(theta_num / n))
        z_pval = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
    else:
        z_stat, z_pval = 0.0, 1.0

    sr_p_ann = sr_p_d * np.sqrt(annual_factor)
    sr_b_ann = sr_b_d * np.sqrt(annual_factor)

    return {
        "valid": True,
        "n_days": int(n),
        "ann_excess_return": ann_excess,
        "active_t_stat": float(t_stat),
        "active_p_value": float(t_pval),
        "active_significant": bool(t_pval < 0.05),
        "port_sharpe": float(sr_p_ann),
        "bench_sharpe": float(sr_b_ann),
        "sharpe_diff": float(sr_p_ann - sr_b_ann),
        "sharpe_z_stat": z_stat,
        "sharpe_p_value": z_pval,
        "sharpe_significant": bool(z_pval < 0.05),
        "active_verdict": (
            f"Statistically significant outperformance (p={t_pval:.4f})"
            if (t_pval < 0.05 and ann_excess > 0)
            else (
                f"Statistically significant underperformance (p={t_pval:.4f})"
                if (t_pval < 0.05 and ann_excess < 0)
                else f"Not statistically distinguishable from NIFTY 50 at α=0.05 (p={t_pval:.4f})"
            )
        ),
        "sharpe_verdict": (
            f"Significant Sharpe difference (p={z_pval:.4f})"
            if z_pval < 0.05
            else f"Sharpe difference not significant at α=0.05 (p={z_pval:.4f})"
        ),
    }


def bootstrap_metric_cis(
    returns: pd.Series,
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
    n_boot: int = 800,
    block_size: int = 10,
    alpha: float = 0.05,
    seed: int = config.RANDOM_SEED,
    annual_factor: int = config.TRADING_DAYS_PER_YEAR,
) -> Dict:
    """Compute moving-block bootstrap confidence intervals for Return, Volatility, and Sharpe."""
    s = returns.dropna().values
    n = len(s)
    if n < max(40, block_size * 2):
        return {"valid": False, "reason": "Insufficient observations for block bootstrap."}

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size

    ann_rets = np.zeros(n_boot)
    ann_vols = np.zeros(n_boot)
    sharpes = np.zeros(n_boot)

    for i in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(st, st + block_size) for st in starts])[:n]
        sample = s[idx]
        m = float(np.mean(sample) * annual_factor)
        v = float(np.std(sample, ddof=1) * np.sqrt(annual_factor))
        ann_rets[i] = m
        ann_vols[i] = v
        sharpes[i] = (m - risk_free_rate) / v if v > 1e-10 else 0.0

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    def _ci(arr: np.ndarray) -> Dict[str, float]:
        return {
            "point": float(np.mean(arr)),
            "lower": float(np.percentile(arr, lo_q)),
            "upper": float(np.percentile(arr, hi_q)),
        }

    return {
        "valid": True,
        "confidence": float(1.0 - alpha),
        "n_boot": int(n_boot),
        "block_size": int(block_size),
        "annual_return": _ci(ann_rets),
        "annual_volatility": _ci(ann_vols),
        "sharpe_ratio": _ci(sharpes),
    }


def monthly_returns_matrix(daily_returns: pd.Series) -> pd.DataFrame:
    """Aggregate daily simple returns into a Year × Month compounded return matrix."""
    s = daily_returns.dropna().sort_index()
    if s.empty:
        return pd.DataFrame()
    s.index = pd.to_datetime(s.index)
    try:
        monthly = (1.0 + s).resample("ME").prod() - 1.0
    except Exception:
        monthly = (1.0 + s).resample("M").prod() - 1.0

    df = pd.DataFrame({
        "Year": monthly.index.year,
        "Month": monthly.index.month,
        "Return": monthly.values,
    })
    piv = df.pivot(index="Year", columns="Month", values="Return")
    month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                   7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
    piv.columns = [month_names.get(int(c), str(c)) for c in piv.columns]
    # Add full-year compounded return column
    piv["FY/YTD"] = (1.0 + piv.fillna(0.0)).prod(axis=1) - 1.0
    return piv
