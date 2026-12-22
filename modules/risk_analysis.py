"""Portfolio and single-asset risk analytics module."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.covariance import LedoitWolf

import config


def compute_covariance_matrix(
    returns_df: pd.DataFrame,
    method: str = "Sample",
    annualize: bool = True,
    annual_factor: int = config.TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Compute covariance matrix using Sample or Ledoit-Wolf shrinkage."""
    if returns_df is None or returns_df.empty:
        return pd.DataFrame()
    clean = returns_df.dropna(how="any")
    if len(clean) < 2:
        cov = np.eye(returns_df.shape[1]) * 1e-4
        return pd.DataFrame(cov, index=returns_df.columns, columns=returns_df.columns)

    if method == "Ledoit-Wolf" and len(clean) >= 10:
        lw = LedoitWolf().fit(clean.values)
        cov_mat = lw.covariance_
    else:
        cov_mat = np.cov(clean.values, rowvar=False, ddof=1)
        if cov_mat.ndim == 0:
            cov_mat = np.array([[float(cov_mat)]])

    if annualize:
        cov_mat = cov_mat * annual_factor

    # Symmetrise and clip tiny negative eigenvalues for positive semi-definiteness
    cov_mat = 0.5 * (cov_mat + cov_mat.T)
    eigvals, eigvecs = np.linalg.eigh(cov_mat)
    if np.any(eigvals < 1e-10):
        eigvals = np.maximum(eigvals, 1e-10)
        cov_mat = (eigvecs * eigvals) @ eigvecs.T
        cov_mat = 0.5 * (cov_mat + cov_mat.T)
    return pd.DataFrame(cov_mat, index=clean.columns, columns=clean.columns)


def compute_correlation_matrix(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix."""
    if returns_df is None or returns_df.empty:
        return pd.DataFrame()
    return returns_df.dropna(how="any").corr()


def compute_max_drawdown(returns_series: pd.Series) -> Tuple[float, pd.Series, Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    """Compute maximum drawdown (negative fraction), drawdown series, peak date, trough date."""
    s = returns_series.dropna()
    if s.empty:
        return 0.0, pd.Series(dtype=float), None, None
    wealth = (1.0 + s).cumprod()
    running_max = wealth.cummax()
    dd = (wealth / running_max) - 1.0
    trough_date = dd.idxmin()
    max_dd = float(dd.loc[trough_date])
    peak_date = wealth.loc[:trough_date].idxmax()
    return max_dd, dd, peak_date, trough_date


def compute_var_cvar(
    returns_series: pd.Series,
    confidence: float = 0.95,
    method: str = "historical",
) -> Tuple[float, float]:
    """Compute daily VaR and CVaR (Expected Shortfall) as negative loss fractions."""
    s = returns_series.dropna().values
    if len(s) < 5:
        return 0.0, 0.0
    alpha = 1.0 - confidence

    if method == "parametric":
        mu = float(np.mean(s))
        sigma = float(np.std(s, ddof=1))
        z = norm.ppf(alpha)
        var = mu + z * sigma
        cvar = mu - sigma * norm.pdf(z) / alpha
        return float(var), float(cvar)

    var = float(np.percentile(s, alpha * 100.0))
    tail = s[s <= var]
    cvar = float(np.mean(tail)) if len(tail) > 0 else var
    return var, cvar


def compute_beta_alpha(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
    annual_factor: int = config.TRADING_DAYS_PER_YEAR,
) -> Dict[str, float]:
    """Compute CAPM beta, annualised Jensen's alpha, tracking error, and information ratio."""
    df = pd.concat([asset_returns.rename("a"), benchmark_returns.rename("b")], axis=1, sort=True).dropna()
    if len(df) < 10:
        return {"beta": np.nan, "alpha": np.nan, "tracking_error": np.nan, "information_ratio": np.nan, "r_squared": np.nan}

    var_b = float(df["b"].var(ddof=1))
    if var_b <= 1e-12:
        return {"beta": 0.0, "alpha": 0.0, "tracking_error": 0.0, "information_ratio": 0.0, "r_squared": 0.0}

    cov_ab = float(np.cov(df["a"], df["b"], ddof=1)[0, 1])
    beta = cov_ab / var_b
    ann_a = float(df["a"].mean() * annual_factor)
    ann_b = float(df["b"].mean() * annual_factor)
    alpha = ann_a - (risk_free_rate + beta * (ann_b - risk_free_rate))

    active = df["a"] - df["b"]
    te = float(active.std(ddof=1) * np.sqrt(annual_factor))
    ir = float(active.mean() * annual_factor / te) if te > 1e-10 else 0.0

    corr = float(df["a"].corr(df["b"]))
    r2 = corr ** 2 if not np.isnan(corr) else 0.0
    return {
        "beta": float(beta),
        "alpha": float(alpha),
        "tracking_error": te,
        "information_ratio": ir,
        "r_squared": float(r2),
    }


def compute_asset_metrics(
    returns_series: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
    annual_factor: int = config.TRADING_DAYS_PER_YEAR,
) -> Dict[str, float]:
    """Compute comprehensive single-asset or portfolio return & risk metrics."""
    s = returns_series.dropna()
    if len(s) < 2:
        return {
            "total_return": 0.0, "cagr": 0.0, "annual_return": 0.0,
            "annual_volatility": 0.0, "sharpe_ratio": 0.0, "sortino_ratio": 0.0,
            "max_drawdown": 0.0, "calmar_ratio": 0.0, "var_95": 0.0, "cvar_95": 0.0,
            "var_99": 0.0, "cvar_99": 0.0, "win_rate": 0.0, "beta": np.nan,
            "alpha": np.nan, "tracking_error": np.nan, "information_ratio": np.nan,
            "n_days": int(len(s)),
        }

    cum = float((1.0 + s).prod())
    total_return = cum - 1.0
    years = len(s) / annual_factor
    cagr = (cum ** (1.0 / years) - 1.0) if (cum > 0 and years > 0) else -1.0
    ann_return = float(s.mean() * annual_factor)
    ann_vol = float(s.std(ddof=1) * np.sqrt(annual_factor))
    sharpe = (ann_return - risk_free_rate) / ann_vol if ann_vol > 1e-10 else 0.0

    # Downside deviation (below daily MAR = rf/252)
    daily_rf = risk_free_rate / annual_factor
    downside = np.minimum(s.values - daily_rf, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(annual_factor))
    sortino = (ann_return - risk_free_rate) / downside_dev if downside_dev > 1e-10 else 0.0

    max_dd, _, peak_dt, trough_dt = compute_max_drawdown(s)
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-10 else 0.0

    var95, cvar95 = compute_var_cvar(s, 0.95, "historical")
    var99, cvar99 = compute_var_cvar(s, 0.99, "historical")
    win_rate = float((s > 0).mean())

    metrics = {
        "total_return": total_return,
        "cagr": float(cagr),
        "annual_return": ann_return,
        "annual_volatility": ann_vol,
        "sharpe_ratio": float(sharpe),
        "sortino_ratio": float(sortino),
        "max_drawdown": float(max_dd),
        "peak_date": peak_dt.strftime("%Y-%m-%d") if peak_dt is not None else None,
        "trough_date": trough_dt.strftime("%Y-%m-%d") if trough_dt is not None else None,
        "calmar_ratio": float(calmar),
        "var_95": var95,
        "cvar_95": cvar95,
        "var_99": var99,
        "cvar_99": cvar99,
        "skewness": float(s.skew()) if len(s) > 2 else 0.0,
        "kurtosis": float(s.kurtosis()) if len(s) > 3 else 0.0,
        "win_rate": win_rate,
        "n_days": int(len(s)),
        "beta": np.nan,
        "alpha": np.nan,
        "tracking_error": np.nan,
        "information_ratio": np.nan,
        "r_squared": np.nan,
    }

    if benchmark_returns is not None and len(benchmark_returns) > 10:
        ba = compute_beta_alpha(s, benchmark_returns, risk_free_rate, annual_factor)
        metrics.update(ba)

    return metrics


def compute_risk_contributions(
    weights: np.ndarray,
    cov_matrix: np.ndarray,
    symbols: List[str],
) -> pd.DataFrame:
    """Compute marginal and percentage risk contribution for each asset."""
    w = np.asarray(weights, dtype=float)
    cov = np.asarray(cov_matrix, dtype=float)
    port_var = float(w.T @ cov @ w)
    port_vol = float(np.sqrt(max(port_var, 0.0)))

    if port_vol <= 1e-12:
        zeros = np.zeros_like(w)
        return pd.DataFrame({
            "Symbol": symbols,
            "Weight": w,
            "Individual_Vol": np.sqrt(np.maximum(np.diag(cov), 0.0)),
            "Marginal_RC": zeros,
            "Risk_Contribution": zeros,
            "Risk_Contribution_Pct": zeros,
        })

    mrc = (cov @ w) / port_vol
    rc = w * mrc
    rc_pct = rc / port_vol
    indiv_vol = np.sqrt(np.maximum(np.diag(cov), 0.0))

    return pd.DataFrame({
        "Symbol": symbols,
        "Weight": w,
        "Individual_Vol": indiv_vol,
        "Marginal_RC": mrc,
        "Risk_Contribution": rc,
        "Risk_Contribution_Pct": rc_pct,
    })


def compute_diversification_metrics(
    weights: Dict[str, float],
    sector_map: Dict[str, str],
    cov_df: Optional[pd.DataFrame] = None,
) -> Dict[str, float]:
    """Compute HHI, Effective N, Sector HHI, Max Sector Weight, and Diversification Ratio."""
    syms = list(weights.keys())
    w = np.array([weights[s] for s in syms], dtype=float)
    total = float(w.sum())
    if total > 0:
        w = w / total

    hhi_stock = float(np.sum(w ** 2) * 10000.0)
    eff_n = float(1.0 / np.sum(w ** 2)) if np.sum(w ** 2) > 1e-12 else 0.0
    max_stock_w = float(np.max(w)) if len(w) > 0 else 0.0

    sector_weights: Dict[str, float] = {}
    for s, wt in zip(syms, w):
        sec = sector_map.get(s, "Other")
        sector_weights[sec] = sector_weights.get(sec, 0.0) + float(wt)
    sw = np.array(list(sector_weights.values()), dtype=float)
    hhi_sector = float(np.sum(sw ** 2) * 10000.0)
    max_sector_w = float(np.max(sw)) if len(sw) > 0 else 0.0

    div_ratio = 1.0
    if cov_df is not None and not cov_df.empty and all(s in cov_df.columns for s in syms):
        cov = cov_df.loc[syms, syms].values
        indiv_vols = np.sqrt(np.maximum(np.diag(cov), 0.0))
        port_vol = float(np.sqrt(max(float(w.T @ cov @ w), 0.0)))
        if port_vol > 1e-12:
            div_ratio = float((w @ indiv_vols) / port_vol)

    return {
        "hhi_stock": hhi_stock,
        "effective_n": eff_n,
        "max_stock_weight": max_stock_w,
        "hhi_sector": hhi_sector,
        "max_sector_weight": max_sector_w,
        "n_sectors": int(len([v for v in sector_weights.values() if v > 1e-4])),
        "n_holdings": int(np.sum(w > 1e-4)),
        "diversification_ratio": div_ratio,
        "sector_weights": sector_weights,
    }


def compute_turnover(old_weights: Dict[str, float], new_weights: Dict[str, float]) -> float:
    """Compute one-way portfolio turnover: 0.5 * sum(|w_new - w_old|)."""
    all_syms = set(old_weights.keys()) | set(new_weights.keys())
    return 0.5 * float(sum(abs(new_weights.get(s, 0.0) - old_weights.get(s, 0.0)) for s in all_syms))


def compute_portfolio_returns(returns_df: pd.DataFrame, weights: Dict[str, float]) -> pd.Series:
    """Compute daily buy-and-rebalance constant-weight portfolio return series."""
    syms = [s for s in weights.keys() if s in returns_df.columns and abs(weights[s]) > 0]
    if not syms:
        return pd.Series(dtype=float)
    sub = returns_df[syms].fillna(0.0)
    w = np.array([weights[s] for s in syms], dtype=float)
    if abs(w.sum()) > 0:
        w = w / w.sum()
    return pd.Series(sub.values @ w, index=sub.index, name="Portfolio")
