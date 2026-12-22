"""Return estimation, technical indicators, and multi-factor scoring module."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

import config


def estimate_expected_returns(
    returns_df: pd.DataFrame,
    method: str = "Historical Mean",
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
    benchmark_returns: Optional[pd.Series] = None,
    shrinkage_alpha: float = 0.25,
    ewma_span: int = 126,
    annual_factor: int = config.TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Estimate annualised expected returns for each column in returns_df.

    Supported methods:
    - "Historical Mean": arithmetic annualised mean daily return
    - "CAGR": geometric annualised return
    - "EWMA": exponentially weighted recent mean
    - "Shrinkage (Bayes-Stein)": shrinkage toward grand cross-sectional mean
    - "CAPM": Rf + beta * (E[Rm] - Rf) when benchmark_returns is provided
    """
    if returns_df is None or returns_df.empty:
        return pd.Series(dtype=float)

    arith_mean = returns_df.mean() * annual_factor

    if method == "Historical Mean":
        return arith_mean.astype(float)

    if method == "CAGR":
        out = {}
        for col in returns_df.columns:
            s = returns_df[col].dropna()
            if len(s) < 2:
                out[col] = 0.0
            else:
                cum = float((1.0 + s).prod())
                years = len(s) / annual_factor
                out[col] = (cum ** (1.0 / years) - 1.0) if (cum > 0 and years > 0) else -1.0
        return pd.Series(out, dtype=float)

    if method == "EWMA":
        ewm = returns_df.ewm(span=min(ewma_span, max(10, len(returns_df))), adjust=False).mean().iloc[-1]
        return (ewm * annual_factor).astype(float)

    if method == "Shrinkage (Bayes-Stein)":
        grand_mean = float(arith_mean.mean())
        alpha = float(np.clip(shrinkage_alpha, 0.0, 1.0))
        shrunk = (1.0 - alpha) * arith_mean + alpha * grand_mean
        return shrunk.astype(float)

    if method == "CAPM" and benchmark_returns is not None and len(benchmark_returns) > 20:
        aligned = returns_df.join(benchmark_returns.rename("_mkt"), how="inner").dropna(how="any")
        if len(aligned) < 20:
            return arith_mean.astype(float)
        mkt = aligned["_mkt"]
        mkt_var = float(mkt.var(ddof=1))
        mkt_ann = float(mkt.mean() * annual_factor)
        out = {}
        for col in returns_df.columns:
            if col not in aligned.columns or mkt_var <= 1e-12:
                out[col] = float(arith_mean.get(col, risk_free_rate))
            else:
                cov = float(np.cov(aligned[col], mkt, ddof=1)[0, 1])
                beta = cov / mkt_var
                out[col] = risk_free_rate + beta * (mkt_ann - risk_free_rate)
        return pd.Series(out, dtype=float)

    return arith_mean.astype(float)


def compute_technical_indicators(stock_df: pd.DataFrame) -> pd.DataFrame:
    """Compute MA20, MA50, MA200, RSI(14), MACD(12,26,9), Bollinger Bands, rolling vol."""
    if stock_df is None or stock_df.empty:
        return pd.DataFrame()

    df = stock_df.sort_values("Date").copy()
    close = df["Adj Close"].astype(float)

    df["Daily_Return"] = close.pct_change()
    df["MA20"] = close.rolling(20, min_periods=5).mean()
    df["MA50"] = close.rolling(50, min_periods=10).mean()
    df["MA200"] = close.rolling(200, min_periods=20).mean()

    # RSI (14) using Wilder's smoothing
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI14"] = 100.0 - (100.0 / (1.0 + rs))
    df.loc[(avg_loss == 0) & (avg_gain > 0), "RSI14"] = 100.0
    df.loc[(avg_loss == 0) & (avg_gain == 0), "RSI14"] = 50.0

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # Bollinger Bands (20, 2)
    bb_std = close.rolling(20, min_periods=5).std()
    df["BB_Upper"] = df["MA20"] + 2.0 * bb_std
    df["BB_Lower"] = df["MA20"] - 2.0 * bb_std

    # Rolling annualised volatility (30d)
    df["Vol_30D"] = df["Daily_Return"].rolling(30, min_periods=10).std() * np.sqrt(config.TRADING_DAYS_PER_YEAR)

    # Cumulative drawdown
    cum_max = close.cummax()
    df["Drawdown"] = (close / cum_max) - 1.0
    return df


def compute_factor_scores(
    returns_df: pd.DataFrame,
    price_matrix: Optional[pd.DataFrame] = None,
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
    weights: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Compute cross-sectional factor z-scores and composite score for Factor-Based Allocation.

    Factors (computed purely from historical price/return data, no look-ahead):
    - Momentum: 12M minus 1M return (if >= 252 days, else full window)
    - Low Volatility: negative annualised volatility (higher score = calmer stock)
    - Risk-Adjusted Quality: Sharpe ratio proxy
    - Trend Strength: latest price relative to 200D/available MA
    """
    if returns_df is None or returns_df.empty:
        return pd.DataFrame()

    if weights is None:
        weights = {
            "momentum": 0.30,
            "low_vol": 0.25,
            "quality_sharpe": 0.30,
            "trend": 0.15,
        }

    ann = config.TRADING_DAYS_PER_YEAR
    records = []
    for sym in returns_df.columns:
        s = returns_df[sym].dropna()
        if len(s) < 20:
            continue
        # Momentum 12-1M or full window
        if len(s) >= 252:
            mom = float((1.0 + s.iloc[-252:-21]).prod() - 1.0)
        else:
            mom = float((1.0 + s).prod() - 1.0)

        vol = float(s.std(ddof=1) * np.sqrt(ann))
        ann_ret = float(s.mean() * ann)
        sharpe = (ann_ret - risk_free_rate) / vol if vol > 1e-10 else 0.0

        # Trend relative to MA
        if price_matrix is not None and sym in price_matrix.columns:
            p = price_matrix[sym].dropna()
            win = min(200, max(20, len(p)))
            ma = float(p.iloc[-win:].mean()) if len(p) >= 20 else float(p.iloc[-1])
            trend = (float(p.iloc[-1]) / ma) - 1.0 if ma > 0 else 0.0
        else:
            cum = (1.0 + s).cumprod()
            win = min(200, max(20, len(cum)))
            trend = float(cum.iloc[-1] / cum.iloc[-win:].mean() - 1.0)

        records.append({
            "Symbol": sym,
            "Momentum": mom,
            "Volatility": vol,
            "Sharpe_Proxy": sharpe,
            "Trend": trend,
        })

    if not records:
        return pd.DataFrame()

    fdf = pd.DataFrame(records).set_index("Symbol")

    def _zscore(series: pd.Series) -> pd.Series:
        std = float(series.std(ddof=0))
        if std < 1e-10:
            return pd.Series(0.0, index=series.index)
        return ((series - series.mean()) / std).clip(-3.0, 3.0)

    fdf["Z_Momentum"] = _zscore(fdf["Momentum"])
    fdf["Z_LowVol"] = _zscore(-fdf["Volatility"])
    fdf["Z_Quality"] = _zscore(fdf["Sharpe_Proxy"])
    fdf["Z_Trend"] = _zscore(fdf["Trend"])

    fdf["Composite_Score"] = (
        weights.get("momentum", 0.30) * fdf["Z_Momentum"]
        + weights.get("low_vol", 0.25) * fdf["Z_LowVol"]
        + weights.get("quality_sharpe", 0.30) * fdf["Z_Quality"]
        + weights.get("trend", 0.15) * fdf["Z_Trend"]
    )
    return fdf.sort_values("Composite_Score", ascending=False)
