"""Market regime detection using rule-based indicators and leak-free K-Means clustering."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import config
from modules.risk_analysis import compute_asset_metrics


REGIME_COLORS = {
    "Bull": "#10b981",
    "Bear": "#ef4444",
    "Sideways": "#f59e0b",
    "High-Volatility": "#8b5cf6",
    "Insufficient History": "#64748b",
}

REGIME_ORDER = ["Bull", "Sideways", "Bear", "High-Volatility", "Insufficient History"]


def detect_regimes_rule_based(
    benchmark_df: pd.DataFrame,
    vol_percentile: float = 0.80,
    ret_window: int = 63,
    vol_window: int = 30,
) -> pd.DataFrame:
    """Classify market regimes causally (using ONLY data up to each date t).

    Rules evaluated at date t:
    - High-Volatility: rolling 30D vol > expanding `vol_percentile` quantile (min 120d history)
    - Bull: Close > MA50 and rolling 63D return > +3% (and MA50 >= MA200 when MA200 available)
    - Bear: Close < MA50 and rolling 63D return < -3% (or Close < MA200 and rolling 63D < -2%)
    - Sideways: otherwise
    """
    df = benchmark_df.sort_values("Date").copy()
    df["Date"] = pd.to_datetime(df["Date"])
    close = df["Adj Close"].astype(float)
    df["Return"] = close.pct_change()
    df["MA50"] = close.rolling(50, min_periods=15).mean()
    df["MA200"] = close.rolling(200, min_periods=50).mean()
    df["Roll_Return"] = close.pct_change(ret_window)
    df["Roll_Vol"] = df["Return"].rolling(vol_window, min_periods=15).std() * np.sqrt(config.TRADING_DAYS_PER_YEAR)

    # Strictly causal expanding volatility threshold (no full-sample median look-ahead!)
    df["Vol_Threshold"] = df["Roll_Vol"].expanding(min_periods=90).quantile(vol_percentile)

    regimes = []
    for r in df.to_dict(orient="records"):
        adj_c = r.get("Adj Close")
        rv = r.get("Roll_Vol")
        rr = r.get("Roll_Return")
        ma50 = r.get("MA50")
        ma200 = r.get("MA200")
        vt = r.get("Vol_Threshold")
        if pd.isna(rv) or pd.isna(rr) or pd.isna(ma50) or pd.isna(adj_c):
            regimes.append("Sideways")
            continue
        if pd.notna(vt) and rv >= vt and rv > 0.16:
            regimes.append("High-Volatility")
        elif adj_c > ma50 and rr > 0.03:
            if pd.notna(ma200) and ma50 < ma200 and rr < 0.06:
                regimes.append("Sideways")
            else:
                regimes.append("Bull")
        elif adj_c < ma50 and rr < -0.03:
            regimes.append("Bear")
        elif pd.notna(ma200) and adj_c < ma200 and rr < -0.02:
            regimes.append("Bear")
        else:
            regimes.append("Sideways")

    df["Regime_Rule"] = regimes
    return df.dropna(subset=["Return"]).reset_index(drop=True)


def detect_regimes_kmeans_walkforward(
    regime_df: pd.DataFrame,
    min_train_days: int = 252,
    refit_step: int = 63,
    n_clusters: int = 4,
    random_state: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Walk-forward K-Means clustering fitted ONLY on past data available at decision date.

    Prevents look-ahead bias by periodically re-fitting StandardScaler + KMeans
    using rows <= t and predicting only future rows (t, t + refit_step].
    Cluster labels are mapped semantically from training-window stats:
    - highest vol cluster -> High-Volatility
    - highest mean return among remaining -> Bull
    - lowest mean return among remaining -> Bear
    - middle -> Sideways
    """
    df = regime_df.copy().reset_index(drop=True)
    df["Trend_Gap"] = (df["Adj Close"] / df["MA50"].replace(0, np.nan)) - 1.0
    features = df[["Roll_Return", "Roll_Vol", "Trend_Gap"]].ffill().fillna(0.0)

    preds = ["Insufficient History"] * len(df)
    start = min(min_train_days, max(60, len(df) // 3))

    for t in range(start, len(df), refit_step):
        X_train = features.iloc[:t].values
        X_pred = features.iloc[t: min(t + refit_step, len(df))].values
        if len(X_pred) == 0:
            break

        scaler = StandardScaler()
        Xs_train = scaler.fit_transform(X_train)
        Xs_pred = scaler.transform(X_pred)

        km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        train_labels = km.fit_predict(Xs_train)
        pred_labels = km.predict(Xs_pred)

        # Map cluster IDs to human labels using ONLY training set stats
        stats = {}
        for c in range(n_clusters):
            mask = train_labels == c
            if mask.sum() == 0:
                stats[c] = (0.0, 0.0)
            else:
                stats[c] = (float(X_train[mask, 0].mean()), float(X_train[mask, 1].mean()))

        high_vol_c = max(stats.keys(), key=lambda c: stats[c][1])
        remaining = [c for c in stats.keys() if c != high_vol_c]
        bull_c = max(remaining, key=lambda c: stats[c][0])
        bear_c = min(remaining, key=lambda c: stats[c][0])
        label_map = {high_vol_c: "High-Volatility", bull_c: "Bull", bear_c: "Bear"}
        for c in range(n_clusters):
            if c not in label_map:
                label_map[c] = "Sideways"

        for i, pl in enumerate(pred_labels):
            preds[t + i] = label_map[int(pl)]

    df["Regime_KMeans"] = preds
    return df


def align_portfolio_regimes(
    portfolio_returns: pd.Series,
    regime_df: pd.DataFrame,
    regime_col: str = "Regime_Rule",
) -> pd.DataFrame:
    """Inner-join portfolio returns with regime labels on matching dates and drop NaNs."""
    reg = regime_df.set_index("Date")[[regime_col, "Return"]].rename(columns={"Return": "Benchmark_Return"})
    joined = reg.join(portfolio_returns.rename("Portfolio_Return"), how="inner").dropna()
    return joined.sort_index()


def summarize_aligned_regime_distribution(
    aligned_df: pd.DataFrame,
    regime_col: str = "Regime_Rule",
) -> pd.DataFrame:
    """Count days and exact percentage share across all rows of an aligned regime DataFrame."""
    if aligned_df.empty:
        return pd.DataFrame(columns=["Regime", "Days", "Pct_of_Time"])
    counts = aligned_df[regime_col].value_counts()
    total = int(len(aligned_df))
    ordered_labels = [lbl for lbl in REGIME_ORDER if lbl in counts.index]
    extra_labels = sorted(lbl for lbl in counts.index if lbl not in REGIME_ORDER)
    rows = [
        {
            "Regime": str(lbl),
            "Days": int(counts[lbl]),
            "Pct_of_Time": float(counts[lbl] / total),
        }
        for lbl in ordered_labels + extra_labels
    ]
    return pd.DataFrame(rows)


def analyze_portfolio_by_regime(
    portfolio_returns: pd.Series,
    regime_df: pd.DataFrame,
    regime_col: str = "Regime_Rule",
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
) -> pd.DataFrame:
    """Evaluate portfolio performance broken down by each detected market regime."""
    joined = align_portfolio_regimes(portfolio_returns, regime_df, regime_col=regime_col)
    if joined.empty:
        return pd.DataFrame()

    rows = []
    for label in ["Bull", "Sideways", "Bear", "High-Volatility"]:
        sub = joined[joined[regime_col] == label]
        if len(sub) < 5:
            continue
        pm = compute_asset_metrics(sub["Portfolio_Return"], sub["Benchmark_Return"], risk_free_rate=risk_free_rate)
        bm = compute_asset_metrics(sub["Benchmark_Return"], risk_free_rate=risk_free_rate)
        rows.append({
            "Regime": label,
            "Days": int(len(sub)),
            "Pct_of_Time": float(len(sub) / len(joined)),
            "Port_Ann_Return": pm["annual_return"],
            "Bench_Ann_Return": bm["annual_return"],
            "Port_Vol": pm["annual_volatility"],
            "Port_Sharpe": pm["sharpe_ratio"],
            "Port_Max_DD": pm["max_drawdown"],
            "Port_Win_Rate": pm["win_rate"],
        })
    return pd.DataFrame(rows)


def compare_static_vs_adaptive(
    portfolio_returns: pd.Series,
    defensive_returns: pd.Series,
    regime_df: pd.DataFrame,
    regime_col: str = "Regime_Rule",
    defensive_regimes: Tuple[str, ...] = ("Bear", "High-Volatility"),
    cost_bps: float = 17.0,
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
) -> Dict:
    """Compare static buy-and-hold portfolio vs causal regime-adaptive strategy.

    Uses regime observed at t-1 to decide allocation for day t (strictly zero look-ahead!).
    Deducts switch cost multiplicatively on equity (matching backtesting.py).
    """
    reg = regime_df.set_index("Date")[regime_col].shift(1).dropna()
    df = pd.concat([
        portfolio_returns.rename("Static"),
        defensive_returns.rename("Defensive"),
        reg.rename("Prev_Regime"),
    ], axis=1, sort=True).dropna()
    if df.empty:
        return {"curves": pd.DataFrame(), "metrics": pd.DataFrame()}

    is_def = df["Prev_Regime"].isin(defensive_regimes).astype(float)
    switches = is_def.diff().abs().fillna(0.0)
    cost_rate = float(cost_bps) / 10000.0

    # Adaptive: 100% Static in Bull/Sideways, 70% Defensive + 30% Static in Bear/High-Vol
    w_def = is_def * 0.70
    gross_adaptive = (1.0 - w_def) * df["Static"] + w_def * df["Defensive"]
    net_adaptive = (1.0 - switches * 0.70 * cost_rate) * (1.0 + gross_adaptive) - 1.0

    curves = pd.DataFrame({
        "Static_Portfolio": (1.0 + df["Static"]).cumprod(),
        "Defensive_Portfolio": (1.0 + df["Defensive"]).cumprod(),
        "Adaptive_Strategy": (1.0 + net_adaptive).cumprod(),
    }, index=df.index)

    sm = compute_asset_metrics(df["Static"], risk_free_rate=risk_free_rate)
    dm = compute_asset_metrics(df["Defensive"], risk_free_rate=risk_free_rate)
    am = compute_asset_metrics(net_adaptive, risk_free_rate=risk_free_rate)

    metrics = pd.DataFrame([
        {"Strategy": "Static Portfolio", "CAGR": sm["cagr"], "Volatility": sm["annual_volatility"], "Sharpe": sm["sharpe_ratio"], "Max_DD": sm["max_drawdown"], "Switches": 0},
        {"Strategy": "Defensive Portfolio", "CAGR": dm["cagr"], "Volatility": dm["annual_volatility"], "Sharpe": dm["sharpe_ratio"], "Max_DD": dm["max_drawdown"], "Switches": 0},
        {"Strategy": "Adaptive (Regime-Aware)", "CAGR": am["cagr"], "Volatility": am["annual_volatility"], "Sharpe": am["sharpe_ratio"], "Max_DD": am["max_drawdown"], "Switches": int(switches.sum())},
    ])
    return {"curves": curves, "metrics": metrics}
