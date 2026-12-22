"""Data validation, cleaning, missing-value handling, duplicate detection, and return matrices."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config


def validate_and_clean_stocks(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Validate and clean raw long-format stock OHLCV dataset.

    Returns (cleaned_df, quality_report).
    """
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(), {"valid": False, "reason": "Empty DataFrame"}

    df = raw_df.copy()
    initial_rows = len(df)

    # Normalise column types
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()

    num_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = 0.0 if c in ("Volume", "Dividends", "Stock Splits") else np.nan

    # Detect and drop duplicates
    dup_count = int(df.duplicated(subset=["Date", "Symbol"]).sum())
    df = df.sort_values(["Symbol", "Date"]).drop_duplicates(subset=["Date", "Symbol"], keep="last")

    # Remove non-positive or corrupted prices
    invalid_price_mask = (
        df["Adj Close"].isna()
        | (df["Adj Close"] <= 0)
        | df["Close"].isna()
        | (df["Close"] <= 0)
    )
    invalid_price_rows = int(invalid_price_mask.sum())
    # Keep row if Close is valid even if Adj Close missing (fill Adj Close with Close)
    fill_adj_mask = df["Adj Close"].isna() & df["Close"].notna() & (df["Close"] > 0)
    adj_filled_count = int(fill_adj_mask.sum())
    df.loc[fill_adj_mask, "Adj Close"] = df.loc[fill_adj_mask, "Close"]

    df = df[df["Adj Close"].notna() & (df["Adj Close"] > 0) & df["Close"].notna() & (df["Close"] > 0)].copy()

    # Fill missing Open/High/Low with Close conservatively
    ohlc_missing = 0
    for col in ("Open", "High", "Low"):
        m = df[col].isna() | (df[col] <= 0)
        ohlc_missing += int(m.sum())
        df.loc[m, col] = df.loc[m, "Close"]

    # Fill missing Volume / actions with 0
    for col in ("Volume", "Dividends", "Stock Splits"):
        df[col] = df[col].fillna(0.0).clip(lower=0.0)

    # Check extreme single-day jumps (> 60% up or down) as data warnings
    df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)
    df["_ret_check"] = df.groupby("Symbol")["Adj Close"].pct_change()
    extreme_moves = df[df["_ret_check"].abs() > 0.60][["Date", "Symbol", "_ret_check"]]
    extreme_warnings = [
        {"date": r["Date"].strftime("%Y-%m-%d"), "symbol": r["Symbol"], "pct_change": float(r["_ret_check"])}
        for r in extreme_moves.head(15).to_dict(orient="records")
    ]
    df = df.drop(columns=["_ret_check"])

    missing_summary = df.groupby("Symbol").agg(
        rows=("Date", "count"),
        first_date=("Date", "min"),
        last_date=("Date", "max"),
    )
    short_history = missing_summary[missing_summary["rows"] < 252].index.tolist()

    report = {
        "valid": len(df) > 0,
        "initial_rows": int(initial_rows),
        "cleaned_rows": int(len(df)),
        "duplicates_removed": dup_count,
        "invalid_price_rows_removed": int(initial_rows - dup_count - len(df)),
        "adj_close_filled_from_close": adj_filled_count,
        "ohlc_cells_imputed": ohlc_missing,
        "unique_symbols": int(df["Symbol"].nunique()),
        "date_min": df["Date"].min().strftime("%Y-%m-%d") if not df.empty else None,
        "date_max": df["Date"].max().strftime("%Y-%m-%d") if not df.empty else None,
        "short_history_symbols": short_history,
        "extreme_move_warnings": extreme_warnings,
    }
    return df, report


def validate_and_clean_benchmark(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean benchmark OHLCV DataFrame."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    df = raw_df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
    for c in ("Open", "High", "Low", "Close", "Adj Close", "Volume"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]
    df["Adj Close"] = df["Adj Close"].fillna(df["Close"])
    df = df.dropna(subset=["Adj Close"])
    df = df[df["Adj Close"] > 0]
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
    return df


def build_price_matrix(
    stocks_df: pd.DataFrame,
    price_col: str = "Adj Close",
    symbols: Optional[List[str]] = None,
    max_ffill_days: int = 5,
) -> pd.DataFrame:
    """Pivot long stock data into a wide Date x Symbol adjusted-close matrix.

    Applies limited forward-fill (<= max_ffill_days) for minor exchange holidays
    while avoiding fabricating long missing histories (e.g. pre-IPO dates).
    """
    df = stocks_df
    if symbols:
        df = df[df["Symbol"].isin(symbols)]
    if df.empty:
        return pd.DataFrame()

    matrix = df.pivot_table(index="Date", columns="Symbol", values=price_col, aggfunc="last")
    matrix = matrix.sort_index()
    matrix.index = pd.to_datetime(matrix.index)
    if max_ffill_days > 0:
        matrix = matrix.ffill(limit=max_ffill_days)
    return matrix


def compute_returns(
    price_matrix: pd.DataFrame,
    log_returns: bool = False,
) -> pd.DataFrame:
    """Compute daily simple or log returns from adjusted close price matrix."""
    if price_matrix is None or price_matrix.empty:
        return pd.DataFrame()
    if log_returns:
        rets = np.log(price_matrix / price_matrix.shift(1))
    else:
        rets = price_matrix.pct_change()
    rets = rets.replace([np.inf, -np.inf], np.nan)
    return rets.dropna(how="all")


def compute_benchmark_returns(bench_df: pd.DataFrame, price_col: str = "Adj Close") -> pd.Series:
    """Compute daily simple returns for the benchmark index."""
    if bench_df is None or bench_df.empty:
        return pd.Series(dtype=float)
    s = bench_df.set_index("Date")[price_col].sort_index()
    s.index = pd.to_datetime(s.index)
    return s.pct_change().replace([np.inf, -np.inf], np.nan).dropna()


def filter_by_period(
    df_or_series: pd.DataFrame | pd.Series,
    period_label: str = "5Y",
) -> pd.DataFrame | pd.Series:
    """Slice a DatetimeIndex DataFrame/Series to the trailing period label."""
    if df_or_series is None or len(df_or_series) == 0:
        return df_or_series
    if period_label not in config.PERIOD_MAP:
        return df_or_series
    days = config.PERIOD_MAP[period_label]
    max_dt = pd.to_datetime(df_or_series.index.max())
    cutoff = max_dt - pd.Timedelta(days=days)
    return df_or_series.loc[df_or_series.index >= cutoff]


def filter_long_by_period(stocks_df: pd.DataFrame, period_label: str = "5Y") -> pd.DataFrame:
    """Slice a long-format stock DataFrame to the trailing period label."""
    if stocks_df is None or stocks_df.empty or period_label not in config.PERIOD_MAP:
        return stocks_df
    days = config.PERIOD_MAP[period_label]
    max_dt = pd.to_datetime(stocks_df["Date"].max())
    cutoff = max_dt - pd.Timedelta(days=days)
    return stocks_df[stocks_df["Date"] >= cutoff].copy()


def align_returns_for_optimization(
    price_matrix: pd.DataFrame,
    symbols: List[str],
    min_history_days: int = 60,
    lookback_years: Optional[float] = None,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Align return matrix strictly to overlapping dates for selected symbols.

    Returns (aligned_returns_df, kept_symbols, dropped_symbols).
    """
    available = [s for s in symbols if s in price_matrix.columns]
    missing = [s for s in symbols if s not in price_matrix.columns]
    if not available:
        return pd.DataFrame(), [], symbols

    sub = price_matrix[available].copy()
    if lookback_years is not None and lookback_years > 0:
        max_dt = sub.index.max()
        cutoff = max_dt - pd.Timedelta(days=int(lookback_years * 365.25))
        sub = sub.loc[sub.index >= cutoff]

    rets = compute_returns(sub, log_returns=False)
    # Drop symbols that have insufficient non-null observations in window
    counts = rets.notna().sum()
    kept = [s for s in available if counts.get(s, 0) >= min_history_days]
    dropped = missing + [s for s in available if s not in kept]

    if not kept:
        return pd.DataFrame(), [], dropped

    aligned = rets[kept].dropna(how="any")
    if len(aligned) < min_history_days:
        # Try dropping the shortest-history stock(s) only when caller has >= 3 stocks? No, preserve honesty.
        # Return whatever aligned rows exist so caller reports clearly if insufficient.
        return aligned, kept, dropped

    return aligned, kept, dropped
