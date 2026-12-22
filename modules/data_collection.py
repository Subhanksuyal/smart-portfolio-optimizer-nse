"""Data collection module for NSE NIFTY index constituents and Yahoo Finance OHLCV history.

Supports scalable universes (NIFTY 50 / 100 / 200 / 500), automatic caching,
manifest tracking, official constituent fetching, and safe fallback preserving
the last valid cached dataset whenever a live refresh fails.
"""

from __future__ import annotations

import io
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
import yfinance as yf

import config

logger = logging.getLogger(__name__)

# Minimal HTTP headers so NSE/niftyindices endpoints accept the request
_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.niftyindices.com/",
}

# Verified reference fallback list of NIFTY 50 constituents (used ONLY if live
# constituent CSV endpoints are unreachable; flagged explicitly in manifest.json).
FALLBACK_NIFTY50: List[Dict[str, str]] = [
    {"symbol": "ADANIENT", "company_name": "Adani Enterprises Ltd.", "sector": "Metals & Mining"},
    {"symbol": "ADANIPORTS", "company_name": "Adani Ports and Special Economic Zone Ltd.", "sector": "Services"},
    {"symbol": "APOLLOHOSP", "company_name": "Apollo Hospitals Enterprise Ltd.", "sector": "Healthcare"},
    {"symbol": "ASIANPAINT", "company_name": "Asian Paints Ltd.", "sector": "Consumer Durables"},
    {"symbol": "AXISBANK", "company_name": "Axis Bank Ltd.", "sector": "Financial Services"},
    {"symbol": "BAJAJ-AUTO", "company_name": "Bajaj Auto Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "BAJFINANCE", "company_name": "Bajaj Finance Ltd.", "sector": "Financial Services"},
    {"symbol": "BAJAJFINSV", "company_name": "Bajaj Finserv Ltd.", "sector": "Financial Services"},
    {"symbol": "BEL", "company_name": "Bharat Electronics Ltd.", "sector": "Capital Goods"},
    {"symbol": "BHARTIARTL", "company_name": "Bharti Airtel Ltd.", "sector": "Telecommunication"},
    {"symbol": "CIPLA", "company_name": "Cipla Ltd.", "sector": "Healthcare"},
    {"symbol": "COALINDIA", "company_name": "Coal India Ltd.", "sector": "Oil Gas & Consumable Fuels"},
    {"symbol": "DRREDDY", "company_name": "Dr. Reddy's Laboratories Ltd.", "sector": "Healthcare"},
    {"symbol": "EICHERMOT", "company_name": "Eicher Motors Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "ETERNAL", "company_name": "Eternal Ltd.", "sector": "Consumer Services"},
    {"symbol": "GRASIM", "company_name": "Grasim Industries Ltd.", "sector": "Construction Materials"},
    {"symbol": "HCLTECH", "company_name": "HCL Technologies Ltd.", "sector": "Information Technology"},
    {"symbol": "HDFCBANK", "company_name": "HDFC Bank Ltd.", "sector": "Financial Services"},
    {"symbol": "HDFCLIFE", "company_name": "HDFC Life Insurance Company Ltd.", "sector": "Financial Services"},
    {"symbol": "HEROMOTOCO", "company_name": "Hero MotoCorp Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "HINDALCO", "company_name": "Hindalco Industries Ltd.", "sector": "Metals & Mining"},
    {"symbol": "HINDUNILVR", "company_name": "Hindustan Unilever Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "ICICIBANK", "company_name": "ICICI Bank Ltd.", "sector": "Financial Services"},
    {"symbol": "ITC", "company_name": "ITC Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "INDUSINDBK", "company_name": "IndusInd Bank Ltd.", "sector": "Financial Services"},
    {"symbol": "INFY", "company_name": "Infosys Ltd.", "sector": "Information Technology"},
    {"symbol": "JSWSTEEL", "company_name": "JSW Steel Ltd.", "sector": "Metals & Mining"},
    {"symbol": "JIOFIN", "company_name": "Jio Financial Services Ltd.", "sector": "Financial Services"},
    {"symbol": "KOTAKBANK", "company_name": "Kotak Mahindra Bank Ltd.", "sector": "Financial Services"},
    {"symbol": "LT", "company_name": "Larsen & Toubro Ltd.", "sector": "Construction"},
    {"symbol": "M&M", "company_name": "Mahindra & Mahindra Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "MARUTI", "company_name": "Maruti Suzuki India Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "NTPC", "company_name": "NTPC Ltd.", "sector": "Power"},
    {"symbol": "NESTLEIND", "company_name": "Nestle India Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "ONGC", "company_name": "Oil & Natural Gas Corporation Ltd.", "sector": "Oil Gas & Consumable Fuels"},
    {"symbol": "POWERGRID", "company_name": "Power Grid Corporation of India Ltd.", "sector": "Power"},
    {"symbol": "RELIANCE", "company_name": "Reliance Industries Ltd.", "sector": "Oil Gas & Consumable Fuels"},
    {"symbol": "SBILIFE", "company_name": "SBI Life Insurance Company Ltd.", "sector": "Financial Services"},
    {"symbol": "SHRIRAMFIN", "company_name": "Shriram Finance Ltd.", "sector": "Financial Services"},
    {"symbol": "SBIN", "company_name": "State Bank of India", "sector": "Financial Services"},
    {"symbol": "SUNPHARMA", "company_name": "Sun Pharmaceutical Industries Ltd.", "sector": "Healthcare"},
    {"symbol": "TCS", "company_name": "Tata Consultancy Services Ltd.", "sector": "Information Technology"},
    {"symbol": "TATACONSUM", "company_name": "Tata Consumer Products Ltd.", "sector": "Fast Moving Consumer Goods"},
    {"symbol": "TMPV", "company_name": "Tata Motors Passenger Vehicles Ltd.", "sector": "Automobile and Auto Components"},
    {"symbol": "TATASTEEL", "company_name": "Tata Steel Ltd.", "sector": "Metals & Mining"},
    {"symbol": "TECHM", "company_name": "Tech Mahindra Ltd.", "sector": "Information Technology"},
    {"symbol": "TITAN", "company_name": "Titan Company Ltd.", "sector": "Consumer Durables"},
    {"symbol": "TRENT", "company_name": "Trent Ltd.", "sector": "Consumer Services"},
    {"symbol": "ULTRACEMCO", "company_name": "UltraTech Cement Ltd.", "sector": "Construction Materials"},
    {"symbol": "WIPRO", "company_name": "Wipro Ltd.", "sector": "Information Technology"},
]

# Ticker aliases in case NSE renamed a ticker recently and Yahoo Finance uses old/new
TICKER_FALLBACK_ALIASES = {
    "ETERNAL": ["ETERNAL.NS", "ZOMATO.NS"],
    "TMPV": ["TMPV.NS", "TATAMOTORS.NS"],
    "TATAMOTORS": ["TATAMOTORS.NS", "TMPV.NS"],
}


def fetch_official_constituents(
    universe: str = config.DEFAULT_UNIVERSE,
    timeout: int = 15,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Fetch official index constituent CSV from niftyindices / NSE archives.

    Returns (metadata_df, source_info).
    """
    if universe not in config.UNIVERSES:
        raise ValueError(f"Unsupported universe: {universe}. Choose from {list(config.UNIVERSES)}")

    u_cfg = config.UNIVERSES[universe]
    urls = [u_cfg["constituent_url"], u_cfg["nse_archive_url"]]
    today_iso = datetime.now(timezone.utc).date().isoformat()

    last_err = None
    for url in urls:
        try:
            resp = requests.get(url, headers=_HTTP_HEADERS, timeout=timeout)
            resp.raise_for_status()
            text = resp.text.strip()
            if "Symbol" not in text or len(text) < 200:
                raise ValueError(f"Unexpected CSV payload from {url}")
            raw_df = pd.read_csv(io.StringIO(text))
            raw_df.columns = [c.strip() for c in raw_df.columns]

            # Standardise columns
            meta = pd.DataFrame({
                "symbol": raw_df["Symbol"].astype(str).str.strip().str.upper(),
                "company_name": raw_df["Company Name"].astype(str).str.strip(),
                "sector": raw_df["Industry"].astype(str).str.strip() if "Industry" in raw_df.columns else "Diversified",
                "series": raw_df["Series"].astype(str).str.strip() if "Series" in raw_df.columns else "EQ",
                "isin": raw_df["ISIN Code"].astype(str).str.strip() if "ISIN Code" in raw_df.columns else "",
            })
            meta = meta[meta["symbol"] != ""].drop_duplicates(subset=["symbol"]).reset_index(drop=True)
            meta["yf_ticker"] = meta["symbol"] + ".NS"
            meta["universe"] = universe
            meta["effective_date"] = today_iso
            meta["constituent_source"] = url

            source_info = {
                "source_type": "official_live",
                "source_url": url,
                "effective_date": today_iso,
                "count": str(len(meta)),
            }
            return meta, source_info
        except Exception as exc:
            last_err = exc
            logger.warning("Failed fetching constituent list from %s: %s", url, exc)

    # Fallback ONLY for NIFTY 50 if live endpoints are blocked
    if universe == "NIFTY 50":
        meta = pd.DataFrame(FALLBACK_NIFTY50)
        meta["series"] = "EQ"
        meta["isin"] = ""
        meta["yf_ticker"] = meta["symbol"] + ".NS"
        meta["universe"] = universe
        meta["effective_date"] = today_iso
        meta["constituent_source"] = "embedded_reference_fallback"
        source_info = {
            "source_type": "embedded_reference_fallback",
            "source_url": f"Fallback used because live NSE/niftyindices failed ({last_err})",
            "effective_date": today_iso,
            "count": str(len(meta)),
        }
        return meta, source_info

    raise RuntimeError(f"Could not fetch official constituents for {universe}: {last_err}")


def _extract_ticker_df(raw_ticker_df: pd.DataFrame, symbol: str, company_name: str, sector: str) -> pd.DataFrame:
    """Normalize a single-ticker Yahoo Finance OHLCV DataFrame."""
    if raw_ticker_df is None or raw_ticker_df.empty:
        return pd.DataFrame()

    df = raw_ticker_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df = df.rename(columns={
        date_col: "Date",
        "Open": "Open",
        "High": "High",
        "Low": "Low",
        "Close": "Close",
        "Adj Close": "Adj Close",
        "Volume": "Volume",
        "Dividends": "Dividends",
        "Stock Splits": "Stock Splits",
    })

    # When auto_adjust=False, Yahoo provides Close and Adj Close. Fallback gracefully.
    if "Adj Close" not in df.columns and "Close" in df.columns:
        df["Adj Close"] = df["Close"]
    if "Dividends" not in df.columns:
        df["Dividends"] = 0.0
    if "Stock Splits" not in df.columns:
        df["Stock Splits"] = 0.0

    required = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]
    for col in required:
        if col not in df.columns:
            df[col] = 0.0 if col in ("Volume", "Dividends", "Stock Splits") else float("nan")

    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
    df["Symbol"] = symbol
    df["Company"] = company_name
    df["Sector"] = sector

    # Drop completely empty price rows
    df = df.dropna(subset=["Close", "Adj Close"], how="all")
    out_cols = [
        "Date", "Symbol", "Company", "Sector",
        "Open", "High", "Low", "Close", "Adj Close",
        "Volume", "Dividends", "Stock Splits",
    ]
    return df[out_cols].sort_values("Date").reset_index(drop=True)


def download_single_stock(
    symbol: str,
    company_name: str,
    sector: str,
    start_date: str,
    end_date: str,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """Download OHLCV + Dividends + Splits for one NSE symbol from Yahoo Finance."""
    candidates = TICKER_FALLBACK_ALIASES.get(symbol, [f"{symbol}.NS"])
    for yf_sym in candidates:
        try:
            ticker = yf.Ticker(yf_sym)
            hist = ticker.history(
                start=start_date,
                end=end_date,
                interval="1d",
                auto_adjust=False,
                actions=True,
                repair=False,
            )
            norm = _extract_ticker_df(hist, symbol, company_name, sector)
            if not norm.empty and len(norm) >= 20:
                return norm, yf_sym
        except Exception as exc:
            logger.debug("Yahoo download failed for %s (%s): %s", symbol, yf_sym, exc)
    return pd.DataFrame(), None


def download_benchmark(
    universe: str = config.DEFAULT_UNIVERSE,
    start_date: str = "",
    end_date: str = "",
) -> Tuple[pd.DataFrame, str]:
    """Download benchmark daily OHLCV history (e.g. ^NSEI for NIFTY 50)."""
    candidates = config.UNIVERSES.get(universe, {}).get("benchmark_candidates", ["^NSEI"])
    for b_sym in candidates:
        try:
            hist = yf.Ticker(b_sym).history(
                start=start_date,
                end=end_date,
                interval="1d",
                auto_adjust=False,
                actions=True,
            )
            norm = _extract_ticker_df(hist, b_sym, f"{universe} Benchmark", "Index")
            if not norm.empty and len(norm) >= 20:
                return norm, b_sym
        except Exception as exc:
            logger.warning("Failed downloading benchmark %s: %s", b_sym, exc)
    raise RuntimeError(f"Could not download benchmark data for {universe} ({candidates}).")


def refresh_dataset(
    universe: str = config.DEFAULT_UNIVERSE,
    years: int = config.HISTORY_YEARS,
    include_extra_assets: bool = True,
    progress_callback=None,
) -> Dict:
    """Download and persist fresh stock, benchmark, metadata CSVs and manifest.json.

    Automatically includes Gold/Silver ETFs, Debt/G-Sec ETFs, Index/Global ETFs,
    and popular extended NSE equities when include_extra_assets=True.
    If download fails completely, existing valid cached files are NOT overwritten.
    """
    end_dt = datetime.now(timezone.utc).date() + timedelta(days=1)
    start_dt = end_dt - timedelta(days=int(years * 365.25) + 15)
    start_str = start_dt.isoformat()
    end_str = end_dt.isoformat()

    if progress_callback:
        progress_callback(0.02, f"Fetching official {universe} constituent list...")

    meta_df, constituent_source = fetch_official_constituents(universe)
    meta_df["asset_class"] = f"{universe} Equity"
    core_count = len(meta_df)

    if include_extra_assets and getattr(config, "EXTRA_ASSETS", None):
        existing_syms = set(meta_df["symbol"].str.upper().tolist())
        extra_rows = []
        today_iso = constituent_source.get("effective_date", datetime.now(timezone.utc).date().isoformat())
        for item in config.EXTRA_ASSETS:
            sym = item["symbol"].strip().upper()
            if sym in existing_syms:
                continue
            existing_syms.add(sym)
            extra_rows.append({
                "symbol": sym,
                "company_name": item["company_name"],
                "sector": item["sector"],
                "series": "EQ",
                "isin": "",
                "yf_ticker": f"{sym}.NS",
                "universe": "Extended Universe",
                "effective_date": today_iso,
                "constituent_source": "extended_multi_asset_catalog",
                "asset_class": item["asset_class"],
            })
        if extra_rows:
            meta_df = pd.concat([meta_df, pd.DataFrame(extra_rows)], ignore_index=True)

    total = len(meta_df)

    # Try batch download first for speed, then fill any missing/short symbols individually
    if progress_callback:
        progress_callback(0.08, f"Downloading {years}-year daily history for {total} assets via Yahoo Finance...")

    yf_tickers = [TICKER_FALLBACK_ALIASES.get(s, [f"{s}.NS"])[0] for s in meta_df["symbol"].tolist()]
    batch_raw = None
    try:
        batch_raw = yf.download(
            tickers=yf_tickers,
            start=start_str,
            end=end_str,
            interval="1d",
            auto_adjust=False,
            actions=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
    except Exception as exc:
        logger.warning("Batch yfinance download encountered error: %s. Falling back to per-symbol.", exc)

    stock_frames: List[pd.DataFrame] = []
    used_yf_map: Dict[str, str] = {}
    failed_symbols: List[str] = []

    for idx, row in meta_df.iterrows():
        sym = row["symbol"]
        comp = row["company_name"]
        sect = row["sector"]
        primary_yf = TICKER_FALLBACK_ALIASES.get(sym, [f"{sym}.NS"])[0]

        df_sym = pd.DataFrame()
        used_ticker = None

        if batch_raw is not None and not batch_raw.empty and isinstance(batch_raw.columns, pd.MultiIndex):
            level0 = set(batch_raw.columns.get_level_values(0))
            if primary_yf in level0:
                df_sym = _extract_ticker_df(batch_raw[primary_yf], sym, comp, sect)
                if not df_sym.empty and len(df_sym) >= 20:
                    used_ticker = primary_yf

        if df_sym.empty or len(df_sym) < 20:
            df_sym, used_ticker = download_single_stock(sym, comp, sect, start_str, end_str)

        if not df_sym.empty and len(df_sym) >= 20:
            stock_frames.append(df_sym)
            used_yf_map[sym] = used_ticker or primary_yf
        else:
            failed_symbols.append(sym)

        if progress_callback:
            frac = 0.15 + 0.72 * ((idx + 1) / max(total, 1))
            progress_callback(frac, f"Processed {sym} ({idx + 1}/{total})")

    if len(stock_frames) < max(10, int(0.5 * core_count)):
        raise RuntimeError(
            f"Too few assets downloaded ({len(stock_frames)}/{total}). "
            f"Preserving existing cached dataset. Failed: {failed_symbols[:10]}"
        )

    if progress_callback:
        progress_callback(0.90, f"Downloading {universe} benchmark index...")

    bench_df, bench_symbol = download_benchmark(universe, start_str, end_str)

    all_stocks_df = pd.concat(stock_frames, ignore_index=True)
    all_stocks_df = all_stocks_df.sort_values(["Symbol", "Date"]).drop_duplicates(
        subset=["Date", "Symbol"], keep="last"
    ).reset_index(drop=True)

    # Update metadata with actual download status
    meta_df["yf_ticker"] = meta_df["symbol"].map(lambda s: used_yf_map.get(s, f"{s}.NS"))
    meta_df["has_data"] = meta_df["symbol"].isin(set(used_yf_map.keys()))
    counts = all_stocks_df.groupby("Symbol")["Date"].agg(["count", "min", "max"]).reset_index()
    counts.columns = ["symbol", "row_count", "first_date", "last_date"]
    counts["first_date"] = pd.to_datetime(counts["first_date"]).dt.strftime("%Y-%m-%d")
    counts["last_date"] = pd.to_datetime(counts["last_date"]).dt.strftime("%Y-%m-%d")
    meta_df = meta_df.merge(counts, on="symbol", how="left")

    # Atomically write via temp files so a partial write never corrupts cache
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write_csv(all_stocks_df, config.STOCK_DATA_PATH)
    _atomic_write_csv(bench_df, config.BENCHMARK_DATA_PATH)
    _atomic_write_csv(meta_df, config.METADATA_PATH)

    asset_counts = meta_df[meta_df["has_data"]]["asset_class"].value_counts().to_dict()
    manifest = {
        "universe": f"{universe} + Multi-Asset Extended" if include_extra_assets else universe,
        "core_index": universe,
        "core_constituents": int(core_count),
        "asset_class_counts": {str(k): int(v) for k, v in asset_counts.items()},
        "constituent_source": constituent_source,
        "price_data_source": "Yahoo Finance (yfinance)",
        "benchmark_symbol": bench_symbol,
        "benchmark_type": "Price Return Index (^NSEI) — TRI not directly available on Yahoo Finance",
        "benchmark_note": config.UNIVERSES[universe]["tri_note"],
        "currency": config.CURRENCY_CODE,
        "frequency": "1d",
        "history_years": years,
        "requested_start_date": start_str,
        "requested_end_date": end_str,
        "actual_min_date": pd.to_datetime(all_stocks_df["Date"]).min().strftime("%Y-%m-%d"),
        "actual_max_date": pd.to_datetime(all_stocks_df["Date"]).max().strftime("%Y-%m-%d"),
        "benchmark_min_date": pd.to_datetime(bench_df["Date"]).min().strftime("%Y-%m-%d"),
        "benchmark_max_date": pd.to_datetime(bench_df["Date"]).max().strftime("%Y-%m-%d"),
        "total_constituents": int(total),
        "downloaded_stocks": int(len(stock_frames)),
        "failed_symbols": failed_symbols,
        "total_stock_rows": int(len(all_stocks_df)),
        "total_benchmark_rows": int(len(bench_df)),
        "last_updated_utc": datetime.now(timezone.utc).isoformat(),
        "effective_date": constituent_source.get("effective_date", ""),
        "survivorship_bias_note": (
            "Backtests use the current index constituent list as of the effective date. "
            "Historical point-in-time index additions/deletions are not available from free "
            "sources, so survivorship bias may modestly overstate historical index-level returns."
        ),
    }

    tmp_manifest = config.MANIFEST_PATH.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_manifest.replace(config.MANIFEST_PATH)

    if progress_callback:
        progress_callback(1.0, f"Dataset ready: {len(stock_frames)}/{total} assets saved.")

    return manifest


def fetch_live_ticker_data(
    raw_symbol: str,
    years: int = config.HISTORY_YEARS,
) -> Tuple[pd.DataFrame, Dict]:
    """Fetch ANY stock or ETF live on demand via Yahoo Finance.

    Tries `<SYM>.NS` (NSE India), `<SYM>.BO` (BSE India), and raw `<SYM>`
    (for global symbols/commodities such as `AAPL`, `GC=F`, `^BSESN`).
    Returns (normalized_df, metadata_dict).
    """
    cleaned = raw_symbol.strip().upper()
    if not cleaned:
        return pd.DataFrame(), {"error": "Please enter a valid stock or ETF symbol."}

    end_dt = datetime.now(timezone.utc).date() + timedelta(days=1)
    start_dt = end_dt - timedelta(days=int(years * 365.25) + 15)
    start_str, end_str = start_dt.isoformat(), end_dt.isoformat()

    if "." in cleaned or cleaned.startswith("^") or "=" in cleaned:
        candidates = [cleaned]
    else:
        candidates = TICKER_FALLBACK_ALIASES.get(cleaned, []) + [f"{cleaned}.NS", f"{cleaned}.BO", cleaned]
        # Deduplicate preserving order
        seen = set()
        candidates = [c for c in candidates if not (c in seen or seen.add(c))]

    for yf_sym in candidates:
        try:
            ticker = yf.Ticker(yf_sym)
            hist = ticker.history(
                start=start_str,
                end=end_str,
                interval="1d",
                auto_adjust=False,
                actions=True,
                repair=False,
            )
            if hist is None or hist.empty or len(hist) < 10:
                continue

            info = {}
            try:
                info = ticker.info or {}
            except Exception:
                info = {}

            display_sym = cleaned.replace(".NS", "").replace(".BO", "")
            comp_name = info.get("longName") or info.get("shortName") or display_sym
            sector = info.get("sector") or ("ETF / Commodity" if info.get("quoteType") == "ETF" else "Custom / Live Lookup")
            currency = info.get("currency") or ("INR" if yf_sym.endswith((".NS", ".BO")) else "USD")
            quote_type = info.get("quoteType") or "EQUITY"
            if "GOLD" in comp_name.upper() or "SILVER" in comp_name.upper() or yf_sym in ("GC=F", "SI=F"):
                asset_class = "Gold & Silver"
            elif quote_type == "ETF":
                asset_class = "Index / Global ETF"
            else:
                asset_class = "Custom Lookup"

            norm = _extract_ticker_df(hist, display_sym, comp_name, sector)
            if not norm.empty:
                return norm, {
                    "symbol": display_sym,
                    "yf_ticker": yf_sym,
                    "company_name": comp_name,
                    "sector": sector,
                    "asset_class": asset_class,
                    "currency": currency,
                    "quote_type": quote_type,
                    "rows": int(len(norm)),
                    "first_date": norm["Date"].min().strftime("%Y-%m-%d"),
                    "last_date": norm["Date"].max().strftime("%Y-%m-%d"),
                }
        except Exception as exc:
            logger.debug("Live lookup failed for %s (%s): %s", cleaned, yf_sym, exc)

    return pd.DataFrame(), {"error": f"No sufficient price history found on Yahoo Finance for '{cleaned}'."}


def append_asset_to_cache(asset_df: pd.DataFrame, meta_info: Dict) -> bool:
    """Persist a live-looked-up asset into the cached CSVs and manifest atomically."""
    if asset_df is None or asset_df.empty or not meta_info.get("symbol"):
        return False

    stocks, bench, meta, manifest = load_cached_data()
    sym = str(meta_info["symbol"]).upper()

    # Validate & clean live-fetched rows before persisting into cache
    from modules.preprocessing import validate_and_clean_stocks
    cleaned_asset, _ = validate_and_clean_stocks(asset_df)
    if cleaned_asset.empty:
        return False

    # Replace any existing rows for that symbol
    stocks = stocks[stocks["Symbol"] != sym]
    stocks = pd.concat([stocks, cleaned_asset], ignore_index=True)
    stocks = stocks.sort_values(["Symbol", "Date"]).drop_duplicates(subset=["Date", "Symbol"], keep="last").reset_index(drop=True)

    if "asset_class" not in meta.columns:
        meta["asset_class"] = "NIFTY 50 Equity"

    meta = meta[meta["symbol"] != sym]
    new_row = pd.DataFrame([{
        "symbol": sym,
        "company_name": meta_info.get("company_name", sym),
        "sector": meta_info.get("sector", "Custom Lookup"),
        "series": "EQ",
        "isin": "",
        "yf_ticker": meta_info.get("yf_ticker", f"{sym}.NS"),
        "universe": "Custom Added",
        "effective_date": datetime.now(timezone.utc).date().isoformat(),
        "constituent_source": "user_live_lookup",
        "asset_class": meta_info.get("asset_class", "Custom Lookup"),
        "has_data": True,
        "row_count": int(len(cleaned_asset)),
        "first_date": pd.to_datetime(cleaned_asset["Date"]).min().strftime("%Y-%m-%d"),
        "last_date": pd.to_datetime(cleaned_asset["Date"]).max().strftime("%Y-%m-%d"),
    }])
    meta = pd.concat([meta, new_row], ignore_index=True)

    _atomic_write_csv(stocks, config.STOCK_DATA_PATH)
    _atomic_write_csv(meta, config.METADATA_PATH)

    manifest["downloaded_stocks"] = int(stocks["Symbol"].nunique())
    manifest["total_constituents"] = int(len(meta))
    manifest["total_stock_rows"] = int(len(stocks))
    manifest["actual_min_date"] = pd.to_datetime(stocks["Date"]).min().strftime("%Y-%m-%d")
    manifest["actual_max_date"] = pd.to_datetime(stocks["Date"]).max().strftime("%Y-%m-%d")
    manifest["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["asset_class_counts"] = {str(k): int(v) for k, v in meta[meta["has_data"]]["asset_class"].value_counts().to_dict().items()}
    tmp_manifest = config.MANIFEST_PATH.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_manifest.replace(config.MANIFEST_PATH)
    return True


def _atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    tmp_path = target_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(target_path)


def has_cached_dataset() -> bool:
    return (
        config.STOCK_DATA_PATH.exists()
        and config.BENCHMARK_DATA_PATH.exists()
        and config.METADATA_PATH.exists()
        and config.MANIFEST_PATH.exists()
    )


def is_cache_stale(ttl_hours: int = config.DATA_CACHE_TTL_HOURS) -> bool:
    manifest = load_manifest()
    if not manifest or "last_updated_utc" not in manifest:
        return True
    try:
        updated = datetime.fromisoformat(manifest["last_updated_utc"].replace("Z", "+00:00"))
        age = datetime.now(timezone.utc) - updated
        return age > timedelta(hours=ttl_hours)
    except Exception:
        return True


def load_manifest() -> Dict:
    if not config.MANIFEST_PATH.exists():
        return {}
    try:
        return json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_cached_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Load cached stock data, benchmark data, metadata, and manifest."""
    if not has_cached_dataset():
        raise FileNotFoundError("Cached dataset not found. Run refresh_dataset() first.")

    stocks = pd.read_csv(config.STOCK_DATA_PATH, parse_dates=["Date"])
    bench = pd.read_csv(config.BENCHMARK_DATA_PATH, parse_dates=["Date"])
    meta = pd.read_csv(config.METADATA_PATH)
    manifest = load_manifest()
    return stocks, bench, meta, manifest
