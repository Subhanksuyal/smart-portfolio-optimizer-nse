"""Central configuration for Smart Portfolio Optimizer & Trend Visualizer."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATABASE_DIR = BASE_DIR / "database"
REPORTS_DIR = BASE_DIR / "reports"

STOCK_DATA_PATH = DATA_DIR / "stock_data.csv"
BENCHMARK_DATA_PATH = DATA_DIR / "benchmark_data.csv"
METADATA_PATH = DATA_DIR / "stock_metadata.csv"
MANIFEST_PATH = DATA_DIR / "manifest.json"
DB_PATH = DATABASE_DIR / "portfolio_optimizer.db"

# Ensure runtime directories exist
for _d in (DATA_DIR, DATABASE_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

APP_NAME = "Smart Portfolio Optimizer & Trend Visualizer"
APP_SHORT_NAME = "SmartPortfolio"
APP_VERSION = "1.0.0"

# Market defaults (India / NSE)
CURRENCY_SYMBOL = "₹"
CURRENCY_CODE = "INR"
TRADING_DAYS_PER_YEAR = 252
DEFAULT_RISK_FREE_RATE = 0.068  # Approx. Indian 10Y G-Sec yield (annualised, configurable)
DEFAULT_INFLATION_RATE = 0.055  # Approx. Indian CPI inflation (configurable)
HISTORY_YEARS = 5

# Supported universes (scalable architecture)
UNIVERSES = {
    "NIFTY 50": {
        "constituent_url": "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
        "nse_archive_url": "https://archives.nseindia.com/content/indices/ind_nifty50list.csv",
        "benchmark_candidates": ["^NSEI"],
        "tri_note": (
            "Yahoo Finance provides the NIFTY 50 Price Return Index (^NSEI), "
            "not the NIFTY 50 Total Return Index (TRI). Price Return excludes "
            "reinvested dividends, whereas adjusted stock close prices include "
            "dividend adjustments. Comparisons against ^NSEI should account for "
            "this ~1.2%-1.5% annual dividend-yield gap."
        ),
        "expected_count": 50,
    },
    "NIFTY 100": {
        "constituent_url": "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv",
        "nse_archive_url": "https://archives.nseindia.com/content/indices/ind_nifty100list.csv",
        "benchmark_candidates": ["^CNX100", "^NSEI"],
        "tri_note": "Price Return Index benchmark via Yahoo Finance (^CNX100).",
        "expected_count": 100,
    },
    "NIFTY 200": {
        "constituent_url": "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
        "nse_archive_url": "https://archives.nseindia.com/content/indices/ind_nifty200list.csv",
        "benchmark_candidates": ["^CNX200", "^NSEI"],
        "tri_note": "Price Return Index benchmark via Yahoo Finance (^CNX200).",
        "expected_count": 200,
    },
    "NIFTY 500": {
        "constituent_url": "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
        "nse_archive_url": "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
        "benchmark_candidates": ["^CRSLDX", "^NSEI"],
        "tri_note": "Price Return Index benchmark via Yahoo Finance (^CRSLDX).",
        "expected_count": 500,
    },
}

DEFAULT_UNIVERSE = "NIFTY 50"
DEFAULT_BENCHMARK_SYMBOL = "^NSEI"

# Extended multi-asset INR-denominated NSE catalog (Gold, Silver, Debt/Bond, ETFs & popular stocks)
# Automatically merged & deduplicated alongside official NIFTY 50 constituents.
EXTRA_ASSETS = [
    # --- Gold & Precious Metals (NSE ETFs, INR) ---
    {"symbol": "GOLDBEES", "company_name": "Nippon India ETF Gold BeES", "sector": "Gold & Precious Metals", "asset_class": "Gold & Silver"},
    {"symbol": "HDFCGOLD", "company_name": "HDFC Gold Exchange Traded Fund", "sector": "Gold & Precious Metals", "asset_class": "Gold & Silver"},
    {"symbol": "SETFGOLD", "company_name": "SBI Gold ETF", "sector": "Gold & Precious Metals", "asset_class": "Gold & Silver"},
    {"symbol": "SILVERBEES", "company_name": "Nippon India Silver ETF", "sector": "Gold & Precious Metals", "asset_class": "Gold & Silver"},

    # --- Debt / G-Sec / Liquid ETFs ---
    {"symbol": "GILT5YBEES", "company_name": "Nippon India ETF Nifty 5 yr Benchmark G-Sec", "sector": "Debt & Government Bonds", "asset_class": "Bond / Debt ETF"},
    {"symbol": "LIQUIDBEES", "company_name": "Nippon India ETF Nifty 1D Rate Liquid BeES", "sector": "Debt & Government Bonds", "asset_class": "Bond / Debt ETF"},

    # --- Broad Index, Sector & Global ETFs (NSE, INR) ---
    {"symbol": "NIFTYBEES", "company_name": "Nippon India ETF Nifty 50 BeES", "sector": "Index & Global ETFs", "asset_class": "Index / Global ETF"},
    {"symbol": "JUNIORBEES", "company_name": "Nippon India ETF Nifty Next 50 Junior BeES", "sector": "Index & Global ETFs", "asset_class": "Index / Global ETF"},
    {"symbol": "BANKBEES", "company_name": "Nippon India ETF Bank BeES", "sector": "Index & Global ETFs", "asset_class": "Index / Global ETF"},
    {"symbol": "ITBEES", "company_name": "Nippon India ETF Nifty IT", "sector": "Index & Global ETFs", "asset_class": "Index / Global ETF"},
    {"symbol": "PHARMABEES", "company_name": "Nippon India ETF Nifty Pharma", "sector": "Index & Global ETFs", "asset_class": "Index / Global ETF"},
    {"symbol": "MON100", "company_name": "Motilal Oswal Nasdaq 100 ETF", "sector": "Index & Global ETFs", "asset_class": "Index / Global ETF"},

    # --- Popular Extended Indian Equities (NIFTY Next 50 / Large & Mid-Cap) ---
    {"symbol": "WIPRO", "company_name": "Wipro Ltd.", "sector": "Information Technology", "asset_class": "Extended Equity"},
    {"symbol": "LTIM", "company_name": "LTIMindtree Ltd.", "sector": "Information Technology", "asset_class": "Extended Equity"},
    {"symbol": "TATAELXSI", "company_name": "Tata Elxsi Ltd.", "sector": "Information Technology", "asset_class": "Extended Equity"},
    {"symbol": "BRITANNIA", "company_name": "Britannia Industries Ltd.", "sector": "Fast Moving Consumer Goods", "asset_class": "Extended Equity"},
    {"symbol": "DABUR", "company_name": "Dabur India Ltd.", "sector": "Fast Moving Consumer Goods", "asset_class": "Extended Equity"},
    {"symbol": "GODREJCP", "company_name": "Godrej Consumer Products Ltd.", "sector": "Fast Moving Consumer Goods", "asset_class": "Extended Equity"},
    {"symbol": "MARICO", "company_name": "Marico Ltd.", "sector": "Fast Moving Consumer Goods", "asset_class": "Extended Equity"},
    {"symbol": "VBL", "company_name": "Varun Beverages Ltd.", "sector": "Fast Moving Consumer Goods", "asset_class": "Extended Equity"},
    {"symbol": "DMART", "company_name": "Avenue Supermarts Ltd.", "sector": "Consumer Services", "asset_class": "Extended Equity"},
    {"symbol": "IRCTC", "company_name": "Indian Railway Catering & Tourism Corp. Ltd.", "sector": "Consumer Services", "asset_class": "Extended Equity"},
    {"symbol": "INDHOTEL", "company_name": "The Indian Hotels Company Ltd.", "sector": "Consumer Services", "asset_class": "Extended Equity"},
    {"symbol": "HAL", "company_name": "Hindustan Aeronautics Ltd.", "sector": "Capital Goods", "asset_class": "Extended Equity"},
    {"symbol": "SIEMENS", "company_name": "Siemens Ltd.", "sector": "Capital Goods", "asset_class": "Extended Equity"},
    {"symbol": "ABB", "company_name": "ABB India Ltd.", "sector": "Capital Goods", "asset_class": "Extended Equity"},
    {"symbol": "POLYCAB", "company_name": "Polycab India Ltd.", "sector": "Capital Goods", "asset_class": "Extended Equity"},
    {"symbol": "MAZDOCK", "company_name": "Mazagon Dock Shipbuilders Ltd.", "sector": "Capital Goods", "asset_class": "Extended Equity"},
    {"symbol": "HAVELLS", "company_name": "Havells India Ltd.", "sector": "Consumer Durables", "asset_class": "Extended Equity"},
    {"symbol": "DIXON", "company_name": "Dixon Technologies (India) Ltd.", "sector": "Consumer Durables", "asset_class": "Extended Equity"},
    {"symbol": "PIDILITIND", "company_name": "Pidilite Industries Ltd.", "sector": "Chemicals", "asset_class": "Extended Equity"},
    {"symbol": "TATAPOWER", "company_name": "Tata Power Company Ltd.", "sector": "Power", "asset_class": "Extended Equity"},
    {"symbol": "TVSMOTOR", "company_name": "TVS Motor Company Ltd.", "sector": "Automobile and Auto Components", "asset_class": "Extended Equity"},
    {"symbol": "HEROMOTOCO", "company_name": "Hero MotoCorp Ltd.", "sector": "Automobile and Auto Components", "asset_class": "Extended Equity"},
    {"symbol": "MOTHERSON", "company_name": "Samvardhana Motherson International Ltd.", "sector": "Automobile and Auto Components", "asset_class": "Extended Equity"},
    {"symbol": "DLF", "company_name": "DLF Ltd.", "sector": "Realty", "asset_class": "Extended Equity"},
    {"symbol": "AMBUJACEM", "company_name": "Ambuja Cements Ltd.", "sector": "Construction Materials", "asset_class": "Extended Equity"},
    {"symbol": "INDUSINDBK", "company_name": "IndusInd Bank Ltd.", "sector": "Financial Services", "asset_class": "Extended Equity"},
    {"symbol": "BANKBARODA", "company_name": "Bank of Baroda", "sector": "Financial Services", "asset_class": "Extended Equity"},
    {"symbol": "PNB", "company_name": "Punjab National Bank", "sector": "Financial Services", "asset_class": "Extended Equity"},
    {"symbol": "CANBK", "company_name": "Canara Bank", "sector": "Financial Services", "asset_class": "Extended Equity"},
    {"symbol": "CHOLAFIN", "company_name": "Cholamandalam Investment & Finance Co. Ltd.", "sector": "Financial Services", "asset_class": "Extended Equity"},
    {"symbol": "PFC", "company_name": "Power Finance Corporation Ltd.", "sector": "Financial Services", "asset_class": "Extended Equity"},
    {"symbol": "RECLTD", "company_name": "REC Ltd.", "sector": "Financial Services", "asset_class": "Extended Equity"},
    {"symbol": "IRFC", "company_name": "Indian Railway Finance Corporation Ltd.", "sector": "Financial Services", "asset_class": "Extended Equity"},
    {"symbol": "RVNL", "company_name": "Rail Vikas Nigam Ltd.", "sector": "Construction", "asset_class": "Extended Equity"},
    {"symbol": "BPCL", "company_name": "Bharat Petroleum Corporation Ltd.", "sector": "Oil Gas & Consumable Fuels", "asset_class": "Extended Equity"},
    {"symbol": "IOC", "company_name": "Indian Oil Corporation Ltd.", "sector": "Oil Gas & Consumable Fuels", "asset_class": "Extended Equity"},
    {"symbol": "GAIL", "company_name": "GAIL (India) Ltd.", "sector": "Oil Gas & Consumable Fuels", "asset_class": "Extended Equity"},
    {"symbol": "VEDL", "company_name": "Vedanta Ltd.", "sector": "Metals & Mining", "asset_class": "Extended Equity"},
    {"symbol": "JINDALSTEL", "company_name": "Jindal Steel & Power Ltd.", "sector": "Metals & Mining", "asset_class": "Extended Equity"},
    {"symbol": "DIVISLAB", "company_name": "Divi's Laboratories Ltd.", "sector": "Healthcare", "asset_class": "Extended Equity"},
    {"symbol": "TORNTPHARM", "company_name": "Torrent Pharmaceuticals Ltd.", "sector": "Healthcare", "asset_class": "Extended Equity"},
    {"symbol": "LUPIN", "company_name": "Lupin Ltd.", "sector": "Healthcare", "asset_class": "Extended Equity"},
]

# Period filter mapping (label -> approx trading days or calendar days)
PERIOD_MAP = {
    "1M": 30,
    "3M": 91,
    "6M": 182,
    "1Y": 365,
    "3Y": 365 * 3,
    "5Y": 365 * 5,
}

# Reproducible random seed for Monte Carlo / bootstrap / clustering
RANDOM_SEED = 42

# Transaction cost defaults (Indian equity delivery approximations)
DEFAULT_BROKERAGE_BPS = 0.0        # e.g. discount brokers charge 0% delivery brokerage
DEFAULT_STATUTORY_COST_BPS = 12.0  # STT, exchange fees, stamp duty, SEBI, GST (~0.12%)
DEFAULT_SLIPPAGE_BPS = 5.0         # Market impact / bid-ask slippage (~0.05%)

# Risk tolerance profiles
RISK_PROFILES = {
    "Conservative": {
        "label": "Conservative",
        "description": "Prioritises capital preservation and lower volatility over peak return.",
        "max_stock_weight": 0.12,
        "max_sector_weight": 0.25,
        "min_stocks": 10,
        "target_volatility_cap": 0.14,
        "default_strategy": "Minimum Variance",
        "risk_aversion": 6.0,
    },
    "Moderate": {
        "label": "Moderate",
        "description": "Balances risk-adjusted growth and diversification across sectors.",
        "max_stock_weight": 0.18,
        "max_sector_weight": 0.32,
        "min_stocks": 8,
        "target_volatility_cap": 0.20,
        "default_strategy": "Maximum Sharpe Ratio",
        "risk_aversion": 3.0,
    },
    "Aggressive": {
        "label": "Aggressive",
        "description": "Targets higher long-term growth and accepts larger drawdowns.",
        "max_stock_weight": 0.25,
        "max_sector_weight": 0.40,
        "min_stocks": 6,
        "target_volatility_cap": 0.30,
        "default_strategy": "Markowitz Mean-Variance",
        "risk_aversion": 1.2,
    },
}

# Optimisation algorithms supported
OPTIMIZATION_METHODS = [
    "Markowitz Mean-Variance",
    "Minimum Variance",
    "Maximum Sharpe Ratio",
    "Constrained Maximum Return",
    "Equal Weight",
    "Risk Parity",
    "Factor-Based Allocation",
    "Transaction-Cost-Aware",
]

# Rebalancing frequencies
REBALANCE_FREQUENCIES = ["Monthly", "Quarterly", "Semi-Annual", "Annual", "Threshold-Based"]

# Cache TTL (hours)
DATA_CACHE_TTL_HOURS = 24

# Official disclaimer
DISCLAIMER_TEXT = (
    "Educational & Research Disclaimer: Smart Portfolio Optimizer & Trend Visualizer "
    "is a B.Sc. Data Science final-year academic decision-support project. "
    "All estimated returns, scenarios, health scores, and optimisation outputs are "
    "derived from historical market data and mathematical models. They do NOT constitute "
    "investment advice, do NOT guarantee future returns, and do NOT execute real trades."
)
