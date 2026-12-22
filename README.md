# Smart Portfolio Optimizer & Trend Visualizer

An interactive, modular, data-driven financial portfolio optimisation and trend visualisation web application focused on the **Indian Stock Market (NSE / NIFTY 50 + Multi-Asset Gold, Silver, Bond & Global ETFs)** — built as a **B.Sc. Data Science Final-Year Project**.

> **Educational & Research Disclaimer:** This application is an academic decision-support system. All estimated returns, scenarios, tax estimates, health scores, and backtests are computed from historical data and mathematical models. They **do not** constitute financial/tax advice, **do not** guarantee future profits, and **do not** execute real trades.

---

## Key Features

- **User Registration & Login Gate:** Protected by SQLite authentication with **PBKDF2-HMAC-SHA256** hashing (120,000 iterations + per-user random salt), optional full name & email, password change, Sign Out, and strict per-user isolation for saved portfolios, simulation logs, and preferences.
- **Expanded 102-Asset Multi-Asset INR Universe (5Y Daily Data, `126,196` Rows):**
  - **50** official NIFTY 50 equities (`niftyindices.com`)
  - **41** extended Indian equities (`HAL`, `DMART`, `WIPRO`, `VBL`, `TVSMOTOR`, `TATAPOWER`, `DLF`, `SIEMENS`, `ABB`, `POLYCAB`, `DIXON`, `IRCTC`, `IRFC`, `RVNL`, `BANKBARODA`, etc.)
  - **3** Gold & Silver ETFs (`GOLDBEES`, `HDFCGOLD`, `SILVERBEES`)
  - **2** Debt / G-Sec ETFs (`GILT5YBEES`, `LIQUIDBEES`)
  - **6** Index / Global ETFs (`NIFTYBEES`, `JUNIORBEES`, `BANKBEES`, `ITBEES`, `PHARMABEES`, `MON100`)
  - **Plus Live On-Demand Yahoo Finance Lookup** for *any* NSE, BSE, or global stock/commodity (with one-click add-to-cache).
- **14 Functional Interactive Pages:**
  1. **Dashboard** — NIFTY 50 trend, period filters (1M–5Y), sector performance, top gainers/losers, volatility, market regime badge, recently saved portfolios, and data freshness.
  2. **Market Explorer** — Searchable & Asset-Class filterable multi-asset screener, risk-return map, sector distribution, and data quality validation report.
  3. **Stock Analysis** — Live lookup for any ticker, candlestick & adjusted close charts, volume, MA20/MA50/MA200, Bollinger Bands, RSI(14), MACD(12,26,9), drawdown, return histogram, and multi-asset comparison (including Gold/Silver).
  4. **Portfolio Builder** — Personalised capital, SIP, duration, risk-assessment questionnaire, asset-class & sector rules, auto/manual selection, whole-share sizing with residual cash, and non-guaranteed profit scenario simulator.
  5. **Portfolio Optimisation** — All **8 SciPy SLSQP strategies**, strict infeasibility diagnostics, **Efficient Frontier** with feasible Monte Carlo cloud, Cost-Aware comparison, and live **Equity-Only vs Multi-Asset Diversification Study**.
  6. **Risk Analytics** — Volatility, Sharpe, Sortino, Beta, Alpha, Ledoit-Wolf & Sample covariance heatmaps, correlation matrix, component risk contribution, drawdown, VaR/CVaR, HHI, Effective N, plus **Statistical Validation & Hypothesis Tests** (Jarque-Bera normality, Ljung-Box autocorrelation, paired t-test, Memmel Sharpe-difference z-test, and 95% moving-block bootstrap CIs).
  7. **AI Portfolio Insights** — Metric-grounded explainability (why selected/weighted/excluded), leave-one-out what-if impact, sensitivity sweeps, and transparent **Portfolio Health Score (0–100)**.
  8. **Market Regime Analysis** — Causal rule-based regime detection (`Bull`, `Bear`, `Sideways`, `High-Volatility`) compared with walk-forward K-Means clustering and static vs adaptive comparison.
  9. **Stress Testing** — Beta-scaled market crashes, sector & individual stock shocks, volatility multiplier, and auto-detected historical crisis replay.
  10. **Historical Backtesting** — Strict chronological out-of-sample walk-forward backtest with weight drift, single-pass transaction costs, zero look-ahead bias, survivorship bias disclosure, **statistical significance tests**, **underwater drawdown curves**, **rolling 6M Sharpe ratio**, and **monthly returns heatmap**.
  11. **SIP and Wealth Simulator** — Lump-sum + monthly SIP + annual step-up, inflation adjustment, exact **XIRR**, **Indian Equity Capital-Gains Tax Estimator (STCG 20% / LTCG 12.5% above ₹1.25L exemption)**, historical replay, reproducible **block-bootstrap fan chart** (`P10`/`P50`/`P90`), and comparison matrix.
  12. **Portfolio Rebalancing** — Drifted vs target weights, threshold/monthly/quarterly triggers, simulated trade sheet, trading costs, and pre/post risk comparison.
  13. **Saved Portfolios** — User-isolated SQLite CRUD, side-by-side comparison, CSV export, and simulation history.
  14. **Reports and Settings** — CSV & ReportLab PDF exports, themes & defaults, live dataset refresh, and account password management.

---

## Setup & Local Execution

```bash
cd SmartPortfolioOptimizer
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

### Optional Live Dataset Refresh

```bash
python3 -c "from modules.data_collection import refresh_dataset; print(refresh_dataset('NIFTY 50', years=5, include_extra_assets=True))"
```

### Key Disclosures & Limitations
- **Benchmark:** Yahoo Finance supplies the **NIFTY 50 Price Return Index (`^NSEI`)**, not TRI (excludes reinvested dividends ~1.2%–1.5% p.a.).
- **Survivorship Bias:** Backtests retroactively evaluate current index constituents because point-in-time historical membership is unavailable from free APIs.
- **Tax Estimator:** Uses configurable Union Budget 2024+ Indian listed-equity STCG/LTCG rates assuming single redemption; Gold/Debt ETFs, surcharge, and 4% cess differ in practice.
- **Academic Use Only:** Does not execute real trades or guarantee future returns.
