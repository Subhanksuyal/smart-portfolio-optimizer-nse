# Reproducible Experimental Evaluation Report

**Project:** Smart Portfolio Optimizer & Trend Visualizer  
**Generated (UTC):** 2026-12-22 11:12 UTC  
**Command:** `python3 reports/generate_evaluation_report.py`  
**Random Seed:** `42`  
**Risk-Free Rate:** `6.80%` | **Inflation Assumption:** `5.50%` | **Starting Capital:** `Rs. 500,000`  

---

## 1. Dataset Coverage, Quality & Limitations

- **Universe:** NIFTY 50 + Multi-Asset Extended (102/104 assets downloaded; failed: `SETFGOLD, LTIM`)
- **Date Range:** `2021-12-07` to `2026-12-21` (`126,196` cleaned stock rows; `1,245` benchmark sessions)
- **Duplicates Removed:** `0` | **Invalid Price Rows Removed:** `0` | **OHLC Imputed Cells:** `0`
- **Benchmark Limitation (Price Return vs TRI):** Yahoo Finance provides the NIFTY 50 Price Return Index (^NSEI), not the NIFTY 50 Total Return Index (TRI). Price Return excludes reinvested dividends, whereas adjusted stock close prices include dividend adjustments. Comparisons against ^NSEI should account for this ~1.2%-1.5% annual dividend-yield gap.
- **Survivorship Bias (distinct from Look-Ahead Bias):** Backtests use the current index constituent list as of the effective date. Historical point-in-time index additions/deletions are not available from free sources, so survivorship bias may modestly overstate historical index-level returns.
- **Look-Ahead Prevention:** In all walk-forward tests below, expected returns, Ledoit-Wolf covariances, dynamic factor selections, and weights are computed strictly from `t < rebalance_date` observations.

---

## 2. Walk-Forward Out-of-Sample Backtest (Static 10-Stock Core Pool, 17 bps, Quarterly)

- **Pool:** `HDFCBANK, ICICIBANK, TCS, INFY, RELIANCE, LT, ITC, SUNPHARMA, BHARTIARTL, M&M`
- **Evaluation Window:** `2022-12-13` to `2026-12-21` | **Train Window:** `252` trading days
- **Constraints:** `max_stock_weight=25%`, `max_sector_weight=40%`, long-only, full investment, initial deployment turnover = `100%` buy side, single-pass cost deduction.

| Strategy | Net Ret | CAGR (Net) | Excess CAGR | CAPM Alpha | Vol | Sharpe | Max DD | Txn Cost (Rs.) | Turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Equal Weight | +56.55% | +12.05% | +3.49% | +3.31% | 12.96% | 0.418 | -21.36% | 1,443 | 150.02% |
| Minimum Variance | +50.72% | +10.97% | +2.42% | +2.54% | 12.13% | 0.359 | -26.50% | 3,037 | 284.40% |
| Maximum Sharpe Ratio | +95.84% | +18.60% | +10.04% | +9.22% | 14.71% | 0.771 | -20.59% | 6,448 | 499.99% |
| Risk Parity | +55.60% | +11.87% | +3.32% | +3.18% | 12.57% | 0.415 | -21.35% | 1,572 | 160.78% |
| Transaction-Cost-Aware | +109.92% | +20.71% | +12.15% | +11.02% | 15.07% | 0.873 | -19.65% | 5,928 | 449.36% |
| NIFTY 50 (Benchmark) | +38.20% | +8.56% | +0.00% | +0.00% | 12.82% | 0.174 | -15.77% | 0 | 0.00% |

### Statistical Significance vs NIFTY 50 (`^NSEI`)

| Strategy | Ann. Excess | t-stat | t p-value | Memmel z-stat | z p-value | Significant (a=0.05) |
| --- | --- | --- | --- | --- | --- | --- |
| Equal Weight | +3.18% | +1.324 | 0.1859 | +1.306 | 0.1916 | No |
| Minimum Variance | +2.12% | +0.627 | 0.5307 | +0.685 | 0.4933 | No |
| Maximum Sharpe Ratio | +9.11% | +2.190 | 0.0288 | +2.022 | 0.0432 | Yes |
| Risk Parity | +2.98% | +1.219 | 0.2232 | +1.250 | 0.2113 | No |
| Transaction-Cost-Aware | +10.93% | +2.491 | 0.0129 | +2.290 | 0.0220 | Yes |

---

## 3. Transaction-Cost Sensitivity Sweep (Traditional Markowitz vs Cost-Aware)

Identical pool, window (`2022-12-13` → `2026-12-21`), starting capital (`Rs. 500,000`), and constraints (`max_w=25%`, `max_sec=40%`, quarterly rebalancing):

| Cost (bps) | Strategy | Gross Ret | Net Ret | CAGR (Net) | Sharpe (Net) | Txn Cost (Rs.) | Turnover |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Markowitz Mean-Variance | +111.40% | +111.40% | +20.92% | 0.887 | 0 | 478.03% |
| 0 | Transaction-Cost-Aware | +111.40% | +111.40% | +20.92% | 0.887 | 0 | 478.03% |
| 17 | Markowitz Mean-Variance | +111.40% | +109.69% | +20.67% | 0.873 | 6,275 | 478.03% |
| 17 | Transaction-Cost-Aware | +111.53% | +109.92% | +20.71% | 0.873 | 5,928 | 449.36% |
| 50 | Markowitz Mean-Variance | +111.40% | +106.41% | +20.19% | 0.847 | 18,302 | 478.03% |
| 50 | Transaction-Cost-Aware | +113.34% | +109.06% | +20.58% | 0.863 | 15,399 | 404.79% |

### 3.1 Direct Paired Statistical Comparison (Cost-Aware minus Markowitz Mean-Variance)

Paired tests over `993` identical OOS days (`2022-12-13` → `2026-12-21`, `seed=42`, `n_boot=2000`, `10`-day blocks):

| Cost (bps) | Cost Saved (Rs.) | TO Reduction | Ann. Excess (CA−MV) [95% CI] | t-stat (p-value) | Sharpe Diff (CA−MV) [95% CI] | Memmel z (p-value) | Significant (α=0.05)? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 17 | 347 | 28.67 pp | +0.034% [-0.47%, +0.51%] | +0.111 (0.9113) | -0.0003 [-0.035, +0.032] | -0.017 (0.9866) | No |
| 50 | 2,903 | 73.24 pp | +0.342% [-0.75%, +1.36%] | +0.520 (0.6035) | +0.0164 [-0.059, +0.086] | +0.376 (0.7068) | No |

*Honest interpretation:* Transaction-Cost-Aware **deterministically reduces turnover and realized transaction costs** at both 17 bps (`-28.67 pp`, `Rs. 347` saved) and 50 bps (`-73.24 pp`, `Rs. 2,903` saved). However, because both strategies trade similarly over a ~4-year equity sample, the net return and Sharpe differences are **not statistically distinguishable from zero at α=0.05** (all 95% CIs span zero).

---

## 4. Dynamic Causal Top-8 Factor Selection Walk-Forward (Zero Selection Look-Ahead)

Recomputes multi-factor asset selection strictly from `train_slice` at every quarterly rebalance over the 14-asset multi-asset universe (`HDFCBANK, ICICIBANK, TCS, INFY, RELIANCE, LT, ITC, SUNPHARMA, BHARTIARTL, M&M, GOLDBEES, SILVERBEES, GILT5YBEES, MON100`).

- **Evaluation Window:** `2023-02-10` to `2026-12-21` (dropped `42` earlier sessions; limiting symbol(s): `SILVERBEES`)

| Strategy | Net Ret | CAGR (Net) | Vol | Sharpe | Max DD | Txn Cost (Rs.) | Turnover |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Equal Weight | +109.56% | +21.66% | 12.78% | 1.067 | -18.20% | 5,121 | 418.36% |
| Minimum Variance | +99.29% | +20.05% | 9.77% | 1.223 | -13.85% | 4,993 | 423.54% |
| Maximum Sharpe Ratio | +101.29% | +20.37% | 12.68% | 0.990 | -18.73% | 5,446 | 441.03% |
| Risk Parity | +102.50% | +20.56% | 10.39% | 1.197 | -15.24% | 4,638 | 393.11% |
| Transaction-Cost-Aware | +138.36% | +25.88% | 17.97% | 0.993 | -23.89% | 9,426 | 631.75% |
| NIFTY 50 (Benchmark) | +42.86% | +9.91% | 12.85% | 0.271 | -15.77% | 0 | 0.00% |

---

## 5. Equity-Only vs Multi-Asset Study (Identical Dates & Constraints)

- **Aligned Window:** `2023-12-26` to `2026-12-21` (`738` trading days)
- **Constraints:** `max_stock_weight=25%`, `max_sector_weight=40%`, `17 bps` one-way, Bayes-Stein shrinkage returns, Ledoit-Wolf covariance.

| Strategy | Eq CAGR | Eq Vol | Eq Sharpe | Eq MaxDD | Multi CAGR | Multi Vol | Multi Sharpe | Multi MaxDD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Equal Weight | +9.36% | 13.74% | 0.225 | -20.84% | +13.78% | 11.86% | 0.575 | -13.58% |
| Minimum Variance | +8.01% | 12.47% | 0.135 | -21.16% | +12.31% | 8.37% | 0.617 | -8.70% |
| Maximum Sharpe Ratio | +26.83% | 15.86% | 1.149 | -13.29% | +23.13% | 9.67% | 1.498 | -7.61% |
| Risk Parity | +9.12% | 13.27% | 0.212 | -20.29% | +12.34% | 9.22% | 0.571 | -10.01% |

---

## 6. Regime-Conditional Performance (Causal Rule-Based, No Full-Sample Median Fill)

| Regime | Days | % Time | EW Ann Ret | NIFTY Ann Ret | EW Vol | EW Sharpe |
| --- | --- | --- | --- | --- | --- | --- |
| Bull | 243 | 32.97% | +27.17% | +18.95% | 10.96% | 1.858 |
| Sideways | 226 | 30.66% | -2.17% | +3.60% | 11.68% | -0.768 |
| Bear | 143 | 19.40% | -32.33% | -39.27% | 14.37% | -2.723 |
| High-Volatility | 125 | 16.96% | +46.51% | +43.39% | 19.67% | 2.019 |

### Historical Drawdown Episode Replay (Equal-Weight Core Pool)

| Episode | EW_Core_Return | NIFTY_50_Return | EW_MaxDD | Missing_Symbols |
| --- | --- | --- | --- | --- |
| 2022-01-18 to 2022-06-17 | -9.70% | -16.47% | -11.35% | None |
| 2024-09-30 to 2025-03-04 | -13.59% | -15.65% | -12.31% | None |
| 2026-01-08 to 2026-10-08 | -19.20% | -14.95% | -18.20% | None |

---

## 7. SIP Scenarios, Negative Returns & FIFO Per-Installment Taxation

Assumptions: Initial lump-sum `Rs. 1,00,000`, Monthly SIP `Rs. 15,000`, 10 years, end-of-month timing, inflation `5.5%`.  
Tax regime: Finance (No. 2) Act 2024 (effective 23 July 2024; Income-tax Act 2025 effective 1 April 2026: Sec. 196 STCG 20% for `<= 12M`, Sec. 198 LTCG 12.5% above `Rs. 1,25,000` for `> 12M`, plus 4% H&E Cess). Single redemption at horizon end.

| Assumed_Return | Total_Invested | Nominal_FV | Real_FV_Infl_Adj | FIFO_STCG_Lots | FIFO_LTCG_Lots | Total_Tax_Incl_Cess | Post_Tax_FV | XIRR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| -8.00% | 1900000.0 | 1268699.0 | 742735.0 | 13 | 108 | 0.0 | 1268699.0 | -8.00% |
| +0.00% | 1900000.0 | 1900000.0 | 1112318.0 | 13 | 108 | 0.0 | 1900000.0 | +0.00% |
| +8.00% | 1900000.0 | 2917757.0 | 1708144.0 | 13 | 108 | 116660.0 | 2801097.0 | +8.00% |
| +12.00% | 1900000.0 | 3639535.0 | 2130695.0 | 13 | 108 | 210786.0 | 3428749.0 | +12.00% |

### Historical Block-Bootstrap (10Y NIFTY 50, `n=500`, 21-day blocks, `seed=42`)

- **Total Invested (Nominal):** `Rs. 1,900,000`
- **Severe Downside (P5):** `Rs. 1,918,894` | **Pessimistic (P10):** `Rs. 2,194,008`
- **Median (P50):** `Rs. 3,053,071` | **Optimistic (P90):** `Rs. 4,453,320`
- **Probability of Nominal Loss:** `4.6%` | **Probability of Beating Inflation:** `75.6%`

---

*Disclaimer: Educational & Research Disclaimer: Smart Portfolio Optimizer & Trend Visualizer is a B.Sc. Data Science final-year academic decision-support project. All estimated returns, scenarios, health scores, and optimisation outputs are derived from historical market data and mathematical models. They do NOT constitute investment advice, do NOT guarantee future returns, and do NOT execute real trades. All values above are computed directly from historical market data without fabrication or parameter cherry-picking.*
