"""Core unit and integration tests for Smart Portfolio Optimizer & Trend Visualizer."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from modules import (
    backtesting,
    data_collection,
    database,
    explainability,
    formatters,
    health_score,
    market_regime,
    optimizer,
    preprocessing,
    rebalancing,
    reporting,
    return_estimation,
    risk_analysis,
    risk_profile,
    stress_testing,
    wealth,
)


@pytest.fixture
def synthetic_market():
    """Deterministic multi-sector synthetic daily price/return panel for unit tests."""
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2022-01-03", periods=600)
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    sectors = {
        "AAA": "Financial Services",
        "BBB": "Financial Services",
        "CCC": "Information Technology",
        "DDD": "Information Technology",
        "EEE": "Healthcare",
        "FFF": "Fast Moving Consumer Goods",
    }
    mkt = rng.normal(0.0005, 0.010, size=len(dates))
    data = {}
    for i, s in enumerate(symbols):
        beta = 0.7 + 0.15 * i
        idio = rng.normal(0.0001 * (i - 2), 0.008 + 0.002 * (i % 3), size=len(dates))
        r = beta * mkt + idio
        data[s] = 100.0 * (1.0 + i * 0.5) * np.cumprod(1.0 + r)
    prices = pd.DataFrame(data, index=dates)
    rets = preprocessing.compute_returns(prices)
    bench_rets = pd.Series(mkt, index=dates, name="NIFTY50")
    bench_df = pd.DataFrame({
        "Date": dates,
        "Open": 18000 * np.cumprod(1.0 + mkt),
        "High": 18100 * np.cumprod(1.0 + mkt),
        "Low": 17900 * np.cumprod(1.0 + mkt),
        "Close": 18000 * np.cumprod(1.0 + mkt),
        "Adj Close": 18000 * np.cumprod(1.0 + mkt),
        "Volume": 100000,
    })
    return prices, rets, bench_rets, bench_df, sectors


# ---------------- Data Integrity & Preprocessing ----------------

def test_cached_dataset_integrity():
    assert data_collection.has_cached_dataset(), "Cached NIFTY 50 CSVs must exist"
    stocks, bench, meta, manifest = data_collection.load_cached_data()
    assert len(meta) >= 45
    assert manifest["downloaded_stocks"] >= 45
    assert len(stocks) > 20000
    assert len(bench) > 500
    for col in ("Date", "Symbol", "Company", "Sector", "Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"):
        assert col in stocks.columns
    assert manifest["currency"] == "INR"


def test_missing_value_and_duplicate_cleaning():
    raw = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        "Symbol": ["TCS", "TCS", "TCS", "TCS", "TCS"],
        "Company": ["TCS Ltd"] * 5,
        "Sector": ["IT"] * 5,
        "Open": [3800, 3800, np.nan, 3820, 3830],
        "High": [3810, 3810, 3820, 3830, 3840],
        "Low": [3790, 3790, 3800, 3810, 3820],
        "Close": [3805, 3805, 3810, -10.0, 3835],
        "Adj Close": [3805, 3805, np.nan, -10.0, 3835],
        "Volume": [1000, 1000, np.nan, 1000, 1000],
        "Dividends": [0, 0, 0, 0, 0],
        "Stock Splits": [0, 0, 0, 0, 0],
    })
    cleaned, rep = preprocessing.validate_and_clean_stocks(raw)
    assert rep["duplicates_removed"] == 1
    assert rep["invalid_price_rows_removed"] == 1
    assert rep["adj_close_filled_from_close"] == 1
    assert len(cleaned) == 3
    assert (cleaned["Adj Close"] > 0).all()
    assert cleaned["Open"].notna().all()


# ---------------- Financial Formulas ----------------

def test_financial_formulas(synthetic_market):
    prices, rets, bench_rets, _, sectors = synthetic_market
    m = risk_analysis.compute_asset_metrics(rets["AAA"], bench_rets, risk_free_rate=0.068)
    assert -1.0 < m["max_drawdown"] <= 0.0
    assert m["annual_volatility"] > 0
    assert m["var_95"] <= 0.0
    assert m["cvar_95"] <= m["var_95"]
    assert 0.3 < m["beta"] < 1.5

    # Risk contributions sum to 100%
    cov = risk_analysis.compute_covariance_matrix(rets, method="Ledoit-Wolf")
    w = np.full(len(rets.columns), 1.0 / len(rets.columns))
    rc = risk_analysis.compute_risk_contributions(w, cov.values, list(rets.columns))
    assert abs(rc["Risk_Contribution_Pct"].sum() - 1.0) < 1e-6

    # Formatters (Indian grouping)
    assert formatters.format_inr(1234567.89) == "₹12,34,567.89"
    assert "Cr" in formatters.format_inr(25_000_000, compact=True)


# ---------------- Optimisation Convergence & Constraints ----------------

@pytest.mark.parametrize("method", config.OPTIMIZATION_METHODS)
def test_all_eight_optimizers_converge(synthetic_market, method):
    prices, rets, bench_rets, _, sectors = synthetic_market
    mu = return_estimation.estimate_expected_returns(rets, method="Shrinkage (Bayes-Stein)")
    cov = risk_analysis.compute_covariance_matrix(rets, method="Ledoit-Wolf")
    cons = optimizer.OptimizationConstraints(
        max_stock_weight=0.30,
        max_sector_weight=0.50,
        risk_free_rate=0.068,
        transaction_cost_bps=17.0,
        previous_weights={s: 1.0 / len(rets.columns) for s in rets.columns},
    )
    res = optimizer.optimize_portfolio(
        method, rets, mu, cov,
        sector_map=sectors,
        latest_prices={s: float(prices[s].iloc[-1]) for s in prices.columns},
        capital=500000.0,
        constraints=cons,
        price_matrix=prices,
    )
    assert res.success, f"{method} failed: {res.message}"
    assert abs(sum(res.weights.values()) - 1.0) < 1e-4
    assert all(w >= -1e-5 for w in res.weights.values())
    assert max(res.weights.values()) <= 0.30 + 2.5e-3


def test_infeasible_constraints_not_silently_relaxed(synthetic_market):
    prices, rets, _, _, sectors = synthetic_market
    mu = return_estimation.estimate_expected_returns(rets)
    cov = risk_analysis.compute_covariance_matrix(rets)
    # 6 stocks * 10% = 60% < 100% -> strictly infeasible!
    bad_cons = optimizer.OptimizationConstraints(max_stock_weight=0.10, max_sector_weight=0.50)
    res = optimizer.optimize_portfolio("Minimum Variance", rets, mu, cov, sector_map=sectors, constraints=bad_cons)
    assert not res.success
    assert res.solver_status == "INFEASIBLE_PRECHECK"
    assert len(res.infeasibility_reasons) >= 1


def test_risk_parity_equalizes_risk_contributions(synthetic_market):
    prices, rets, _, _, sectors = synthetic_market
    mu = return_estimation.estimate_expected_returns(rets)
    cov = risk_analysis.compute_covariance_matrix(rets)
    cons = optimizer.OptimizationConstraints(max_stock_weight=0.60, max_sector_weight=1.0)
    res = optimizer.optimize_portfolio("Risk Parity", rets, mu, cov, sector_map=sectors, constraints=cons)
    assert res.success
    rc_pct = res.risk_contrib_df["Risk_Contribution_Pct"].values
    assert np.std(rc_pct) < 0.02


def test_transaction_cost_aware_turnover_reduction(synthetic_market):
    prices, rets, _, _, sectors = synthetic_market
    mu = return_estimation.estimate_expected_returns(rets)
    cov = risk_analysis.compute_covariance_matrix(rets)
    prior = {s: 1.0 / len(rets.columns) for s in rets.columns}
    c_trad = optimizer.OptimizationConstraints(max_stock_weight=0.50, max_sector_weight=1.0, transaction_cost_bps=150.0, previous_weights=prior, risk_aversion=2.0)
    c_cost = optimizer.OptimizationConstraints(max_stock_weight=0.50, max_sector_weight=1.0, transaction_cost_bps=150.0, previous_weights=prior, risk_aversion=2.0)
    r_trad = optimizer.optimize_portfolio("Markowitz Mean-Variance", rets, mu, cov, sector_map=sectors, constraints=c_trad)
    r_cost = optimizer.optimize_portfolio("Transaction-Cost-Aware", rets, mu, cov, sector_map=sectors, constraints=c_cost)
    assert r_trad.success and r_cost.success
    assert r_cost.turnover <= r_trad.turnover + 1e-4


# ---------------- Backtesting & Data Leakage Prevention ----------------

def test_backtest_no_lookahead_leakage(synthetic_market):
    prices, rets, bench_rets, _, sectors = synthetic_market
    bt1 = backtesting.run_walk_forward_backtest(
        rets, bench_rets, sectors,
        strategies=["Maximum Sharpe Ratio", "Equal Weight"],
        train_window_days=120, rebalance_freq="Quarterly",
        initial_capital=100000.0, transaction_cost_bps=20.0,
    )
    # Corrupt the LAST 100 days massively! Earlier rebalance weights MUST stay identical!
    rets_corrupted = rets.copy()
    rets_corrupted.iloc[-100:] = rets_corrupted.iloc[-100:] * -5.0 + 0.05
    bt2 = backtesting.run_walk_forward_backtest(
        rets_corrupted, bench_rets, sectors,
        strategies=["Maximum Sharpe Ratio", "Equal Weight"],
        train_window_days=120, rebalance_freq="Quarterly",
        initial_capital=100000.0, transaction_cost_bps=20.0,
    )
    w1_first = bt1["weight_history"]["Maximum Sharpe Ratio"][0]
    w2_first = bt2["weight_history"]["Maximum Sharpe Ratio"][0]
    assert w1_first == w2_first, "Future return corruption altered past rebalance weights (data leakage!)"

    # Net final value must be <= Gross final value when txn cost > 0
    for strat in ("Maximum Sharpe Ratio", "Equal Weight"):
        assert bt1["net_curves"][strat].iloc[-1] <= bt1["gross_curves"][strat].iloc[-1]


# ---------------- SIP, XIRR, Rebalancing, Stress, Regime, Health Score ----------------

def test_sip_xirr_and_bootstrap(synthetic_market):
    _, rets, _, _, _ = synthetic_market
    sim = wealth.simulate_sip_wealth(100000.0, 10000.0, 0.10, 10, 0.12, 0.05, start_date=date(2025, 1, 1))
    assert sim["future_value"] > sim["total_invested"]
    assert sim["inflation_adjusted_fv"] < sim["future_value"]
    assert sim["xirr"] is not None and abs(sim["xirr"] - 0.12) < 0.015

    # Reproducibility check for block bootstrap
    b1 = wealth.simulate_block_bootstrap(rets["AAA"], 50000, 5000, 0.0, 5, n_simulations=100, seed=42)
    b2 = wealth.simulate_block_bootstrap(rets["AAA"], 50000, 5000, 0.0, 5, n_simulations=100, seed=42)
    assert b1["median_fv"] == b2["median_fv"]
    assert b1["pessimistic_fv"] <= b1["median_fv"] <= b1["optimistic_fv"]


def test_rebalancing_and_stress_and_regime(synthetic_market):
    prices, rets, bench_rets, bench_df, sectors = synthetic_market
    target = {"AAA": 0.25, "BBB": 0.25, "CCC": 0.25, "DDD": 0.25}
    cur_vals = {"AAA": 40000.0, "BBB": 20000.0, "CCC": 20000.0, "DDD": 20000.0}
    rb = rebalancing.simulate_rebalancing(target, cur_vals, {s: 100.0 for s in target}, sectors, returns_df=rets, cost_bps=20.0)
    assert rb["needs_rebalance"] is True
    assert rb["total_est_cost"] > 0

    st_out = stress_testing.apply_stress_scenario(target, 100000.0, sectors, rets, bench_rets, market_shock=-0.20, sector_shocks={"Financial Services": -0.10})
    assert st_out["estimated_pnl"] < 0
    assert 0 < st_out["remaining_value"] < 100000.0

    reg = market_regime.detect_regimes_rule_based(bench_df)
    reg = market_regime.detect_regimes_kmeans_walkforward(reg, min_train_days=150, refit_step=60)
    assert set(reg["Regime_Rule"].unique()).issubset({"Bull", "Bear", "Sideways", "High-Volatility"})
    assert "Regime_KMeans" in reg.columns


def test_health_score_and_explainability(synthetic_market):
    _, rets, _, _, sectors = synthetic_market
    mu = return_estimation.estimate_expected_returns(rets)
    cov = risk_analysis.compute_covariance_matrix(rets)
    res = optimizer.optimize_portfolio("Equal Weight", rets, mu, cov, sector_map=sectors)
    hs = health_score.compute_portfolio_health_score(0.9, -0.18, res.diversification, 0.2, 0.001, 0.15)
    assert 0 <= hs["total_score"] <= 100
    assert abs(sum(hs["component_weights"].values()) - 1.0) < 1e-6

    ins = explainability.generate_portfolio_insights(res, rets, mu, cov, sectors, list(rets.columns))
    assert len(ins["stock_reasons"]) == len(rets.columns)
    loo = explainability.leave_one_out_impact(res.weights, mu, cov)
    assert len(loo) == len(rets.columns)


# ---------------- Database, Auth & Reporting ----------------

def test_database_crud_and_auth(tmp_path: Path):
    db_file = tmp_path / "test.db"
    database.init_db(db_file)

    ok, msg = database.register_user("student1", "secret123", full_name="Student One", email="s1@example.com", db_path=db_file)
    assert ok
    prof = database.get_user_profile("student1", db_path=db_file)
    assert prof["full_name"] == "Student One" and prof["email"] == "s1@example.com"
    ok_dup, _ = database.register_user("student1", "secret123", db_path=db_file)
    assert not ok_dup
    ok_bad_email, _ = database.register_user("student2", "secret123", email="not-an-email", db_path=db_file)
    assert not ok_bad_email
    ok_auth, user = database.authenticate_user("student1", "secret123", db_path=db_file)
    assert ok_auth and user == "student1"
    ok_bad, _ = database.authenticate_user("student1", "wrongpw", db_path=db_file)
    assert not ok_bad

    # Change password flow
    ok_cp_bad, _ = database.change_password("student1", "wrong", "newpass99", db_path=db_file)
    assert not ok_cp_bad
    ok_cp, _ = database.change_password("student1", "secret123", "newpass99", db_path=db_file)
    assert ok_cp
    assert database.authenticate_user("student1", "newpass99", db_path=db_file)[0]
    assert not database.authenticate_user("student1", "secret123", db_path=db_file)[0]

    holdings = pd.DataFrame([{
        "Symbol": "TCS", "Company": "TCS Ltd", "Sector": "IT",
        "Weight": 1.0, "Allocated_Amount": 100000.0, "Latest_Price": 4000.0,
        "Whole_Shares": 25, "Est_Annual_Return": 0.14, "Individual_Vol": 0.22,
        "Risk_Contribution_Pct": 1.0,
    }])
    pid = database.save_portfolio("student1", "Core IT", "Equal Weight", 100000.0, holdings, db_path=db_file)
    # Multi-user isolation: another user cannot see student1's portfolio
    assert database.list_portfolios("other_user", db_path=db_file).empty
    df = database.list_portfolios("student1", db_path=db_file)
    assert len(df) == 1
    meta, h_df = database.get_portfolio(pid, db_path=db_file)
    assert meta["name"] == "Core IT" and len(h_df) == 1

    database.update_portfolio_meta(pid, "Updated IT", "notes", 5000.0, 7, db_path=db_file)
    meta2, _ = database.get_portfolio(pid, db_path=db_file)
    assert meta2["name"] == "Updated IT" and meta2["monthly_sip"] == 5000.0

    # Invalid empty name
    with pytest.raises(ValueError):
        database.save_portfolio("student1", "   ", "Equal Weight", 100000.0, holdings, db_path=db_file)

    database.delete_portfolio(pid, db_path=db_file)
    assert database.list_portfolios("student1", db_path=db_file).empty

    # PDF generation smoke test
    pdf = reporting.generate_pdf_report(
        "Core IT", "Equal Weight", 100000.0, holdings,
        {"annual_return": 0.14, "annual_volatility": 0.22, "sharpe_ratio": 0.32, "sortino_ratio": 0.4, "max_drawdown": -0.2, "var_95": -0.02, "cvar_95": -0.03},
        {"effective_n": 1.0, "max_sector_weight": 1.0},
        health_score.compute_portfolio_health_score(0.32, -0.2, {"effective_n": 1.0, "max_sector_weight": 1.0, "max_stock_weight": 1.0, "n_sectors": 1}),
        {"universe": "NIFTY 50", "actual_min_date": "2021-12-07", "actual_max_date": "2026-12-21", "benchmark_symbol": "^NSEI"},
    )
    assert pdf[:4] == b"%PDF" and len(pdf) > 1000


def test_risk_questionnaire():
    cons = risk_profile.score_risk_questionnaire({q["id"]: 1 for q in risk_profile.QUESTIONNAIRE})
    agg = risk_profile.score_risk_questionnaire({q["id"]: 4 for q in risk_profile.QUESTIONNAIRE})
    assert cons["profile_key"] == "Conservative"
    assert agg["profile_key"] == "Aggressive"


def test_statistical_tests_and_indian_tax(synthetic_market):
    from modules import statistical_tests

    _, rets, bench_rets, _, _ = synthetic_market
    jb = statistical_tests.jarque_bera_test(rets["AAA"])
    assert jb["valid"] and 0.0 <= jb["p_value"] <= 1.0

    lb = statistical_tests.ljung_box_test(rets["AAA"], max_lag=10)
    assert lb["valid"] and 0.0 <= lb["p_value"] <= 1.0

    cmp_t = statistical_tests.compare_vs_benchmark_tests(rets["AAA"], bench_rets, risk_free_rate=0.068)
    assert cmp_t["valid"] and 0.0 <= cmp_t["active_p_value"] <= 1.0 and 0.0 <= cmp_t["sharpe_p_value"] <= 1.0

    ci = statistical_tests.bootstrap_metric_cis(rets["AAA"], n_boot=120, seed=42)
    assert ci["valid"] and ci["sharpe_ratio"]["lower"] <= ci["sharpe_ratio"]["upper"]

    mm = statistical_tests.monthly_returns_matrix(rets["AAA"])
    assert not mm.empty and "FY/YTD" in mm.columns

    # Indian capital gains tax checks (Budget 2024+ rules)
    ltcg = wealth.estimate_indian_equity_tax(100_000.0, 325_000.0, holding_years=3.0)
    # Gain=225k, Exempt=125k, Taxable=100k, Tax=12.5k
    assert abs(ltcg["estimated_tax"] - 12_500.0) < 1e-6
    stcg = wealth.estimate_indian_equity_tax(100_000.0, 200_000.0, holding_years=0.8)
    # Gain=100k, STCG 20% = 20k
    assert abs(stcg["estimated_tax"] - 20_000.0) < 1e-6
    loss = wealth.estimate_indian_equity_tax(100_000.0, 80_000.0, holding_years=2.0)
    assert loss["estimated_tax"] == 0.0
