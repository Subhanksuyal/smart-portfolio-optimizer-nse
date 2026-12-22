"""Page 1: Interactive Dashboard."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from modules.database import list_portfolios
from modules.formatters import format_inr, format_pct
from modules.market_regime import detect_regimes_rule_based
from modules.preprocessing import filter_by_period
from modules.risk_analysis import compute_asset_metrics
from modules.ui_components import (
    get_theme_tokens,
    render_disclaimer,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)


def render(bundle: Dict) -> None:
    manifest = bundle["manifest"]
    bench_df = bundle["bench_df"]
    bench_rets = bundle["bench_returns"]
    price_matrix = bundle["price_matrix"]
    returns_df = bundle["returns_df"]
    sector_map = bundle["sector_map"]
    company_map = bundle["company_map"]
    t = get_theme_tokens()

    render_page_header(
        "Dashboard",
        "Live overview of NIFTY 50, extended NSE equities, Gold & Silver ETFs, Debt/G-Sec ETFs, historical trends, sector performance, and saved portfolios.",
        badge=f"Multi-Asset • {manifest.get('actual_max_date', 'N/A')}",
    )

    # Period filter row
    col_p, col_info = st.columns([3, 2])
    with col_p:
        period = st.radio(
            "Historical Period",
            options=list(config.PERIOD_MAP.keys()),
            index=3,  # Default 1Y
            horizontal=True,
            key="dash_period",
        )
    with col_info:
        src_type = manifest.get("constituent_source", {}).get("source_type", "cached")
        st.caption(
            f"**Data Source:** Yahoo Finance & NSE ({src_type.replace('_', ' ')})  |  "
            f"**Coverage:** {manifest.get('actual_min_date', '')} → {manifest.get('actual_max_date', '')}  |  "
            f"**Effective:** {manifest.get('effective_date', '')}"
        )

    # Filtered series (derive benchmark returns from b_filt so point change & % return share identical endpoints)
    b_filt = bench_df.set_index("Date").sort_index()
    b_filt = filter_by_period(b_filt, period)
    br_filt = b_filt["Adj Close"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    pm_filt = filter_by_period(price_matrix, period)
    rt_filt = filter_by_period(returns_df, period)

    bm = compute_asset_metrics(br_filt, risk_free_rate=st.session_state["risk_free_rate"])
    latest_nifty = float(b_filt["Adj Close"].iloc[-1]) if not b_filt.empty else 0.0
    prev_nifty = float(b_filt["Adj Close"].iloc[0]) if len(b_filt) > 1 else latest_nifty
    abs_chg = latest_nifty - prev_nifty

    # Current regime label
    reg_df = detect_regimes_rule_based(bench_df)
    current_regime = str(reg_df["Regime_Rule"].iloc[-1]) if not reg_df.empty else "Sideways"
    regime_kind = {"Bull": "pos", "Bear": "neg", "High-Volatility": "warn"}.get(current_regime, "neutral")

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            f"NIFTY 50 ({period})",
            f"{latest_nifty:,.1f}",
            f"{abs_chg:+,.1f} ({format_pct(bm['total_return'], signed=True)})",
            "pos" if bm["total_return"] >= 0 else "neg",
            help_key="CAGR",
        )
    with c2:
        render_kpi_card(
            "Market Volatility",
            format_pct(bm["annual_volatility"]),
            f"Max DD: {format_pct(bm['max_drawdown'])}",
            "warn" if bm["annual_volatility"] > 0.18 else "neutral",
            help_key="Volatility",
        )
    with c3:
        render_kpi_card(
            "Detected Market Trend",
            current_regime,
            f"Sharpe: {bm['sharpe_ratio']:.2f}",
            regime_kind,
        )
    with c4:
        render_kpi_card(
            "Available Stocks",
            f"{len(bundle['available_symbols'])}/{manifest.get('total_constituents', 50)}",
            f"{len(set(sector_map.values()))} sectors",
            "neutral",
        )
    with c5:
        n_rows = manifest.get("total_stock_rows", 0)
        render_kpi_card(
            "Dataset Coverage",
            f"{n_rows:,} rows",
            f"{len(b_filt)} sessions ({period})",
            "neutral",
        )

    st.markdown("")

    # Main charts: NIFTY 50 trend & Sector performance
    ch1, ch2 = st.columns([1.22, 1.0])
    with ch1:
        fig_n = go.Figure()
        fig_n.add_trace(
            go.Scatter(
                x=b_filt.index,
                y=b_filt["Adj Close"],
                mode="lines",
                name="NIFTY 50",
                line=dict(color=t["accent"], width=2.0),
                fill="tozeroy",
                fillcolor=t["accent_soft"],
            )
        )
        if len(b_filt) >= 50:
            fig_n.add_trace(
                go.Scatter(
                    x=b_filt.index,
                    y=b_filt["Adj Close"].rolling(50).mean(),
                    mode="lines",
                    name="MA50",
                    line=dict(color=t["warning"], width=1.3, dash="dash"),
                )
            )
        if len(b_filt) >= 200:
            fig_n.add_trace(
                go.Scatter(
                    x=b_filt.index,
                    y=b_filt["Adj Close"].rolling(200).mean(),
                    mode="lines",
                    name="MA200",
                    line=dict(color=t["muted"], width=1.3, dash="dot"),
                )
            )
        style_plotly_fig(fig_n, height=430, title=f"NIFTY 50 Index Performance ({period})", y_title="Index Level")
        st.plotly_chart(fig_n, width="stretch")

    # Compute stock period returns for gainers/losers & sector bar chart
    stock_perf = []
    for sym in bundle["available_symbols"]:
        if sym not in pm_filt.columns:
            continue
        s = pm_filt[sym].dropna()
        if len(s) < 2:
            continue
        ret = float(s.iloc[-1] / s.iloc[0] - 1.0)
        vol = float(rt_filt[sym].dropna().std() * np.sqrt(config.TRADING_DAYS_PER_YEAR)) if sym in rt_filt.columns and rt_filt[sym].notna().sum() > 5 else 0.0
        stock_perf.append({
            "Symbol": sym,
            "Company": company_map.get(sym, sym),
            "Sector": sector_map.get(sym, "Other"),
            "Price": float(s.iloc[-1]),
            "Return": ret,
            "Volatility": vol,
        })
    perf_df = pd.DataFrame(stock_perf)

    def _short_sector(name: str) -> str:
        aliases = {
            "Automobile and Auto Components": "Auto & Comp.",
            "Fast Moving Consumer Goods": "FMCG",
            "Oil Gas & Consumable Fuels": "Oil & Gas",
            "Information Technology": "IT Services",
            "Construction Materials": "Const. Mat.",
            "Telecommunication": "Telecom",
            "Financial Services": "Financials",
            "Consumer Durables": "Cons. Dur.",
            "Consumer Services": "Cons. Svc.",
            "Debt & Government Bonds": "Debt / G-Sec",
            "Index & Global ETFs": "Index ETFs",
            "Gold & Precious Metals": "Gold & Silver",
        }
        return aliases.get(name, name)

    with ch2:
        if not perf_df.empty:
            sec_df = perf_df.groupby("Sector", as_index=False)["Return"].mean().sort_values("Return", ascending=True)
            sec_df["Short_Sector"] = sec_df["Sector"].map(_short_sector)
            sec_df["Return_Pct"] = sec_df["Return"] * 100.0
            colors = [t["positive"] if v >= 0 else t["negative"] for v in sec_df["Return_Pct"]]
            min_x = float(sec_df["Return_Pct"].min())
            max_x = float(sec_df["Return_Pct"].max())
            span = max(max_x - min_x, 10.0)
            pad_left = min(0.0, min_x) - max(14.0, span * 0.30)
            pad_right = max(0.0, max_x) + max(14.0, span * 0.30)
            fig_s = go.Figure(
                go.Bar(
                    x=sec_df["Return_Pct"],
                    y=sec_df["Short_Sector"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:+.1f}%" for v in sec_df["Return_Pct"]],
                    textposition="outside",
                    textfont=dict(size=9.5, color=t["text_secondary"], family="JetBrains Mono, monospace"),
                    cliponaxis=True,
                )
            )
            style_plotly_fig(fig_s, height=430, title=f"Equal-Weighted Sector Returns ({period})", x_title="Avg Return (%)")
            fig_s.update_xaxes(range=[pad_left, pad_right])
            fig_s.update_yaxes(automargin=True, tickfont=dict(size=10, family="Inter, sans-serif", color=t["muted"]))
            fig_s.update_layout(hovermode="closest", margin=dict(l=110, r=28, t=46, b=46), showlegend=False)
            st.plotly_chart(fig_s, width="stretch", theme=None)

    # Top Gainers & Losers
    g_col, l_col = st.columns(2)
    with g_col:
        st.subheader(f"Top Historical Gainers ({period})")
        if not perf_df.empty:
            top_g = perf_df.sort_values("Return", ascending=False).head(7).copy()
            top_g["Sector"] = top_g["Sector"].map(_short_sector)
            top_g["Price"] = top_g["Price"].map(lambda v: format_inr(v, 0))
            top_g["Return"] = top_g["Return"].map(lambda v: format_pct(v, 1, signed=True))
            top_g["Vol"] = top_g["Volatility"].map(lambda v: format_pct(v, 1))
            st.dataframe(
                top_g[["Symbol", "Sector", "Price", "Return", "Vol"]],
                width="stretch",
                hide_index=True,
            )
    with l_col:
        st.subheader(f"Top Historical Losers ({period})")
        if not perf_df.empty:
            top_l = perf_df.sort_values("Return", ascending=True).head(7).copy()
            top_l["Sector"] = top_l["Sector"].map(_short_sector)
            top_l["Price"] = top_l["Price"].map(lambda v: format_inr(v, 0))
            top_l["Return"] = top_l["Return"].map(lambda v: format_pct(v, 1, signed=True))
            top_l["Vol"] = top_l["Volatility"].map(lambda v: format_pct(v, 1))
            st.dataframe(
                top_l[["Symbol", "Sector", "Price", "Return", "Vol"]],
                width="stretch",
                hide_index=True,
            )

    # Recently Saved Portfolios & Benchmark Limitation Note
    st.subheader("Recently Saved Portfolios")
    saved_df = list_portfolios(user_key=st.session_state["user_key"])
    if saved_df.empty:
        st.info("No saved portfolios yet. Visit **Portfolio Builder** or **Portfolio Optimisation** to create and save one.")
    else:
        disp = saved_df.head(5)[["id", "name", "strategy", "risk_profile", "initial_capital", "expected_return", "sharpe_ratio", "health_score", "updated_at"]].copy()
        disp["initial_capital"] = disp["initial_capital"].map(lambda v: format_inr(v, 0))
        disp["expected_return"] = disp["expected_return"].map(lambda v: format_pct(v) if pd.notna(v) else "N/A")
        disp["sharpe_ratio"] = disp["sharpe_ratio"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "N/A")
        disp["health_score"] = disp["health_score"].map(lambda v: f"{v:.1f}/100" if pd.notna(v) else "N/A")
        disp["updated_at"] = disp["updated_at"].str.slice(0, 16).str.replace("T", " ")
        disp.columns = ["ID", "Name", "Strategy", "Risk Profile", "Capital", "Est. Return", "Sharpe", "Health Score", "Updated (UTC)"]
        st.dataframe(disp, width="stretch", hide_index=True)

    with st.expander("Benchmark & Data Freshness Notes"):
        st.markdown(f"- **Benchmark Symbol:** `{manifest.get('benchmark_symbol', '^NSEI')}` ({manifest.get('benchmark_type', '')})")
        st.markdown(f"- **TRI Disclosure:** {manifest.get('benchmark_note', '')}")
        st.markdown(f"- **Last Updated (UTC):** `{manifest.get('last_updated_utc', 'N/A')}`")
        st.markdown(f"- **Survivorship Bias:** {manifest.get('survivorship_bias_note', '')}")

    render_disclaimer()
