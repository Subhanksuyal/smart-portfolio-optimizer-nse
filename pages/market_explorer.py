"""Page 2: Market Explorer — searchable NIFTY 50 universe table, sector breakdown, risk-return map."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from modules.formatters import format_inr, format_pct
from modules.preprocessing import filter_by_period
from modules.risk_analysis import compute_asset_metrics
from modules.ui_components import (
    CHART_COLORS,
    render_disclaimer,
    render_page_header,
    style_plotly_fig,
)


def render(bundle: Dict) -> None:
    render_page_header(
        "Market Explorer",
        "Search, filter, and compare NIFTY 50 stocks, extended NSE equities, Gold & Silver ETFs, Debt/G-Sec ETFs, and Index/Global ETFs.",
        badge="Multi-Asset Screener",
    )

    stocks_df = bundle["stocks_df"]
    price_matrix = bundle["price_matrix"]
    returns_df = bundle["returns_df"]
    bench_rets = bundle["bench_returns"]
    sector_map = bundle["sector_map"]
    company_map = bundle["company_map"]
    asset_class_map = bundle.get("asset_class_map", {})

    c0, c1, c2, c3, c4 = st.columns([1.6, 1.0, 1.6, 1.4, 1.1])
    with c0:
        all_classes = sorted(set(asset_class_map.values()))
        sel_classes = st.multiselect("Asset Class", options=all_classes, default=[], placeholder="All classes", key="me_classes")
    with c1:
        period = st.selectbox("Period", options=list(config.PERIOD_MAP.keys()), index=3, key="me_period")
    with c2:
        all_sectors = sorted(set(sector_map.values()))
        sel_sectors = st.multiselect("Filter Sectors", options=all_sectors, default=[], key="me_sectors")
    with c3:
        search = st.text_input("Search Symbol / Name", placeholder="e.g. GOLD, HDFC, HAL...", key="me_search").strip().lower()
    with c4:
        sort_by = st.selectbox("Sort By", ["CAGR", "Total Return", "Sharpe Ratio", "Volatility", "Max Drawdown", "Beta"], key="me_sort")

    pm_f = filter_by_period(price_matrix, period)
    rt_f = filter_by_period(returns_df, period)
    br_f = filter_by_period(bench_rets, period)
    rf = st.session_state["risk_free_rate"]

    rows = []
    for sym in bundle["available_symbols"]:
        sec = sector_map.get(sym, "Other")
        comp = company_map.get(sym, sym)
        ac = asset_class_map.get(sym, "NIFTY 50 Equity")
        if sel_classes and ac not in sel_classes:
            continue
        if sel_sectors and sec not in sel_sectors:
            continue
        if search and (search not in sym.lower() and search not in comp.lower() and search not in sec.lower()):
            continue
        if sym not in rt_f.columns:
            continue
        sr = rt_f[sym].dropna()
        if len(sr) < 5:
            continue
        m = compute_asset_metrics(sr, br_f, risk_free_rate=rf)
        latest_p = float(pm_f[sym].dropna().iloc[-1]) if sym in pm_f.columns and not pm_f[sym].dropna().empty else 0.0
        vol_rows = stocks_df[stocks_df["Symbol"] == sym].tail(30)
        avg_vol = float(vol_rows["Volume"].mean()) if not vol_rows.empty else 0.0
        rows.append({
            "Symbol": sym,
            "Asset Class": ac,
            "Company": comp,
            "Sector": sec,
            "Latest Price": latest_p,
            "Total Return": m["total_return"],
            "CAGR": m["cagr"],
            "Volatility": m["annual_volatility"],
            "Sharpe Ratio": m["sharpe_ratio"],
            "Beta": m["beta"],
            "Max Drawdown": m["max_drawdown"],
            "Avg Vol (30D)": avg_vol,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        st.warning("No stocks match your current filters.")
        return

    ascending = sort_by in ("Volatility",)
    df = df.sort_values(sort_by, ascending=ascending, na_position="last").reset_index(drop=True)

    # Risk vs Return interactive scatter plot
    col_sc, col_pie = st.columns([3, 2])
    with col_sc:
        fig_sc = px.scatter(
            df,
            x=df["Volatility"] * 100,
            y=df["CAGR"] * 100,
            color="Sector",
            hover_name="Symbol",
            hover_data={"Company": True, "Sharpe Ratio": ":.2f", "Max Drawdown": ":.1%"},
            size=np.clip((df["Sharpe Ratio"].fillna(0) + 1.0) * 8, 6, 26),
            color_discrete_sequence=CHART_COLORS,
        )
        style_plotly_fig(fig_sc, height=390, title=f"Risk vs Return Universe Map ({period})", x_title="Annualised Volatility (%)", y_title="CAGR / Ann. Return (%)")
        fig_sc.update_layout(hovermode="closest")
        st.plotly_chart(fig_sc, width="stretch")

    with col_pie:
        sec_counts = df["Sector"].value_counts().reset_index()
        sec_counts.columns = ["Sector", "Stocks"]
        fig_pie = px.pie(sec_counts, names="Sector", values="Stocks", hole=0.45, color_discrete_sequence=CHART_COLORS)
        style_plotly_fig(fig_pie, height=390, title=f"Sector Distribution ({len(df)} stocks)")
        fig_pie.update_traces(textposition="inside", textinfo="percent")
        fig_pie.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.18))
        st.plotly_chart(fig_pie, width="stretch")

    # Formatted Explorer Table
    st.subheader(f"Multi-Asset Table ({len(df)} assets)")
    disp = df.copy()
    disp["Latest Price"] = disp["Latest Price"].map(lambda v: format_inr(v, 2))
    disp["Total Return"] = disp["Total Return"].map(lambda v: format_pct(v, 2, signed=True))
    disp["CAGR"] = disp["CAGR"].map(lambda v: format_pct(v, 2, signed=True))
    disp["Volatility"] = disp["Volatility"].map(lambda v: format_pct(v, 1))
    disp["Sharpe Ratio"] = disp["Sharpe Ratio"].map(lambda v: f"{v:.2f}")
    disp["Beta"] = disp["Beta"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "N/A")
    disp["Max Drawdown"] = disp["Max Drawdown"].map(lambda v: format_pct(v, 1))
    disp["Avg Vol (30D)"] = disp["Avg Vol (30D)"].map(lambda v: f"{v:,.0f}")
    st.dataframe(disp, width="stretch", hide_index=True)

    # Data quality summary expander
    qr = bundle["quality_report"]
    with st.expander("Data Quality & Validation Report"):
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Cleaned Rows", f"{qr.get('cleaned_rows', 0):,}")
        q2.metric("Duplicates Removed", f"{qr.get('duplicates_removed', 0)}")
        q3.metric("Invalid Prices Removed", f"{qr.get('invalid_price_rows_removed', 0)}")
        q4.metric("OHLC Cells Imputed", f"{qr.get('ohlc_cells_imputed', 0)}")
        if qr.get("short_history_symbols"):
            st.caption(f"Stocks with < 252 trading days (recent listings): {', '.join(qr['short_history_symbols'])}")
        if qr.get("extreme_move_warnings"):
            st.caption(f"Extreme single-day moves flagged (>60%, e.g. corporate actions/splits): {len(qr['extreme_move_warnings'])} events.")

    render_disclaimer()
