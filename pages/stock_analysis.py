"""Page 3: Individual Stock Analysis & Multi-Stock Benchmark Comparison."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import config
from modules.formatters import format_inr, format_pct
from modules.preprocessing import filter_by_period, filter_long_by_period
from modules.return_estimation import compute_technical_indicators
from modules.risk_analysis import compute_asset_metrics
from modules.ui_components import (
    CHART_COLORS,
    get_theme_tokens,
    render_disclaimer,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)


def render(bundle: Dict) -> None:
    render_page_header(
        "Stock Analysis",
        "Deep-dive technical indicators (MA20/50/200, RSI, MACD), candlestick chart, risk metrics, and multi-stock benchmark comparison.",
        badge="Technical & Risk",
    )

    stocks_df = bundle["stocks_df"]
    price_matrix = bundle["price_matrix"]
    returns_df = bundle["returns_df"]
    bench_rets = bundle["bench_returns"]
    company_map = bundle["company_map"]
    sector_map = bundle["sector_map"]
    available = bundle["available_symbols"]
    t = get_theme_tokens()

    tab1, tab2 = st.tabs(["Single Asset Analysis", "Compare Assets vs NIFTY 50"])

    with tab1:
        # Live On-Demand Lookup for ANY ticker (not limited to cached list!)
        with st.expander("Search any stock, ETF, or commodity live (Yahoo Finance)", expanded=False):
            st.caption(
                "Type any NSE ticker (e.g. `GOLDBEES`, `SILVERBEES`, `SUZLON`, `YESBANK`, `ZOMATO`, `RVNL`), "
                "BSE ticker (`TCS.BO`), or global commodity/stock (`GC=F` Gold Futures, `SI=F` Silver, `AAPL`, `MSFT`)."
            )
            lc1, lc2, lc3 = st.columns([2.2, 1.0, 1.0])
            live_input = lc1.text_input("Live Ticker Symbol", placeholder="e.g. SUZLON, GOLDBEES, AAPL, GC=F", key="sa_live_sym")
            with lc2:
                st.write("")
                st.write("")
                fetch_btn = st.button("Fetch Live", type="primary", width="stretch", key="sa_live_fetch")
            with lc3:
                st.write("")
                st.write("")
                clear_btn = st.button("Back to Cached", width="stretch", key="sa_live_clear")

            if clear_btn:
                st.session_state.pop("sa_live_data", None)
                st.rerun()

            if fetch_btn and live_input.strip():
                from modules.data_collection import fetch_live_ticker_data
                with st.spinner(f"Fetching 5Y history for '{live_input.strip().upper()}' from Yahoo Finance..."):
                    ldf, lmeta = fetch_live_ticker_data(live_input.strip(), years=config.HISTORY_YEARS)
                if ldf.empty:
                    st.error(lmeta.get("error", "Ticker not found."))
                else:
                    st.session_state["sa_live_data"] = {"df": ldf, "meta": lmeta}
                    st.success(f"Loaded **{lmeta['company_name']}** (`{lmeta['yf_ticker']}`) — {lmeta['rows']} daily rows ({lmeta['first_date']} → {lmeta['last_date']}).")

            live_obj = st.session_state.get("sa_live_data")
            if live_obj:
                if st.button(f"Add '{live_obj['meta']['symbol']}' to Cached Multi-Asset Universe", key="sa_live_save"):
                    from modules.data_collection import append_asset_to_cache
                    ok_add = append_asset_to_cache(live_obj["df"], live_obj["meta"])
                    if ok_add:
                        st.cache_data.clear()
                        st.session_state["data_cache_version"] = f"added_{live_obj['meta']['symbol']}_{live_obj['meta']['rows']}"
                        st.session_state.pop("sa_live_data", None)
                        st.success(f"Added **{live_obj['meta']['symbol']}** to cache! It is now available in Market Explorer, Portfolio Builder, Optimiser, and Backtester.")
                        st.rerun()

        asset_class_map = bundle.get("asset_class_map", {})
        c1, c2, c3 = st.columns([2.2, 1.4, 1.4])
        live_obj = st.session_state.get("sa_live_data")
        if live_obj:
            sym = live_obj["meta"]["symbol"]
            comp_label = live_obj["meta"]["company_name"]
            sec_label = live_obj["meta"]["sector"]
            yf_label = live_obj["meta"]["yf_ticker"]
            curr_sym = "₹" if live_obj["meta"].get("currency", "INR") == "INR" else f"{live_obj['meta'].get('currency')} "
            with c1:
                st.info(f"Viewing Live Lookup: **{sym}** — {comp_label} (`{yf_label}`)")
            raw_sym = live_obj["df"].sort_values("Date").copy()
        else:
            with c1:
                default_idx = available.index("GOLDBEES") if "GOLDBEES" in available else (available.index("RELIANCE") if "RELIANCE" in available else 0)
                sym = st.selectbox(
                    f"Select Asset ({len(available)} cached: Stocks, Gold, Silver, ETFs)",
                    options=available,
                    index=default_idx,
                    format_func=lambda s: f"{s} — {company_map.get(s, s)} [{asset_class_map.get(s, 'Equity')}]",
                    key="sa_symbol",
                )
            comp_label = company_map.get(sym, sym)
            sec_label = sector_map.get(sym, "Other")
            yf_label = f"{sym}.NS"
            curr_sym = "₹"
            raw_sym = stocks_df[stocks_df["Symbol"] == sym].sort_values("Date").copy()

        with c2:
            period = st.selectbox("Period", list(config.PERIOD_MAP.keys()), index=3, key="sa_period")
        with c3:
            chart_type = st.selectbox("Price Chart Type", ["Candlestick", "Adjusted Close Line"], key="sa_ctype")

        if raw_sym.empty:
            st.warning(f"No data available for {sym}.")
            return

        # Compute indicators on FULL history first so MA200/RSI/MACD are warmed up!
        tech_full = compute_technical_indicators(raw_sym)
        tech_full = tech_full.set_index("Date")
        tech = filter_by_period(tech_full, period)

        if live_obj:
            sr_filt = filter_by_period(tech_full["Daily_Return"].dropna(), period)
        else:
            sr_filt = filter_by_period(returns_df[sym].dropna(), period) if sym in returns_df.columns else pd.Series(dtype=float)
        br_filt = filter_by_period(bench_rets, period)
        m = compute_asset_metrics(sr_filt, br_filt, risk_free_rate=st.session_state["risk_free_rate"])

        latest_close = float(tech["Close"].iloc[-1])
        latest_adj = float(tech["Adj Close"].iloc[-1])
        latest_rsi = float(tech["RSI14"].iloc[-1]) if pd.notna(tech["RSI14"].iloc[-1]) else 50.0
        rsi_tag = "Overbought" if latest_rsi > 70 else ("Oversold" if latest_rsi < 30 else "Neutral")

        st.markdown(f"**{comp_label}** (`{yf_label}`) &nbsp;|&nbsp; Sector: **{sec_label}**")

        def _fmt_px(v: float) -> str:
            return format_inr(v, 2) if curr_sym == "₹" else f"{curr_sym}{v:,.2f}"

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        with k1:
            render_kpi_card("Latest Close", _fmt_px(latest_close), f"Adj: {_fmt_px(latest_adj)}")
        with k2:
            render_kpi_card(f"Return ({period})", format_pct(m["total_return"], 2, signed=True), f"CAGR: {format_pct(m['cagr'], 1)}", "pos" if m["total_return"] >= 0 else "neg", "CAGR")
        with k3:
            render_kpi_card("Ann. Volatility", format_pct(m["annual_volatility"], 1), f"Max DD: {format_pct(m['max_drawdown'], 1)}", "warn" if m["annual_volatility"] > 0.25 else "neutral", "Volatility")
        with k4:
            render_kpi_card("Sharpe / Sortino", f"{m['sharpe_ratio']:.2f}", f"Sortino: {m['sortino_ratio']:.2f}", "pos" if m["sharpe_ratio"] > 0.5 else "neutral", "Sharpe Ratio")
        with k5:
            beta_str = f"{m['beta']:.2f}" if pd.notna(m["beta"]) else "N/A"
            render_kpi_card("Beta vs NIFTY", beta_str, f"Alpha: {format_pct(m['alpha'])}" if pd.notna(m["alpha"]) else "", "neutral", "Beta")
        with k6:
            render_kpi_card("RSI (14)", f"{latest_rsi:.1f}", rsi_tag, "warn" if latest_rsi > 70 or latest_rsi < 30 else "neutral", "RSI")

        # Main price + MAs + Volume subplot
        show_mas = st.multiselect("Overlay Indicators", ["MA20", "MA50", "MA200", "Bollinger Bands"], default=["MA20", "MA50", "MA200"], key="sa_overlays")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.74, 0.26])

        if chart_type == "Candlestick":
            fig.add_trace(
                go.Candlestick(
                    x=tech.index,
                    open=tech["Open"], high=tech["High"], low=tech["Low"], close=tech["Close"],
                    name=sym,
                    increasing_line_color=t["positive"],
                    decreasing_line_color=t["negative"],
                ),
                row=1, col=1,
            )
        else:
            fig.add_trace(
                go.Scatter(x=tech.index, y=tech["Adj Close"], mode="lines", name=f"{sym} Adj Close", line=dict(color=t["accent"], width=2.2)),
                row=1, col=1,
            )

        ma_styles = {
            "MA20": ("#3b82f6", 1.3),
            "MA50": ("#f59e0b", 1.5),
            "MA200": ("#8b5cf6", 1.7),
        }
        for ma, (colr, w) in ma_styles.items():
            if ma in show_mas:
                fig.add_trace(go.Scatter(x=tech.index, y=tech[ma], mode="lines", name=ma, line=dict(color=colr, width=w)), row=1, col=1)

        if "Bollinger Bands" in show_mas:
            fig.add_trace(go.Scatter(x=tech.index, y=tech["BB_Upper"], mode="lines", name="BB Upper", line=dict(color="#64748b", width=1, dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=tech.index, y=tech["BB_Lower"], mode="lines", name="BB Lower", line=dict(color="#64748b", width=1, dash="dot"), fill="tonexty", fillcolor="rgba(100,116,139,0.08)"), row=1, col=1)

        vol_colors = [t["positive"] if c >= o else t["negative"] for c, o in zip(tech["Close"], tech["Open"])]
        fig.add_trace(go.Bar(x=tech.index, y=tech["Volume"], name="Volume", marker_color=vol_colors, opacity=0.7), row=2, col=1)
        style_plotly_fig(fig, height=500, title=f"{sym} Price Action & Volume ({period})")
        fig.update_layout(xaxis_rangeslider_visible=False)
        fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)
        st.plotly_chart(fig, width="stretch")

        # RSI & MACD side by side
        r_col, m_col = st.columns(2)
        with r_col:
            fig_rsi = go.Figure()
            fig_rsi.add_trace(go.Scatter(x=tech.index, y=tech["RSI14"], mode="lines", name="RSI(14)", line=dict(color="#06b6d4", width=2)))
            fig_rsi.add_hline(y=70, line_dash="dash", line_color=t["negative"], annotation_text="70 Overbought")
            fig_rsi.add_hline(y=30, line_dash="dash", line_color=t["positive"], annotation_text="30 Oversold")
            style_plotly_fig(fig_rsi, height=290, title="RSI (14-Day Momentum)", y_title="RSI")
            fig_rsi.update_yaxes(range=[0, 100])
            st.plotly_chart(fig_rsi, width="stretch")

        with m_col:
            fig_macd = go.Figure()
            fig_macd.add_trace(go.Bar(x=tech.index, y=tech["MACD_Hist"], name="Histogram", marker_color=[t["positive"] if v >= 0 else t["negative"] for v in tech["MACD_Hist"].fillna(0)]))
            fig_macd.add_trace(go.Scatter(x=tech.index, y=tech["MACD"], mode="lines", name="MACD", line=dict(color="#3b82f6", width=1.8)))
            fig_macd.add_trace(go.Scatter(x=tech.index, y=tech["MACD_Signal"], mode="lines", name="Signal", line=dict(color="#f59e0b", width=1.5)))
            style_plotly_fig(fig_macd, height=290, title="MACD (12, 26, 9)", y_title="MACD")
            st.plotly_chart(fig_macd, width="stretch")

        # Drawdown & Return distribution
        d_col, h_col = st.columns(2)
        with d_col:
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(x=tech.index, y=tech["Drawdown"] * 100, mode="lines", name="Drawdown %", line=dict(color=t["negative"], width=1.8), fill="tozeroy", fillcolor="rgba(244,63,94,0.16)"))
            style_plotly_fig(fig_dd, height=270, title="Historical Drawdown", y_title="Drawdown (%)")
            st.plotly_chart(fig_dd, width="stretch")

        with h_col:
            daily_r = tech["Daily_Return"].dropna() * 100
            fig_hist = go.Figure(go.Histogram(x=daily_r, nbinsx=45, marker_color=t["accent"], opacity=0.82, name="Daily Return %"))
            style_plotly_fig(fig_hist, height=270, title="Daily Return Distribution", x_title="Daily Return (%)", y_title="Frequency")
            fig_hist.update_layout(hovermode="closest")
            st.plotly_chart(fig_hist, width="stretch")

    with tab2:
        defaults = [s for s in ["HDFCBANK", "TCS", "RELIANCE", "GOLDBEES", "SILVERBEES"] if s in available]
        selected_multi = st.multiselect("Select Assets to Compare", options=available, default=defaults, max_selections=10, key="sa_compare_syms")
        comp_period = st.selectbox("Comparison Period", list(config.PERIOD_MAP.keys()), index=3, key="sa_comp_period")

        if not selected_multi:
            st.info("Select at least one stock to compare with NIFTY 50.")
            return

        pm_c = filter_by_period(price_matrix[selected_multi], comp_period)
        br_c = filter_by_period(bench_rets, comp_period)
        rt_c = filter_by_period(returns_df[selected_multi], comp_period)

        fig_cmp = go.Figure()
        for i, s in enumerate(selected_multi):
            ser = pm_c[s].dropna()
            if len(ser) < 2:
                continue
            norm = (ser / ser.iloc[0]) * 100.0
            fig_cmp.add_trace(go.Scatter(x=norm.index, y=norm, mode="lines", name=s, line=dict(color=CHART_COLORS[i % len(CHART_COLORS)], width=2)))

        if not br_c.empty:
            bnorm = (1.0 + br_c).cumprod() * 100.0
            fig_cmp.add_trace(go.Scatter(x=bnorm.index, y=bnorm, mode="lines", name="NIFTY 50", line=dict(color=t["text"], width=2.4, dash="dash")))

        style_plotly_fig(fig_cmp, height=430, title=f"Normalised Cumulative Performance (Base = 100, {comp_period})", y_title="Indexed Value")
        st.plotly_chart(fig_cmp, width="stretch")

        # Comparison metrics table
        comp_rows = []
        for s in selected_multi:
            m = compute_asset_metrics(rt_c[s].dropna(), br_c, risk_free_rate=st.session_state["risk_free_rate"])
            comp_rows.append({
                "Symbol": s,
                "Sector": sector_map.get(s, "Other"),
                "Total Return": format_pct(m["total_return"], 2, signed=True),
                "CAGR": format_pct(m["cagr"], 2, signed=True),
                "Volatility": format_pct(m["annual_volatility"], 1),
                "Sharpe": f"{m['sharpe_ratio']:.2f}",
                "Sortino": f"{m['sortino_ratio']:.2f}",
                "Beta": f"{m['beta']:.2f}" if pd.notna(m["beta"]) else "N/A",
                "Max DD": format_pct(m["max_drawdown"], 1),
                "VaR (95%)": format_pct(m["var_95"], 2),
            })
        bm = compute_asset_metrics(br_c, risk_free_rate=st.session_state["risk_free_rate"])
        comp_rows.append({
            "Symbol": "NIFTY 50",
            "Sector": "Benchmark Index",
            "Total Return": format_pct(bm["total_return"], 2, signed=True),
            "CAGR": format_pct(bm["cagr"], 2, signed=True),
            "Volatility": format_pct(bm["annual_volatility"], 1),
            "Sharpe": f"{bm['sharpe_ratio']:.2f}",
            "Sortino": f"{bm['sortino_ratio']:.2f}",
            "Beta": "1.00",
            "Max DD": format_pct(bm["max_drawdown"], 1),
            "VaR (95%)": format_pct(bm["var_95"], 2),
        })
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    render_disclaimer()
