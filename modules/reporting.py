"""CSV and PDF report generation module using ReportLab."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import config
from modules.formatters import format_inr, format_pct


def df_to_csv_bytes(df: pd.DataFrame, header_comments: Optional[List[str]] = None) -> bytes:
    """Export DataFrame to UTF-8 CSV bytes with optional metadata header comment lines."""
    buf = io.StringIO()
    if header_comments:
        for line in header_comments:
            buf.write(f"# {line}\n")
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def build_risk_summary_df(metrics: Dict, diversification: Dict, manifest: Dict, strategy: str) -> pd.DataFrame:
    """Flatten risk & performance metrics into an exportable key-value DataFrame."""
    rows = [
        ("Strategy", strategy),
        ("Universe", manifest.get("universe", "NIFTY 50")),
        ("Dataset Start", manifest.get("actual_min_date", "")),
        ("Dataset End", manifest.get("actual_max_date", "")),
        ("Data Source", manifest.get("price_data_source", "Yahoo Finance (yfinance)")),
        ("Total Return", format_pct(metrics.get("total_return"))),
        ("CAGR", format_pct(metrics.get("cagr"))),
        ("Annualised Return", format_pct(metrics.get("annual_return"))),
        ("Annualised Volatility", format_pct(metrics.get("annual_volatility"))),
        ("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.3f}"),
        ("Sortino Ratio", f"{metrics.get('sortino_ratio', 0):.3f}"),
        ("Beta vs NIFTY 50", f"{metrics.get('beta', float('nan')):.3f}" if pd.notna(metrics.get("beta")) else "N/A"),
        ("Alpha (Annualised)", format_pct(metrics.get("alpha")) if pd.notna(metrics.get("alpha")) else "N/A"),
        ("Maximum Drawdown", format_pct(metrics.get("max_drawdown"))),
        ("Daily VaR (95%)", format_pct(metrics.get("var_95"))),
        ("Daily CVaR (95%)", format_pct(metrics.get("cvar_95"))),
        ("Stock HHI (0-10000)", f"{diversification.get('hhi_stock', 0):.1f}"),
        ("Effective N", f"{diversification.get('effective_n', 0):.2f}"),
        ("Max Sector Exposure", format_pct(diversification.get("max_sector_weight"))),
        ("Diversification Ratio", f"{diversification.get('diversification_ratio', 1):.3f}"),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


from xml.sax.saxutils import escape as _xml_escape


def _esc(val: object) -> str:
    return _xml_escape(str(val if val is not None else ""))


def _pdf_inr(val: Optional[float], decimals: int = 0) -> str:
    """Format INR for standard ReportLab Helvetica fonts (which lack the ₹ glyph)."""
    return format_inr(val, decimals=decimals).replace("₹", "Rs. ")


def generate_pdf_report(
    portfolio_name: str,
    strategy: str,
    capital: float,
    allocations_df: pd.DataFrame,
    metrics: Dict,
    diversification: Dict,
    health_score: Optional[Dict],
    manifest: Dict,
    assumptions_text: str = "",
    backtest_summary_df: Optional[pd.DataFrame] = None,
) -> bytes:
    """Generate a clean, structured academic PDF Portfolio Analysis Report."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title=f"{config.APP_NAME} - {portfolio_name}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleCustom", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0f172a"), spaceAfter=4)
    subtitle_style = ParagraphStyle("SubCustom", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=10)
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#0f766e"), spaceBefore=10, spaceAfter=5)
    body_style = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=8.8, leading=12.5, textColor=colors.HexColor("#1e293b"))
    small_style = ParagraphStyle("SmallCustom", parent=styles["Normal"], fontSize=7.5, leading=10.5, textColor=colors.HexColor("#64748b"))

    story = []
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story.append(Paragraph(_esc(config.APP_NAME), title_style))
    story.append(Paragraph(
        f"Portfolio Analysis Report &nbsp;|&nbsp; <b>{_esc(portfolio_name)}</b> &nbsp;|&nbsp; Generated: {_esc(generated_at)}",
        subtitle_style,
    ))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#0f766e"), spaceAfter=8))

    # Overview metadata table
    meta_rows = [
        ["Strategy", strategy, "Initial Capital", _pdf_inr(capital, decimals=0)],
        ["Universe", manifest.get("universe", "NIFTY 50"), "Effective/Fetch Date", manifest.get("effective_date", "N/A")],
        ["Dataset Range", f"{manifest.get('actual_min_date', 'N/A')} to {manifest.get('actual_max_date', 'N/A')}", "Benchmark", manifest.get("benchmark_symbol", "^NSEI")],
        ["Source", "NSE / Yahoo Finance (yfinance)", "Health Score", f"{health_score['total_score']:.1f}/100 ({health_score['grade']})" if health_score else "N/A"],
    ]
    meta_tbl = Table(meta_rows, colWidths=[3.0 * cm, 5.8 * cm, 3.0 * cm, 5.8 * cm])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f1f5f9")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(meta_tbl)

    # Risk & Return Summary
    story.append(Paragraph("1. Portfolio Performance &amp; Risk Summary", h2_style))
    m_rows = [
        ["Metric", "Value", "Metric", "Value"],
        ["Expected / Ann. Return", format_pct(metrics.get("annual_return")), "Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.2f}"],
        ["Annualised Volatility", format_pct(metrics.get("annual_volatility")), "Sortino Ratio", f"{metrics.get('sortino_ratio', 0):.2f}"],
        ["Maximum Drawdown", format_pct(metrics.get("max_drawdown")), "Daily VaR (95%)", format_pct(metrics.get("var_95"))],
        ["Beta vs NIFTY 50", f"{metrics.get('beta', float('nan')):.2f}" if pd.notna(metrics.get("beta")) else "N/A", "Daily CVaR (95%)", format_pct(metrics.get("cvar_95"))],
        ["Effective Holdings (N)", f"{diversification.get('effective_n', 0):.2f}", "Max Sector Weight", format_pct(diversification.get("max_sector_weight"))],
    ]
    m_tbl = Table(m_rows, colWidths=[4.8 * cm, 4.0 * cm, 4.8 * cm, 4.0 * cm])
    m_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(m_tbl)

    # Recommended Holdings
    story.append(Paragraph("2. Recommended Portfolio Allocation", h2_style))
    if allocations_df is not None and not allocations_df.empty:
        max_pdf_rows = 30
        h_rows = [["Symbol", "Sector", "Weight %", "Alloc. (INR)", "Price (INR)", "Shares", "Risk %"]]
        for r in allocations_df.head(max_pdf_rows).to_dict(orient="records"):
            h_rows.append([
                str(r.get("Symbol", "")),
                str(r.get("Sector", ""))[:22],
                f"{float(r.get('Weight', 0)) * 100:.2f}%",
                _pdf_inr(r.get("Allocated_Amount", 0), decimals=0),
                f"{float(r.get('Latest_Price', 0)):,.1f}",
                str(int(r.get("Whole_Shares", 0))),
                f"{float(r.get('Risk_Contribution_Pct', 0)) * 100:.1f}%",
            ])
        h_tbl = Table(h_rows, colWidths=[2.6 * cm, 4.5 * cm, 2.0 * cm, 2.9 * cm, 2.1 * cm, 1.5 * cm, 2.0 * cm])
        h_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("FONTSIZE", (0, 0), (-1, -1), 7.6),
            ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(h_tbl)
        if len(allocations_df) > max_pdf_rows:
            story.append(Paragraph(
                f"<i>Note: Showing top {max_pdf_rows} of {len(allocations_df)} holdings. Export Allocation CSV for the complete table.</i>",
                small_style,
            ))
    else:
        story.append(Paragraph("No holdings available.", body_style))

    # Optional Health Score breakdown
    if health_score:
        story.append(Paragraph("3. Portfolio Health Score Breakdown (Analytical Metric)", h2_style))
        story.append(Paragraph(
            f"<b>Overall Score: {health_score['total_score']:.1f} / 100 ({_esc(health_score['grade'])})</b>. "
            f"{_esc(health_score['formula_text'])}",
            body_style,
        ))
        story.append(Spacer(1, 4))
        hs_rows = [["Component", "Weight", "Score / 100", "Basis"]]
        for k, w in health_score["component_weights"].items():
            hs_rows.append([
                str(k),
                f"{w*100:.0f}%",
                f"{health_score['sub_scores'][k]:.1f}",
                str(health_score["explanations"][k]),
            ])
        hs_tbl = Table(hs_rows, colWidths=[4.2 * cm, 1.8 * cm, 2.3 * cm, 9.3 * cm])
        hs_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.6),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(hs_tbl)

    # Optional Backtest Comparison
    if backtest_summary_df is not None and not backtest_summary_df.empty:
        story.append(Paragraph("4. Historical Walk-Forward Backtest Summary", h2_style))
        b_rows = [["Strategy", "Net Ret.", "CAGR", "Vol.", "Sharpe", "Max DD", "Txn Cost (Rs.)"]]
        for r in backtest_summary_df.to_dict(orient="records"):
            b_rows.append([
                str(r.get("Strategy", "")),
                format_pct(r.get("Net_Return")),
                format_pct(r.get("CAGR_Net")),
                format_pct(r.get("Volatility")),
                f"{float(r.get('Sharpe_Net', 0)):.2f}",
                format_pct(r.get("Max_Drawdown")),
                f"{float(r.get('Total_Txn_Costs', 0)):,.0f}",
            ])
        b_tbl = Table(b_rows, colWidths=[4.6 * cm, 2.1 * cm, 2.0 * cm, 2.0 * cm, 1.9 * cm, 2.1 * cm, 2.9 * cm])
        b_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.6),
            ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(b_tbl)

    # Assumptions & Limitations
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cbd5e1"), spaceAfter=5))
    story.append(Paragraph("Assumptions, Benchmark Notes &amp; Disclaimers", ParagraphStyle("DiscTitle", parent=styles["Normal"], fontSize=8.5, fontName="Helvetica-Bold", textColor=colors.HexColor("#334155"))))
    if assumptions_text:
        story.append(Paragraph(_esc(assumptions_text), small_style))
    if manifest.get("benchmark_note"):
        story.append(Paragraph(_esc(manifest.get("benchmark_note", "")), small_style))
    if manifest.get("survivorship_bias_note"):
        story.append(Paragraph(_esc(manifest.get("survivorship_bias_note", "")), small_style))
    story.append(Spacer(1, 3))
    story.append(Paragraph(_esc(config.DISCLAIMER_TEXT), small_style))

    doc.build(story)
    return buffer.getvalue()
