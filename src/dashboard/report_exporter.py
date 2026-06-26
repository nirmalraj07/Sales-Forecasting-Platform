"""
Report Export Module
======================
Generates two downloadable report formats from a completed pipeline run:

  • Excel (.xlsx)  — multi-sheet workbook: summary, forecast, model metrics,
                     top products, business insights, anomalies
  • PDF (.pdf)     — executive summary report with KPIs, chart images,
                     model comparison table, and next-30-day forecast table

Both exporters accept plain Python dicts / DataFrames so they're decoupled
from the API and can be called from scripts or Celery tasks.
"""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import (
    PatternFill, Font, Alignment, Border, Side, GradientFill
)
from openpyxl.utils import get_column_letter
from openpyxl.chart import LineChart, Reference, BarChart

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, HRFlowable
)

from src.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── Colour constants ──────────────────────────────────────────────────────────
DARK_BG   = "1a1b26"
PANEL_BG  = "24283b"
BLUE      = "7aa2f7"
GREEN     = "9ece6a"
ORANGE    = "e0af68"
WHITE     = "c0caf5"
BORDER_C  = "3b4261"


# ═════════════════════════════════════════════════════════════════════════════
# Excel Export
# ═════════════════════════════════════════════════════════════════════════════

class ExcelReportExporter:
    """Builds a polished dark-themed Excel workbook from pipeline outputs."""

    def __init__(self):
        self.wb = Workbook()
        self.wb.remove(self.wb.active)   # delete default blank sheet

    # ── Public entry point ────────────────────────────────
    def export(
        self,
        summary: dict,
        forecast_df: pd.DataFrame,
        model_comparison: pd.DataFrame,
        top_products: pd.DataFrame,
        insights: dict,
        anomaly_df: pd.DataFrame | None = None,
        out_path: Path | None = None,
    ) -> Path:
        self._sheet_summary(summary)
        self._sheet_forecast(forecast_df)
        self._sheet_model_comparison(model_comparison)
        self._sheet_top_products(top_products)
        self._sheet_insights(insights)
        if anomaly_df is not None and len(anomaly_df):
            self._sheet_anomalies(anomaly_df)

        out_path = out_path or (
            settings.REPORTS_DIR / f"sales_forecast_report_{_ts()}.xlsx"
        )
        self.wb.save(out_path)
        logger.info(f"Excel report saved: {out_path}")
        return out_path

    # ── Sheets ────────────────────────────────────────────
    def _sheet_summary(self, summary: dict):
        ws = self._add_sheet("📊 Summary", tab_color=BLUE)
        ws.column_dimensions["A"].width = 30
        ws.column_dimensions["B"].width = 22

        _header_row(ws, 1, ["AI-Based Sales Forecasting System — Executive Summary"])
        ws.merge_cells("A1:B1")
        _style_cell(ws["A1"], bold=True, size=14, bg=DARK_BG, fg=WHITE)
        ws.row_dimensions[1].height = 30

        data = [
            ("Date Range", f"{summary.get('date_range', {}).get('start','')} → {summary.get('date_range', {}).get('end','')}"),
            ("Total Records", f"{summary.get('total_records', 0):,}"),
            ("Total Revenue", f"${summary.get('total_revenue', 0):,.2f}"),
            ("Total Units Sold", f"{summary.get('total_units_sold', 0):,}"),
            ("Number of Products", summary.get("num_products", 0)),
            ("Number of Categories", summary.get("num_categories", 0)),
            ("Avg Daily Revenue", f"${summary.get('avg_daily_revenue', 0):,.2f}"),
            ("Report Generated", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ]
        for i, (label, value) in enumerate(data, start=3):
            ws.cell(i, 1, label)
            ws.cell(i, 2, str(value))
            _style_cell(ws.cell(i, 1), bold=True, bg=PANEL_BG, fg=WHITE)
            _style_cell(ws.cell(i, 2), bg=DARK_BG, fg=WHITE)

    def _sheet_forecast(self, df: pd.DataFrame):
        ws = self._add_sheet("📈 30-Day Forecast", tab_color=GREEN)
        cols = [c for c in ["forecast_date", "predicted_sales", "lower_bound",
                             "upper_bound", "confidence_score"] if c in df.columns]
        _header_row(ws, 1, cols)
        _write_df(ws, df[cols], start_row=2, number_fmt="$#,##0.00")

        # Embedded line chart
        if len(df) > 2:
            chart = LineChart()
            chart.title = "30-Day Revenue Forecast"
            chart.style = 2
            chart.height, chart.width = 12, 22
            data_ref = Reference(ws, min_col=2, min_row=1, max_row=len(df) + 1)
            chart.add_data(data_ref, titles_from_data=True)
            cats = Reference(ws, min_col=1, min_row=2, max_row=len(df) + 1)
            chart.set_categories(cats)
            ws.add_chart(chart, f"G2")

        _autofit(ws)

    def _sheet_model_comparison(self, df: pd.DataFrame):
        ws = self._add_sheet("🤖 Model Comparison", tab_color=ORANGE)
        cols = [c for c in df.columns if c != "is_best_model"]
        _header_row(ws, 1, cols)
        for r_idx, row in enumerate(df[cols].itertuples(index=False), start=2):
            for c_idx, val in enumerate(row, start=1):
                cell = ws.cell(r_idx, c_idx, val)
                is_best = df.iloc[r_idx - 2].get("is_best_model", False)
                bg = "1e2a1e" if is_best else DARK_BG
                _style_cell(cell, bg=bg, fg=GREEN if is_best else WHITE)
        _autofit(ws)

    def _sheet_top_products(self, df: pd.DataFrame):
        ws = self._add_sheet("🏆 Top Products", tab_color=BLUE)
        cols = [c for c in df.columns]
        _header_row(ws, 1, cols)
        _write_df(ws, df, start_row=2)

        if "total_revenue" in df.columns:
            chart = BarChart()
            chart.type = "bar"
            chart.title = "Top Products by Revenue"
            chart.height, chart.width = 14, 22
            data_ref = Reference(ws, min_col=df.columns.tolist().index("total_revenue") + 1,
                                 min_row=1, max_row=len(df) + 1)
            chart.add_data(data_ref, titles_from_data=True)
            ws.add_chart(chart, "J2")

        _autofit(ws)

    def _sheet_insights(self, insights: dict):
        ws = self._add_sheet("💡 Business Insights", tab_color=GREEN)
        ws.column_dimensions["A"].width = 28
        ws.column_dimensions["B"].width = 80

        row = 1
        for section, content in insights.items():
            _style_cell(ws.cell(row, 1, section.replace("_", " ").title()),
                        bold=True, bg=PANEL_BG, fg=BLUE)
            ws.cell(row, 2, "")
            row += 1
            if isinstance(content, list):
                for item in content:
                    ws.cell(row, 2, str(item) if not isinstance(item, dict) else
                            "; ".join(f"{k}: {v}" for k, v in item.items()))
                    _style_cell(ws.cell(row, 2), bg=DARK_BG, fg=WHITE)
                    row += 1
            elif isinstance(content, dict):
                for k, v in content.items():
                    ws.cell(row, 1, k)
                    ws.cell(row, 2, str(v))
                    _style_cell(ws.cell(row, 1), bg=DARK_BG, fg="9aa5ce")
                    _style_cell(ws.cell(row, 2), bg=DARK_BG, fg=WHITE)
                    row += 1
            else:
                ws.cell(row, 2, str(content))
                _style_cell(ws.cell(row, 2), bg=DARK_BG, fg=WHITE)
                row += 1
            row += 1   # blank separator

    def _sheet_anomalies(self, df: pd.DataFrame):
        ws = self._add_sheet("⚠️ Anomalies", tab_color="f7768e")
        cols = [c for c in df.columns]
        _header_row(ws, 1, cols)
        for r_idx, row in enumerate(df.itertuples(index=False), start=2):
            for c_idx, val in enumerate(row, start=1):
                cell = ws.cell(r_idx, c_idx, val)
                label = df.iloc[r_idx - 2].get("label", "normal")
                bg = {"spike": "2a1e0e", "drop": "1e0a0a",
                      "structural_break": "1a0e2a", "normal": DARK_BG}.get(label, DARK_BG)
                fg = {"spike": ORANGE, "drop": "f7768e",
                      "structural_break": "bb9af7", "normal": "9aa5ce"}.get(label, WHITE)
                _style_cell(cell, bg=bg, fg=fg)
        _autofit(ws)

    # ── Helpers ───────────────────────────────────────────
    def _add_sheet(self, title: str, tab_color: str = BLUE):
        ws = self.wb.create_sheet(title=title)
        ws.sheet_properties.tabColor = tab_color
        ws.sheet_view.showGridLines = False
        return ws


# ═════════════════════════════════════════════════════════════════════════════
# PDF Export
# ═════════════════════════════════════════════════════════════════════════════

class PDFReportExporter:
    """Generates a professional PDF executive summary using ReportLab."""

    DARK = colors.HexColor(f"#{DARK_BG}")
    PANEL = colors.HexColor(f"#{PANEL_BG}")
    BLUE_C = colors.HexColor(f"#{BLUE}")
    GREEN_C = colors.HexColor(f"#{GREEN}")
    WHITE_C = colors.HexColor(f"#{WHITE}")
    BORDER = colors.HexColor(f"#{BORDER_C}")

    def export(
        self,
        summary: dict,
        forecast_df: pd.DataFrame,
        model_comparison: pd.DataFrame,
        insights: dict,
        figure_paths: list[str] | None = None,
        out_path: Path | None = None,
    ) -> Path:
        out_path = out_path or (
            settings.REPORTS_DIR / f"sales_forecast_report_{_ts()}.pdf"
        )
        doc = SimpleDocTemplate(
            str(out_path), pagesize=A4,
            leftMargin=20*mm, rightMargin=20*mm,
            topMargin=20*mm, bottomMargin=20*mm,
        )
        styles = getSampleStyleSheet()
        story = []

        # ── Title page ──────────────────────────────────────
        title_style = ParagraphStyle(
            "title", parent=styles["Title"],
            textColor=self.BLUE_C, fontSize=22, spaceAfter=6,
        )
        subtitle_style = ParagraphStyle(
            "subtitle", parent=styles["Normal"],
            textColor=self.WHITE_C, fontSize=11, spaceAfter=20,
        )
        story.append(Paragraph("AI-Based Sales Forecasting System", title_style))
        story.append(Paragraph(
            f"Executive Report — Generated {datetime.now().strftime('%B %d, %Y at %H:%M')}",
            subtitle_style,
        ))
        story.append(HRFlowable(width="100%", color=self.BLUE_C, thickness=1.5))
        story.append(Spacer(1, 8*mm))

        # ── KPI summary table ────────────────────────────────
        story.append(Paragraph("Dataset Summary", self._h2(styles)))
        kpi_data = [
            ["Metric", "Value"],
            ["Date Range", f"{summary.get('date_range', {}).get('start', '')} → {summary.get('date_range', {}).get('end', '')}"],
            ["Total Revenue", f"${summary.get('total_revenue', 0):,.2f}"],
            ["Total Units Sold", f"{summary.get('total_units_sold', 0):,}"],
            ["Avg Daily Revenue", f"${summary.get('avg_daily_revenue', 0):,.2f}"],
            ["Products", str(summary.get("num_products", 0))],
            ["Categories", str(summary.get("num_categories", 0))],
        ]
        story.append(self._table(kpi_data))
        story.append(Spacer(1, 8*mm))

        # ── Model comparison ─────────────────────────────────
        story.append(Paragraph("Model Performance Comparison", self._h2(styles)))
        display_cols = ["model_name", "mae", "rmse", "mape", "r2_score"]
        available = [c for c in display_cols if c in model_comparison.columns]
        comp_data = [available] + model_comparison[available].round(4).values.tolist()
        story.append(self._table(comp_data, highlight_first=True))
        story.append(Spacer(1, 8*mm))

        # ── Forecast table (first 10 days) ────────────────────
        story.append(Paragraph("30-Day Revenue Forecast (first 10 days)", self._h2(styles)))
        fc_cols = [c for c in ["forecast_date", "predicted_sales", "lower_bound",
                                "upper_bound", "confidence_score"] if c in forecast_df.columns]
        numeric_fc = forecast_df[fc_cols].copy()
        for col in numeric_fc.select_dtypes(include="number").columns:
            numeric_fc[col] = numeric_fc[col].round(2)
        fc_data = [fc_cols] + numeric_fc.head(10).astype(str).values.tolist()
        story.append(self._table(fc_data))
        story.append(Spacer(1, 8*mm))

        # ── Key insights ─────────────────────────────────────
        story.append(Paragraph("Key Business Insights", self._h2(styles)))
        if "demand_trends" in insights and isinstance(insights["demand_trends"], dict):
            dt = insights["demand_trends"]
            story.append(Paragraph(
                f"Demand is currently <b>{dt.get('direction', '—')}</b>. "
                f"Last 4-week average revenue: "
                f"<b>${dt.get('last_4_week_avg_revenue', 0):,.2f}</b> "
                f"({dt.get('change_pct', 0):+.1f}% vs prior 4 weeks).",
                self._body(styles),
            ))
        if "seasonal_demand_insights" in insights:
            si = insights["seasonal_demand_insights"]
            story.append(Paragraph(
                f"Peak demand month: <b>{si.get('peak_month', '—')}</b>. "
                f"Weakest month: <b>{si.get('lowest_month', '—')}</b>. "
                f"Peak weekday: <b>{si.get('peak_day_of_week', '—')}</b>.",
                self._body(styles),
            ))
        story.append(Spacer(1, 8*mm))

        # ── Chart images ──────────────────────────────────────
        if figure_paths:
            story.append(Paragraph("Visualisations", self._h2(styles)))
            for path in figure_paths:
                p = Path(path)
                if p.exists():
                    story.append(Paragraph(p.stem.replace("_", " ").title(), self._h3(styles)))
                    img = Image(str(p), width=170*mm, height=75*mm)
                    story.append(img)
                    story.append(Spacer(1, 5*mm))

        doc.build(story)
        logger.info(f"PDF report saved: {out_path}")
        return out_path

    # ── Style helpers ─────────────────────────────────────
    def _h2(self, styles):
        return ParagraphStyle(
            "h2", parent=styles["Heading2"],
            textColor=self.BLUE_C, fontSize=13, spaceAfter=4,
        )

    def _h3(self, styles):
        return ParagraphStyle(
            "h3", parent=styles["Heading3"],
            textColor=self.WHITE_C, fontSize=10, spaceAfter=2,
        )

    def _body(self, styles):
        return ParagraphStyle(
            "body_dark", parent=styles["Normal"],
            textColor=self.WHITE_C, fontSize=9, spaceAfter=6,
        )

    def _table(self, data: list, highlight_first: bool = False) -> Table:
        col_widths = [170 * mm / max(len(data[0]), 1)] * len(data[0])
        t = Table(data, colWidths=col_widths, repeatRows=1)
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), self.PANEL),
            ("TEXTCOLOR",  (0, 0), (-1, 0), self.BLUE_C),
            ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",   (0, 0), (-1, 0), 8),
            ("BACKGROUND", (0, 1), (-1, -1), self.DARK),
            ("TEXTCOLOR",  (0, 1), (-1, -1), self.WHITE_C),
            ("FONTSIZE",   (0, 1), (-1, -1), 8),
            ("GRID",       (0, 0), (-1, -1), 0.4, self.BORDER),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [self.DARK, colors.HexColor(f"#{PANEL_BG}")]),
            ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING",    (0, 0), (-1, -1), 5),
        ]
        if highlight_first:
            style_cmds.append(("TEXTCOLOR", (0, 1), (0, -1), self.GREEN_C))
        t.setStyle(TableStyle(style_cmds))
        return t


# ═════════════════════════════════════════════════════════════════════════════
# Helpers shared by both exporters
# ═════════════════════════════════════════════════════════════════════════════

def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _style_cell(cell, bold=False, size=10, bg=DARK_BG, fg=WHITE):
    cell.font = Font(name="Calibri", bold=bold, size=size, color=fg)
    cell.fill = PatternFill(fill_type="solid", fgColor=bg)
    cell.alignment = Alignment(vertical="center", wrap_text=False)


def _header_row(ws, row: int, labels: list[str]):
    for c_idx, label in enumerate(labels, start=1):
        cell = ws.cell(row, c_idx, label.replace("_", " ").title())
        _style_cell(cell, bold=True, size=10, bg=PANEL_BG, fg=BLUE)
        thin = Side(border_style="thin", color=BORDER_C)
        cell.border = Border(bottom=thin)


def _write_df(ws, df: pd.DataFrame, start_row: int, number_fmt: str | None = None):
    for r_idx, row in enumerate(df.itertuples(index=False), start=start_row):
        for c_idx, val in enumerate(row, start=1):
            cell = ws.cell(r_idx, c_idx, val)
            _style_cell(cell, bg=DARK_BG if r_idx % 2 == 0 else PANEL_BG, fg=WHITE)
            if number_fmt and isinstance(val, (int, float)):
                cell.number_format = number_fmt


def _autofit(ws, max_width: int = 45):
    for col in ws.columns:
        length = max(
            (len(str(cell.value or "")) for cell in col if cell.value), default=8
        )
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(length + 4, max_width)
