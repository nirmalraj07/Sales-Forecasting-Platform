"""
Export & Anomaly APIs
========================
GET  /api/export/excel              — Download full Excel report
GET  /api/export/pdf                — Download PDF executive summary
GET  /api/anomalies                 — Detect anomalies in the daily revenue series
GET  /api/scheduler-status          — Show APScheduler job status
POST /api/scheduler/retrain-now     — Trigger a model retrain immediately
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from fastapi.responses import FileResponse

from src.api import services
from src.config import settings
from src.eda.analysis import SalesEDA
from src.feature_engineering.feature_builder import aggregate_daily
from src.models.anomaly import AnomalyDetector
from src.utils.logger import get_logger
from src.utils.scheduler import get_scheduler_status, job_retrain_models

router = APIRouter(tags=["Export & Anomalies"])
logger = get_logger(__name__)


# ── Excel export ──────────────────────────────────────────────────────────────
@router.get("/export/excel", response_class=FileResponse)
async def export_excel(horizon_days: int = Query(default=30, ge=1, le=365)):
    """Generate and download a full Excel workbook report."""
    from src.dashboard.report_exporter import ExcelReportExporter
    from src.insights.business_insights import BusinessInsightsGenerator
    from src.models.forecaster import ForecastEngine

    try:
        df = services.get_clean_dataset()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    summary = SalesEDA(df).summary_stats()
    top_products = SalesEDA(df).product_performance(top_n=10)

    forecast_df = pd.DataFrame()
    try:
        model, meta = services._load_scope_model("company", None, None)
        daily = aggregate_daily(df, scope="company")
        engine = ForecastEngine(model, residual_std=meta.get("residual_std", 0.0))
        forecast_df = engine.forecast(daily, horizon_days=horizon_days)
    except FileNotFoundError:
        logger.warning("No trained model — Excel export will skip forecast sheet.")

    model_comparison = pd.DataFrame(services.get_model_performance())
    insights = GeneratorInsights(df, forecast_df if len(forecast_df) else None).generate()

    exporter = ExcelReportExporter()
    out_path = exporter.export(
        summary=summary,
        forecast_df=forecast_df,
        model_comparison=model_comparison,
        top_products=top_products,
        insights=insights,
    )
    return FileResponse(
        path=str(out_path),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=out_path.name,
    )


# ── PDF export ────────────────────────────────────────────────────────────────
@router.get("/export/pdf", response_class=FileResponse)
async def export_pdf(horizon_days: int = Query(default=30, ge=1, le=365)):
    """Generate and download a PDF executive summary report."""
    from src.dashboard.report_exporter import PDFReportExporter
    from src.models.forecaster import ForecastEngine

    try:
        df = services.get_clean_dataset()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    summary = SalesEDA(df).summary_stats()

    forecast_df = pd.DataFrame()
    try:
        model, meta = services._load_scope_model("company", None, None)
        daily = aggregate_daily(df, scope="company")
        engine = ForecastEngine(model, residual_std=meta.get("residual_std", 0.0))
        forecast_df = engine.forecast(daily, horizon_days=horizon_days)
    except FileNotFoundError:
        logger.warning("No trained model — PDF export will skip forecast table.")

    model_comparison = pd.DataFrame(services.get_model_performance())
    insights = GeneratorInsights(df, forecast_df if len(forecast_df) else None).generate()

    # Collect generated figure paths (only those that exist)
    fig_dir = settings.FIGURES_DIR
    figure_paths = [
        str(fig_dir / n)
        for n in [
            "sales_trend_line_chart.png",
            "monthly_revenue_chart.png",
            "forecast_vs_actual.png",
            "feature_importance.png",
            "product_sales_comparison.png",
            "seasonal_analysis.png",
        ]
        if (fig_dir / n).exists()
    ]

    exporter = PDFReportExporter()
    out_path = exporter.export(
        summary=summary,
        forecast_df=forecast_df,
        model_comparison=model_comparison,
        insights=insights,
        figure_paths=figure_paths,
    )
    return FileResponse(
        path=str(out_path),
        media_type="application/pdf",
        filename=out_path.name,
    )


# ── Anomaly detection ─────────────────────────────────────────────────────────
@router.get("/anomalies")
async def detect_anomalies(
    scope: str = Query(default="company"),
    scope_value: str | None = Query(default=None),
    contamination: float = Query(default=0.05, ge=0.01, le=0.3),
    summary_only: bool = Query(default=False),
):
    """
    Run multi-method anomaly detection on the daily revenue series.

    - `contamination`: expected fraction of anomalous days (Isolation Forest param)
    - `summary_only`: return just the summary dict instead of the full per-day table
    """
    try:
        df = services.get_clean_dataset()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    daily = aggregate_daily(df, scope=scope, scope_value=scope_value)
    if len(daily) < 30:
        raise HTTPException(
            status_code=422,
            detail="Need at least 30 days of data to run anomaly detection.",
        )

    detector = AnomalyDetector(contamination=contamination)
    result_df = detector.detect(daily, target_col="revenue")
    result_df["sales_date"] = result_df["sales_date"].dt.strftime("%Y-%m-%d")

    if summary_only:
        return detector.summary(result_df)

    return {
        "scope": scope,
        "scope_value": scope_value,
        "total_days": len(result_df),
        "summary": detector.summary(result_df),
        "anomalies": result_df[result_df["anomaly_score"] >= 0.5].to_dict(orient="records"),
    }


# ── Scheduler management ──────────────────────────────────────────────────────
@router.get("/scheduler-status")
async def scheduler_status():
    """Return current APScheduler job status."""
    return get_scheduler_status()


@router.post("/scheduler/retrain-now")
async def retrain_now(background_tasks: BackgroundTasks):
    """Trigger an immediate model retraining in the background."""
    background_tasks.add_task(job_retrain_models)
    return {"message": "Retraining job submitted to background task queue."}


# ── Helper (avoids circular import with services.py) ─────────────────────────
def GeneratorInsights(df, forecast_df):
    """Thin wrapper so the export routes don't need to import services."""
    from src.insights.business_insights import BusinessInsightsGenerator
    return BusinessInsightsGenerator(df, forecast_df)
