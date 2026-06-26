"""Analytics APIs: GET /api/trends, GET /api/top-products, GET /api/business-insights"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from src.api import services
from src.eda.analysis import SalesEDA
from src.insights.business_insights import BusinessInsightsGenerator
from src.models.forecaster import ForecastEngine
from src.feature_engineering.feature_builder import aggregate_daily
from src.utils.logger import get_logger

router = APIRouter(tags=["Analytics"])
logger = get_logger(__name__)


@router.get("/trends")
async def trends(
    freq: str = Query(default="D", description="D=daily, W=weekly, ME=monthly"),
    category: str | None = Query(default=None),
):
    try:
        df = services.get_clean_dataset()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    if category:
        df = df[df["category"] == category]
        if df.empty:
            raise HTTPException(status_code=404, detail=f"No data found for category '{category}'")

    trend_df = SalesEDA(df).sales_trend(freq=freq)
    trend_df["sales_date"] = trend_df["sales_date"].dt.strftime("%Y-%m-%d")
    return trend_df.to_dict(orient="records")


@router.get("/top-products")
async def top_products(top_n: int = Query(default=10, ge=1, le=100)):
    try:
        df = services.get_clean_dataset()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    perf = SalesEDA(df).product_performance(top_n=top_n)
    return perf.to_dict(orient="records")


@router.get("/business-insights")
async def business_insights(horizon_days: int = Query(default=30, ge=1, le=365)):
    try:
        df = services.get_clean_dataset()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    forecast_df = None
    try:
        model, meta = services._load_scope_model("company", None, None)
        daily = aggregate_daily(df, scope="company")
        engine = ForecastEngine(model, residual_std=meta.get("residual_std", 0.0))
        forecast_df = engine.forecast(daily, horizon_days=horizon_days)
    except FileNotFoundError:
        logger.warning("No trained model yet — generating insights without forecast summary.")

    insights = BusinessInsightsGenerator(df, forecast_df).generate()
    return insights
