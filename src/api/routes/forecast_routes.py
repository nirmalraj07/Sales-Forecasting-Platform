"""Forecast APIs: POST /api/train-model, GET /api/model-performance,
POST /api/predict-sales, GET /api/forecast"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from src.api import services
from src.api.schemas import (
    TrainRequest,
    TrainResponse,
    ModelPerformanceOut,
    PredictRequest,
    PredictResponse,
)
from src.utils.logger import get_logger

router = APIRouter(tags=["Forecasting"])
logger = get_logger(__name__)


@router.post("/train-model", response_model=TrainResponse)
async def train_model(request: TrainRequest):
    try:
        result = services.train_for_scope(
            scope=request.scope, scope_value=request.scope_value, model_names=request.models
        )
        return TrainResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.get("/model-performance", response_model=list[ModelPerformanceOut])
async def model_performance(
    scope: str = Query(default="company"), scope_value: str | None = Query(default=None)
):
    results = services.get_model_performance(scope=scope, scope_value=scope_value)
    if not results:
        raise HTTPException(
            status_code=404,
            detail="No performance data found for this scope. Train a model first via POST /api/train-model.",
        )
    return results


@router.post("/predict-sales", response_model=PredictResponse)
async def predict_sales(request: PredictRequest):
    try:
        result = services.predict_for_scope(
            scope=request.scope,
            scope_value=request.scope_value,
            horizon_days=request.horizon_days,
            granularity=request.granularity,
            model_name=request.model_name,
        )
        return PredictResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.get("/forecast", response_model=PredictResponse)
async def get_forecast(
    scope: str = Query(default="company"),
    scope_value: str | None = Query(default=None),
    horizon_days: int = Query(default=30, ge=1, le=365),
    granularity: str = Query(default="daily"),
):
    try:
        result = services.predict_for_scope(
            scope=scope,
            scope_value=scope_value,
            horizon_days=horizon_days,
            granularity=granularity,
        )
        return PredictResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
