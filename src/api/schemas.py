"""Pydantic schemas for API request/response models."""
from __future__ import annotations

from datetime import date, datetime
from typing import Optional, Literal

from pydantic import BaseModel, Field


class DatasetSummary(BaseModel):
    date_range: dict
    total_records: int
    total_revenue: float
    total_units_sold: int
    num_products: int
    num_categories: int
    avg_daily_revenue: float


class UploadResponse(BaseModel):
    filename: str
    is_valid: bool
    row_count: int
    errors: list[str]
    warnings: list[str]
    rows_saved: Optional[int] = None


class TrainRequest(BaseModel):
    scope: Literal["company", "category", "product"] = "company"
    scope_value: Optional[str] = Field(
        default=None, description="Category name or product_id when scope != 'company'"
    )
    models: Optional[list[str]] = Field(
        default=None,
        description="Subset of models to train: LinearRegression, DecisionTree, "
        "RandomForest, GradientBoosting, XGBoost. Defaults to all.",
    )


class ModelPerformanceOut(BaseModel):
    model_name: str
    mae: float
    mse: float
    rmse: float
    mape: float
    r2_score: float
    is_best_model: bool


class TrainResponse(BaseModel):
    scope: str
    scope_value: Optional[str]
    trained_models: list[ModelPerformanceOut]
    best_model: str
    training_rows: int
    test_rows: int


class PredictRequest(BaseModel):
    scope: Literal["company", "category", "product"] = "company"
    scope_value: Optional[str] = None
    horizon_days: int = Field(default=30, ge=1, le=365)
    granularity: Literal["daily", "weekly", "monthly", "quarterly"] = "daily"
    model_name: Optional[str] = Field(
        default=None, description="Defaults to the saved best model if omitted"
    )


class ForecastPoint(BaseModel):
    forecast_date: date
    predicted_sales: float
    lower_bound: float
    upper_bound: float
    confidence_score: float


class PredictResponse(BaseModel):
    scope: str
    scope_value: Optional[str]
    granularity: str
    model_used: str
    forecast: list[ForecastPoint]


class TrendPoint(BaseModel):
    sales_date: date
    quantity_sold: float
    revenue: float


class TopProduct(BaseModel):
    product_id: str
    product_name: str
    category: str
    total_quantity: float
    total_revenue: float
    avg_daily_quantity: float
    num_selling_days: int
