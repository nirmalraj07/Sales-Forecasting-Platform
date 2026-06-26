"""
SQLAlchemy ORM models matching the project's database schema:
  - SalesData        : raw / cleaned historical sales records
  - ForecastResult    : generated forecasts and their confidence scores
  - ModelPerformance  : evaluation metrics recorded per trained model
"""
from __future__ import annotations

from datetime import datetime, date

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Date,
    DateTime,
    Index,
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class SalesData(Base):
    __tablename__ = "sales_data"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(String(50), nullable=False, index=True)
    product_name = Column(String(255), nullable=False)
    category = Column(String(100), nullable=False, index=True)
    sales_date = Column(Date, nullable=False, index=True)
    quantity_sold = Column(Integer, nullable=False, default=0)
    unit_price = Column(Float, nullable=False)
    revenue = Column(Float, nullable=False)

    __table_args__ = (
        Index("ix_sales_product_date", "product_id", "sales_date"),
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<SalesData {self.product_id} {self.sales_date} qty={self.quantity_sold}>"


class ForecastResult(Base):
    __tablename__ = "forecast_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    forecast_date = Column(Date, nullable=False, index=True)
    scope = Column(String(20), nullable=False, default="company")  # product | category | company
    scope_value = Column(String(100), nullable=True)  # product_id or category name, null for company-wide
    granularity = Column(String(10), nullable=False, default="daily")  # daily|weekly|monthly|quarterly
    predicted_sales = Column(Float, nullable=False)
    confidence_score = Column(Float, nullable=True)
    lower_bound = Column(Float, nullable=True)
    upper_bound = Column(Float, nullable=True)
    model_name = Column(String(100), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<ForecastResult {self.forecast_date} {self.scope}:{self.scope_value} pred={self.predicted_sales}>"


class ModelPerformance(Base):
    __tablename__ = "model_performance"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(100), nullable=False, index=True)
    mae = Column(Float, nullable=False)
    rmse = Column(Float, nullable=False)
    mse = Column(Float, nullable=False)
    mape = Column(Float, nullable=False)
    r2_score = Column(Float, nullable=False)
    is_best_model = Column(Integer, default=0)  # 1 = currently selected best model
    training_date = Column(DateTime, default=datetime.utcnow)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<ModelPerformance {self.model_name} RMSE={self.rmse:.2f} R2={self.r2_score:.3f}>"
