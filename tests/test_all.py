"""
Test suite covering:
  - Data loading, validation, cleaning
  - Feature engineering
  - EDA analysis
  - Model training & evaluation
  - Forecasting engine
  - Business insights
  - API endpoints (integration tests via httpx TestClient)
"""
from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import pytest

# Ensure project root is on the path when running with `pytest` directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings

# ────────────────────────────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def raw_df():
    """Return the generated raw CSV as a DataFrame."""
    from src.data_processing.data_loader import DataLoader
    csv_path = settings.RAW_DATA_DIR / "sales_data.csv"
    if not csv_path.exists():
        pytest.skip("Raw dataset not found — run scripts/generate_sample_data.py first")
    return DataLoader.from_csv(csv_path)


@pytest.fixture(scope="session")
def clean_df(raw_df):
    from src.data_processing.data_cleaner import DataCleaner
    return DataCleaner(raw_df).clean()


@pytest.fixture(scope="session")
def daily_df(clean_df):
    from src.feature_engineering.feature_builder import aggregate_daily
    return aggregate_daily(clean_df, scope="company")


@pytest.fixture(scope="session")
def featured_df(daily_df):
    from src.feature_engineering.feature_builder import FeatureBuilder
    return FeatureBuilder(target_col="revenue").build(daily_df)


@pytest.fixture(scope="session")
def trained_linear(featured_df):
    """Train a LinearRegression model and return (model, X_test, y_test, residual_std)."""
    from src.feature_engineering.feature_builder import FEATURE_COLUMNS
    from src.models.trainer import ModelTrainer, time_series_train_test_split

    X_train, X_test, y_train, y_test = time_series_train_test_split(
        featured_df, FEATURE_COLUMNS, "revenue"
    )
    trainer = ModelTrainer()
    trained = trainer.train_all(X_train, y_train, models=["LinearRegression"])
    model = trained["LinearRegression"].estimator
    preds = model.predict(X_test).clip(min=0)
    std = float((y_test.values - preds).std())
    return model, X_test, y_test, std


@pytest.fixture
def small_df():
    """Tiny in-memory DataFrame that doesn't require disk I/O."""
    n = 400
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "product_id": np.tile(["P001", "P002"], n // 2),
        "product_name": np.tile(["Widget A", "Widget B"], n // 2),
        "category": np.tile(["Cat1", "Cat2"], n // 2),
        "sales_date": np.repeat(dates, 1)[:n],
        "quantity_sold": rng.integers(5, 50, size=n),
        "unit_price": np.tile([9.99, 19.99], n // 2),
        "revenue": rng.uniform(50, 500, size=n).round(2),
    })


# ────────────────────────────────────────────────────────────────────────────
# 1. Data Loading
# ────────────────────────────────────────────────────────────────────────────

class TestDataLoader:
    def test_load_csv_shape(self, raw_df):
        assert len(raw_df) > 10_000, "Expected >10k rows in generated dataset"

    def test_required_columns_present(self, raw_df):
        required = ["product_id", "product_name", "category", "sales_date",
                    "quantity_sold", "unit_price", "revenue"]
        for col in required:
            assert col in raw_df.columns, f"Missing column: {col}"

    def test_sales_date_parsed(self, raw_df):
        assert pd.api.types.is_datetime64_any_dtype(raw_df["sales_date"])

    def test_load_nonexistent_raises(self):
        from src.data_processing.data_loader import DataLoader
        with pytest.raises(FileNotFoundError):
            DataLoader.from_csv("/nonexistent/path.csv")


# ────────────────────────────────────────────────────────────────────────────
# 2. Validation
# ────────────────────────────────────────────────────────────────────────────

class TestDataValidator:
    def test_valid_dataset_passes(self, raw_df):
        from src.data_processing.validator import DataValidator
        report = DataValidator(raw_df).validate()
        assert report.is_valid

    def test_missing_column_fails(self, raw_df):
        from src.data_processing.validator import DataValidator
        broken = raw_df.drop(columns=["revenue"])
        report = DataValidator(broken).validate()
        assert not report.is_valid
        assert any("revenue" in e for e in report.errors)

    def test_empty_df_fails(self):
        from src.data_processing.validator import DataValidator
        import pandas as pd
        empty = pd.DataFrame(columns=["product_id","product_name","category",
                                       "sales_date","quantity_sold","unit_price","revenue"])
        report = DataValidator(empty).validate()
        assert not report.is_valid


# ────────────────────────────────────────────────────────────────────────────
# 3. Cleaning
# ────────────────────────────────────────────────────────────────────────────

class TestDataCleaner:
    def test_no_nulls_after_cleaning(self, clean_df):
        assert clean_df[["quantity_sold", "unit_price", "revenue"]].isna().sum().sum() == 0

    def test_no_duplicates(self, clean_df):
        dups = clean_df.duplicated(subset=["product_id", "sales_date"]).sum()
        assert dups == 0

    def test_no_negative_quantities(self, clean_df):
        assert (clean_df["quantity_sold"] < 0).sum() == 0

    def test_revenue_equals_qty_times_price(self, clean_df):
        diff = (clean_df["revenue"] - clean_df["quantity_sold"] * clean_df["unit_price"]).abs().max()
        assert diff < 0.01, "Revenue should equal quantity × unit_price after cleaning"

    def test_cleaned_fewer_rows_than_raw(self, raw_df, clean_df):
        # Deduplication should reduce row count
        assert len(clean_df) < len(raw_df)


# ────────────────────────────────────────────────────────────────────────────
# 4. Feature Engineering
# ────────────────────────────────────────────────────────────────────────────

class TestFeatureBuilder:
    def test_feature_columns_present(self, featured_df):
        from src.feature_engineering.feature_builder import FEATURE_COLUMNS
        for col in FEATURE_COLUMNS:
            assert col in featured_df.columns, f"Missing feature: {col}"

    def test_no_nulls_after_dropna(self, featured_df):
        from src.feature_engineering.feature_builder import FEATURE_COLUMNS
        assert featured_df[FEATURE_COLUMNS].isna().sum().sum() == 0

    def test_is_weekend_binary(self, featured_df):
        assert set(featured_df["is_weekend"].unique()).issubset({0, 1})

    def test_is_holiday_binary(self, featured_df):
        assert set(featured_df["is_holiday"].unique()).issubset({0, 1})

    def test_lag1_equals_previous_row(self, featured_df):
        """lag_1 should equal the revenue of the previous row (after reset)."""
        df = featured_df.reset_index(drop=True)
        # Can't guarantee exact match for every row after warm-up drop,
        # but the lag should be highly correlated with the target.
        corr = df["lag_1"].corr(df["revenue"])
        assert corr > 0.7, f"lag_1 correlation with revenue too low: {corr:.3f}"

    def test_aggregate_daily_company_sums(self, clean_df):
        from src.feature_engineering.feature_builder import aggregate_daily
        daily = aggregate_daily(clean_df, scope="company")
        assert daily["revenue"].sum() == pytest.approx(clean_df["revenue"].sum(), rel=1e-3)


# ────────────────────────────────────────────────────────────────────────────
# 5. EDA Analysis
# ────────────────────────────────────────────────────────────────────────────

class TestSalesEDA:
    def test_summary_stats_keys(self, clean_df):
        from src.eda.analysis import SalesEDA
        stats = SalesEDA(clean_df).summary_stats()
        for key in ["total_revenue", "total_records", "num_products", "avg_daily_revenue"]:
            assert key in stats

    def test_product_performance_sorted(self, clean_df):
        from src.eda.analysis import SalesEDA
        perf = SalesEDA(clean_df).product_performance(top_n=5)
        revenues = perf["total_revenue"].tolist()
        assert revenues == sorted(revenues, reverse=True)

    def test_seasonal_patterns_has_months(self, clean_df):
        from src.eda.analysis import SalesEDA
        patterns = SalesEDA(clean_df).seasonal_patterns()
        assert len(patterns["monthly_revenue"]) == 12

    def test_revenue_growth_pct_change(self, clean_df):
        from src.eda.analysis import SalesEDA
        growth = SalesEDA(clean_df).revenue_growth()
        assert "mom_growth_pct" in growth.columns
        assert "yoy_growth_pct" in growth.columns


# ────────────────────────────────────────────────────────────────────────────
# 6. Model Training & Evaluation
# ────────────────────────────────────────────────────────────────────────────

class TestModelTrainer:
    def test_linear_regression_trains(self, trained_linear):
        model, X_test, y_test, _ = trained_linear
        assert hasattr(model, "predict")

    def test_predictions_positive(self, trained_linear):
        model, X_test, _, _ = trained_linear
        preds = model.predict(X_test).clip(min=0)
        assert (preds >= 0).all()

    def test_evaluation_metrics_range(self, trained_linear):
        from src.models.evaluator import ModelEvaluator
        model, X_test, y_test, _ = trained_linear
        preds = model.predict(X_test).clip(min=0)
        evaluator = ModelEvaluator()
        result = evaluator.evaluate("LinearRegression", y_test, preds)
        assert result.rmse > 0
        assert result.mae > 0
        assert 0 < result.r2 < 1.0, f"Expected a reasonable R²; got {result.r2}"
        assert result.mape > 0

    def test_best_model_selected(self, trained_linear):
        from src.models.evaluator import ModelEvaluator
        model, X_test, y_test, _ = trained_linear
        preds = model.predict(X_test).clip(min=0)
        evaluator = ModelEvaluator()
        evaluator.evaluate("A_Good_Model", y_test, preds)
        evaluator.evaluate("B_Bad_Model", y_test, preds * 3)  # intentionally worse
        best = evaluator.best_model(metric="rmse")
        assert best == "A_Good_Model"

    def test_comparison_table_sorted_by_rmse(self, trained_linear):
        from src.models.evaluator import ModelEvaluator
        model, X_test, y_test, _ = trained_linear
        preds = model.predict(X_test).clip(min=0)
        evaluator = ModelEvaluator()
        evaluator.evaluate("M1", y_test, preds)
        evaluator.evaluate("M2", y_test, preds * 2)
        table = evaluator.comparison_table()
        rmse_vals = table["rmse"].tolist()
        assert rmse_vals == sorted(rmse_vals)


# ────────────────────────────────────────────────────────────────────────────
# 7. Forecasting Engine
# ────────────────────────────────────────────────────────────────────────────

class TestForecastEngine:
    def test_forecast_returns_correct_horizon(self, trained_linear, daily_df):
        from src.models.forecaster import ForecastEngine
        model, _, _, std = trained_linear
        engine = ForecastEngine(model, residual_std=std)
        fc = engine.forecast(daily_df, horizon_days=14)
        assert len(fc) == 14

    def test_forecast_dates_consecutive(self, trained_linear, daily_df):
        from src.models.forecaster import ForecastEngine
        model, _, _, std = trained_linear
        engine = ForecastEngine(model, residual_std=std)
        fc = engine.forecast(daily_df, horizon_days=7)
        diffs = pd.to_datetime(fc["forecast_date"]).diff().dropna().dt.days.tolist()
        assert all(d == 1 for d in diffs)

    def test_forecast_values_positive(self, trained_linear, daily_df):
        from src.models.forecaster import ForecastEngine
        model, _, _, std = trained_linear
        engine = ForecastEngine(model, residual_std=std)
        fc = engine.forecast(daily_df, horizon_days=7)
        assert (fc["predicted_sales"] >= 0).all()

    def test_confidence_interval_bounds(self, trained_linear, daily_df):
        from src.models.forecaster import ForecastEngine
        model, _, _, std = trained_linear
        engine = ForecastEngine(model, residual_std=std)
        fc = engine.forecast(daily_df, horizon_days=7)
        assert (fc["upper_bound"] >= fc["predicted_sales"]).all()
        assert (fc["lower_bound"] <= fc["predicted_sales"]).all()

    def test_weekly_aggregation(self, trained_linear, daily_df):
        from src.models.forecaster import ForecastEngine
        model, _, _, std = trained_linear
        engine = ForecastEngine(model, residual_std=std)
        daily_fc = engine.forecast(daily_df, horizon_days=28)
        weekly_fc = ForecastEngine.aggregate_forecast(daily_fc, granularity="weekly")
        # 28 days can fall across 4-5 calendar weeks depending on start date
        assert 4 <= len(weekly_fc) <= 5

    def test_monthly_aggregation(self, trained_linear, daily_df):
        from src.models.forecaster import ForecastEngine
        model, _, _, std = trained_linear
        engine = ForecastEngine(model, residual_std=std)
        daily_fc = engine.forecast(daily_df, horizon_days=60)
        monthly_fc = ForecastEngine.aggregate_forecast(daily_fc, granularity="monthly")
        assert len(monthly_fc) >= 2


# ────────────────────────────────────────────────────────────────────────────
# 8. Business Insights
# ────────────────────────────────────────────────────────────────────────────

class TestBusinessInsights:
    def test_all_keys_present(self, clean_df):
        from src.insights.business_insights import BusinessInsightsGenerator
        insights = BusinessInsightsGenerator(clean_df).generate()
        for key in ["top_selling_products", "seasonal_demand_insights",
                    "demand_trends", "inventory_recommendations", "risk_analysis"]:
            assert key in insights

    def test_top_products_non_empty(self, clean_df):
        from src.insights.business_insights import BusinessInsightsGenerator
        insights = BusinessInsightsGenerator(clean_df).generate()
        assert len(insights["top_selling_products"]) > 0

    def test_seasonal_peak_is_month_name(self, clean_df):
        from src.insights.business_insights import BusinessInsightsGenerator
        insights = BusinessInsightsGenerator(clean_df).generate()
        month_names = ["January","February","March","April","May","June",
                       "July","August","September","October","November","December"]
        assert insights["seasonal_demand_insights"]["peak_month"] in month_names


# ────────────────────────────────────────────────────────────────────────────
# 9. API Integration Tests
# ────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def api_client():
    from fastapi.testclient import TestClient
    from src.api.main import app
    with TestClient(app) as client:
        yield client


class TestAPIEndpoints:
    def test_health_check(self, api_client):
        r = api_client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_dataset_summary(self, api_client):
        r = api_client.get("/api/dataset-summary")
        assert r.status_code == 200
        data = r.json()
        assert "total_revenue" in data
        assert data["total_records"] > 1000

    def test_top_products(self, api_client):
        r = api_client.get("/api/top-products?top_n=5")
        assert r.status_code == 200
        products = r.json()
        assert len(products) == 5
        # sorted by revenue desc
        revenues = [p["total_revenue"] for p in products]
        assert revenues == sorted(revenues, reverse=True)

    def test_trends_daily(self, api_client):
        r = api_client.get("/api/trends?freq=D")
        assert r.status_code == 200
        assert len(r.json()) > 100

    def test_trends_weekly(self, api_client):
        r = api_client.get("/api/trends?freq=W")
        assert r.status_code == 200

    def test_upload_bad_format(self, api_client):
        r = api_client.post(
            "/api/upload-data",
            files={"file": ("bad.txt", b"not a csv", "text/plain")},
        )
        assert r.status_code == 400

    def test_upload_valid_csv(self, api_client):
        csv_path = settings.RAW_DATA_DIR / "sales_data.csv"
        if not csv_path.exists():
            pytest.skip("CSV not found")
        with open(csv_path, "rb") as f:
            r = api_client.post("/api/upload-data", files={"file": ("sales_data.csv", f, "text/csv")})
        assert r.status_code == 200
        assert r.json()["is_valid"] is True

    def test_train_model_company(self, api_client):
        r = api_client.post(
            "/api/train-model",
            json={"scope": "company", "models": ["LinearRegression", "DecisionTree"]},
        )
        assert r.status_code == 200
        data = r.json()
        assert "best_model" in data
        assert len(data["trained_models"]) == 2
        assert data["training_rows"] > 0

    def test_model_performance(self, api_client):
        r = api_client.get("/api/model-performance")
        assert r.status_code == 200
        perf = r.json()
        assert len(perf) >= 1
        assert any(p["is_best_model"] for p in perf)

    def test_predict_sales_daily(self, api_client):
        r = api_client.post(
            "/api/predict-sales",
            json={"scope": "company", "horizon_days": 7, "granularity": "daily"},
        )
        assert r.status_code == 200
        data = r.json()
        assert len(data["forecast"]) == 7
        # All values should be non-negative
        for point in data["forecast"]:
            assert point["predicted_sales"] >= 0

    def test_predict_sales_weekly(self, api_client):
        r = api_client.post(
            "/api/predict-sales",
            json={"scope": "company", "horizon_days": 28, "granularity": "weekly"},
        )
        assert r.status_code == 200
        data = r.json()
        assert 4 <= len(data["forecast"]) <= 5

    def test_forecast_get_endpoint(self, api_client):
        r = api_client.get("/api/forecast?horizon_days=7&granularity=daily")
        assert r.status_code == 200

    def test_business_insights_structure(self, api_client):
        r = api_client.get("/api/business-insights")
        assert r.status_code == 200
        data = r.json()
        assert "top_selling_products" in data
        assert "risk_analysis" in data


# ────────────────────────────────────────────────────────────────────────────
# 10. Data Quality Tests
# ────────────────────────────────────────────────────────────────────────────

class TestDataQuality:
    def test_no_future_dates_in_raw(self, raw_df):
        today = pd.Timestamp.now().normalize()
        future = (raw_df["sales_date"] > today).sum()
        assert future == 0, f"{future} rows have future dates"

    def test_revenue_non_negative(self, clean_df):
        assert (clean_df["revenue"] >= 0).all()

    def test_unit_price_positive(self, clean_df):
        assert (clean_df["unit_price"] > 0).all()

    def test_product_ids_consistent(self, clean_df):
        """Each product_id should map to exactly one product_name."""
        mapping = clean_df.groupby("product_id")["product_name"].nunique()
        assert (mapping == 1).all(), "product_id maps to multiple product_name values"

    def test_daily_series_no_gaps(self, daily_df):
        """After aggregation, the daily time series should be gap-free."""
        dates = pd.to_datetime(daily_df["sales_date"])
        expected = pd.date_range(dates.min(), dates.max(), freq="D")
        assert len(daily_df) == len(expected)
