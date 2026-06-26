"""
Run the full ML pipeline end-to-end:
  1. Load raw CSV
  2. Clean data
  3. Aggregate to company-wide daily series + engineer features
  4. Chronological train/test split
  5. Train & tune 5 candidate models
  6. Evaluate, pick the best model, save it + comparison table
  7. Generate all EDA + forecast charts
  8. Produce a 30-day forward forecast with the best model

Usage:
    python -m scripts.run_pipeline
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd

from src.config import settings
from src.data_processing.data_loader import DataLoader
from src.data_processing.validator import DataValidator
from src.data_processing.data_cleaner import DataCleaner
from src.feature_engineering.feature_builder import aggregate_daily, FeatureBuilder, FEATURE_COLUMNS
from src.eda.analysis import SalesEDA
from src.eda.visualizations import SalesVisualizer
from src.models.trainer import ModelTrainer, time_series_train_test_split
from src.models.evaluator import ModelEvaluator
from src.models.forecaster import ForecastEngine
from src.insights.business_insights import BusinessInsightsGenerator
from src.utils.logger import get_logger

logger = get_logger(__name__)
TARGET = settings.TARGET_COLUMN


def run():
    logger.info("=" * 70)
    logger.info("STEP 1-2: Load + validate + clean data")
    raw_df = DataLoader.from_csv(settings.RAW_DATA_DIR / "sales_data.csv")
    validation = DataValidator(raw_df).validate()
    if not validation.is_valid:
        raise RuntimeError(f"Dataset failed validation: {validation.errors}")
    clean_df = DataCleaner(raw_df).clean()
    clean_df.to_csv(settings.PROCESSED_DATA_DIR / "sales_data_clean.csv", index=False)

    logger.info("=" * 70)
    logger.info("STEP 3: EDA")
    eda = SalesEDA(clean_df)
    summary = eda.summary_stats()
    logger.info(f"Summary stats: {summary}")

    viz = SalesVisualizer(clean_df)
    viz.sales_trend_chart()
    viz.monthly_revenue_chart()
    viz.product_comparison_chart()
    viz.seasonal_analysis_chart()

    logger.info("=" * 70)
    logger.info("STEP 4: Feature engineering (company-wide daily series)")
    daily = aggregate_daily(clean_df, scope="company")
    featured = FeatureBuilder(target_col=TARGET).build(daily)
    featured.to_csv(settings.PROCESSED_DATA_DIR / "featured_daily.csv", index=False)

    viz.correlation_heatmap(featured_df=featured[FEATURE_COLUMNS + [TARGET]])

    logger.info("=" * 70)
    logger.info("STEP 5: Train/test split (chronological)")
    X_train, X_test, y_train, y_test = time_series_train_test_split(
        featured, FEATURE_COLUMNS, TARGET
    )
    logger.info(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    logger.info("=" * 70)
    logger.info("STEP 6: Train & tune all models")
    trainer = ModelTrainer()
    trained = trainer.train_all(X_train, y_train)

    logger.info("=" * 70)
    logger.info("STEP 7: Evaluate on held-out test set")
    evaluator = ModelEvaluator()
    test_dates = featured.iloc[len(X_train):]["sales_date"].values
    predictions_by_model = {}
    for name, tm in trained.items():
        preds = tm.estimator.predict(X_test)
        preds = preds.clip(min=0)
        predictions_by_model[name] = preds
        evaluator.evaluate(name, y_test, preds)

    comparison = evaluator.comparison_table()
    comparison.to_csv(settings.REPORTS_DIR / "model_comparison.csv", index=False)
    logger.info(f"\n{comparison.to_string(index=False)}")

    best_name = evaluator.best_model(metric="rmse")
    best_model = trained[best_name].estimator
    logger.info(f"BEST MODEL: {best_name}")

    logger.info("=" * 70)
    logger.info("STEP 8: Save best model + all models")
    for name, tm in trained.items():
        trainer.save(name)
    joblib.dump(best_model, settings.MODEL_DIR / "best_model.joblib")
    with open(settings.MODEL_DIR / "best_model_meta.json", "w") as f:
        json.dump(
            {
                "best_model_name": best_name,
                "feature_columns": FEATURE_COLUMNS,
                "target_column": TARGET,
                "test_rmse": float(evaluator.results[best_name].rmse),
            },
            f,
            indent=2,
        )

    # Forecast vs actual chart for the best model
    viz.forecast_vs_actual_chart(
        dates=test_dates,
        actual=y_test.values,
        predicted=predictions_by_model[best_name],
        title=f"Forecast vs Actual — {best_name} (Test Set)",
    )

    # Feature importance (tree-based models expose feature_importances_)
    if hasattr(best_model, "feature_importances_"):
        viz.feature_importance_chart(FEATURE_COLUMNS, best_model.feature_importances_)
    elif hasattr(best_model, "coef_"):
        viz.feature_importance_chart(FEATURE_COLUMNS, abs(best_model.coef_))

    logger.info("=" * 70)
    logger.info("STEP 9: Generate forward forecast (30 days) with best model")
    residual_std = float((y_test.values - predictions_by_model[best_name]).std())
    engine = ForecastEngine(best_model, target_col=TARGET, residual_std=residual_std)
    forecast_30d = engine.forecast(daily, horizon_days=30)
    forecast_30d.to_csv(settings.REPORTS_DIR / "forecast_30_day.csv", index=False)
    logger.info(f"\n{forecast_30d.head(10).to_string(index=False)}")

    logger.info("=" * 70)
    logger.info("STEP 10/11: Business insights")
    insights = BusinessInsightsGenerator(clean_df, forecast_30d).generate()
    with open(settings.REPORTS_DIR / "business_insights.json", "w") as f:
        json.dump(insights, f, indent=2, default=str)
    logger.info(json.dumps(insights, indent=2, default=str))

    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETE")
    return {
        "summary": summary,
        "comparison": comparison.to_dict(orient="records"),
        "best_model": best_name,
        "forecast_head": forecast_30d.head(5).to_dict(orient="records"),
    }


if __name__ == "__main__":
    run()
