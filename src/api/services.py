"""
Service layer shared by the FastAPI routes. Centralizes:
  - access to the current cleaned dataset (CSV-backed, swappable for DB)
  - model train/save/load helpers scoped by company/category/product
  - forecast generation
so routes stay thin and the same logic is reusable from scripts/tests.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import settings
from src.data_processing.data_loader import DataLoader
from src.data_processing.data_cleaner import DataCleaner
from src.feature_engineering.feature_builder import aggregate_daily, FeatureBuilder, FEATURE_COLUMNS
from src.models.trainer import ModelTrainer, time_series_train_test_split
from src.models.evaluator import ModelEvaluator
from src.models.forecaster import ForecastEngine
from src.utils.logger import get_logger

logger = get_logger(__name__)

TARGET = settings.TARGET_COLUMN
PROCESSED_PATH = settings.PROCESSED_DATA_DIR / "sales_data_clean.csv"


def _scope_key(scope: str, scope_value: str | None) -> str:
    if scope == "company":
        return "company"
    safe_value = (scope_value or "unknown").replace("/", "-").replace(" ", "_")
    return f"{scope}__{safe_value}"


def get_clean_dataset() -> pd.DataFrame:
    """Loads the current cleaned dataset, cleaning the raw CSV on first run."""
    if PROCESSED_PATH.exists():
        df = pd.read_csv(PROCESSED_PATH, parse_dates=["sales_date"])
        return df

    raw_path = settings.RAW_DATA_DIR / "sales_data.csv"
    if not raw_path.exists():
        raise FileNotFoundError(
            "No dataset found. POST a CSV to /api/upload-data first, "
            "or run scripts/generate_sample_data.py."
        )
    raw_df = DataLoader.from_csv(raw_path)
    clean_df = DataCleaner(raw_df).clean()
    clean_df.to_csv(PROCESSED_PATH, index=False)
    return clean_df


def ingest_csv(file_path: Path) -> pd.DataFrame:
    """Cleans a newly uploaded CSV and persists it as the active dataset."""
    raw_df = DataLoader.from_csv(file_path)
    clean_df = DataCleaner(raw_df).clean()
    clean_df.to_csv(PROCESSED_PATH, index=False)
    return clean_df


def train_for_scope(scope: str, scope_value: str | None, model_names: list[str] | None = None) -> dict:
    df = get_clean_dataset()
    daily = aggregate_daily(df, scope=scope, scope_value=scope_value)
    featured = FeatureBuilder(target_col=TARGET).build(daily)

    if len(featured) < 60:
        raise ValueError(
            f"Not enough history to train for this scope ({len(featured)} usable rows after "
            f"feature engineering — need at least 60)."
        )

    X_train, X_test, y_train, y_test = time_series_train_test_split(featured, FEATURE_COLUMNS, TARGET)

    trainer = ModelTrainer()
    trained = trainer.train_all(X_train, y_train, models=model_names)

    evaluator = ModelEvaluator()
    for name, tm in trained.items():
        preds = tm.estimator.predict(X_test).clip(min=0)
        evaluator.evaluate(name, y_test, preds)

    best_name = evaluator.best_model(metric="rmse")
    residual_std = float(
        (y_test.values - trained[best_name].estimator.predict(X_test).clip(min=0)).std()
    )

    key = _scope_key(scope, scope_value)
    scope_dir = settings.MODEL_DIR / key
    scope_dir.mkdir(parents=True, exist_ok=True)
    for name, tm in trained.items():
        joblib.dump(tm.estimator, scope_dir / f"{name}.joblib")
    joblib.dump(trained[best_name].estimator, scope_dir / "best_model.joblib")

    meta = {
        "scope": scope,
        "scope_value": scope_value,
        "best_model_name": best_name,
        "residual_std": residual_std,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET,
    }
    with open(scope_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    comparison = evaluator.comparison_table()
    performance = []
    for row in comparison.to_dict(orient="records"):
        row["is_best_model"] = row["model_name"] == best_name
        performance.append(row)

    return {
        "scope": scope,
        "scope_value": scope_value,
        "trained_models": performance,
        "best_model": best_name,
        "training_rows": len(X_train),
        "test_rows": len(X_test),
    }


def _load_scope_model(scope: str, scope_value: str | None, model_name: str | None):
    key = _scope_key(scope, scope_value)
    scope_dir = settings.MODEL_DIR / key

    meta_path = scope_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No trained model found for scope='{scope}' value='{scope_value}'. "
            f"Call POST /api/train-model first."
        )
    with open(meta_path) as f:
        meta = json.load(f)

    filename = f"{model_name}.joblib" if model_name else "best_model.joblib"
    model_path = scope_dir / filename
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = joblib.load(model_path)
    return model, meta


def predict_for_scope(
    scope: str,
    scope_value: str | None,
    horizon_days: int,
    granularity: str,
    model_name: str | None = None,
) -> dict:
    model, meta = _load_scope_model(scope, scope_value, model_name)

    df = get_clean_dataset()
    daily = aggregate_daily(df, scope=scope, scope_value=scope_value)

    engine = ForecastEngine(model, target_col=TARGET, residual_std=meta.get("residual_std", 0.0))
    forecast_daily = engine.forecast(daily, horizon_days=horizon_days)
    forecast_out = ForecastEngine.aggregate_forecast(forecast_daily, granularity=granularity)

    return {
        "scope": scope,
        "scope_value": scope_value,
        "granularity": granularity,
        "model_used": model_name or meta["best_model_name"],
        "forecast": forecast_out.to_dict(orient="records"),
    }


def list_available_models() -> list[str]:
    return ["LinearRegression", "DecisionTree", "RandomForest", "GradientBoosting", "XGBoost"]


def get_model_performance(scope: str = "company", scope_value: str | None = None) -> list[dict]:
    key = _scope_key(scope, scope_value)
    meta_path = settings.MODEL_DIR / key / "meta.json"
    if not meta_path.exists():
        return []
    # Re-derive performance from the most recent comparison CSV if present (company scope, pipeline run)
    comparison_path = settings.REPORTS_DIR / "model_comparison.csv"
    if scope == "company" and comparison_path.exists():
        comp = pd.read_csv(comparison_path)
        with open(meta_path) as f:
            meta = json.load(f)
        records = comp.to_dict(orient="records")
        for r in records:
            r["is_best_model"] = r["model_name"] == meta["best_model_name"]
        return records
    return []
