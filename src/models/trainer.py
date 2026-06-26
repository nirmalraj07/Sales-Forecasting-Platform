"""
Machine Learning Models Module
=================================
Trains and tunes:
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor
  - Gradient Boosting Regressor
  - XGBoost Regressor

Performs cross-validation and grid-search hyperparameter tuning, then hands
results to `ModelEvaluator` for metric computation and best-model selection.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

from src.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TrainedModel:
    name: str
    estimator: Any
    best_params: dict = field(default_factory=dict)
    cv_rmse: float | None = None


# Hyperparameter grids — kept intentionally compact so the full sweep runs
# quickly on a laptop/CI runner; widen these for a heavier production search.
MODEL_GRID: dict[str, tuple[Any, dict]] = {
    "LinearRegression": (
        LinearRegression(),
        {},
    ),
    "DecisionTree": (
        DecisionTreeRegressor(random_state=settings.RANDOM_STATE),
        {
            "max_depth": [4, 6, 8, None],
            "min_samples_leaf": [1, 3, 5],
        },
    ),
    "RandomForest": (
        RandomForestRegressor(random_state=settings.RANDOM_STATE, n_jobs=-1),
        {
            "n_estimators": [150, 300],
            "max_depth": [6, 10, None],
            "min_samples_leaf": [1, 3],
        },
    ),
    "GradientBoosting": (
        GradientBoostingRegressor(random_state=settings.RANDOM_STATE),
        {
            "n_estimators": [150, 300],
            "learning_rate": [0.03, 0.08],
            "max_depth": [2, 3, 4],
        },
    ),
    "XGBoost": (
        XGBRegressor(
            random_state=settings.RANDOM_STATE, n_jobs=-1, objective="reg:squarederror"
        ),
        {
            "n_estimators": [200, 400],
            "learning_rate": [0.03, 0.08],
            "max_depth": [3, 5],
            "subsample": [0.8, 1.0],
        },
    ),
}


class ModelTrainer:
    """Fits all candidate models with grid-search + time-series CV."""

    def __init__(self, cv_folds: int | None = None):
        self.cv_folds = cv_folds or settings.CV_FOLDS
        self.trained_models: dict[str, TrainedModel] = {}

    def train_all(
        self, X_train: pd.DataFrame, y_train: pd.Series, models: list[str] | None = None
    ) -> dict[str, TrainedModel]:
        names = models or list(MODEL_GRID.keys())
        tscv = TimeSeriesSplit(n_splits=self.cv_folds)

        for name in names:
            estimator, param_grid = MODEL_GRID[name]
            logger.info(f"Training {name} (grid size={_grid_size(param_grid)}) ...")

            if param_grid:
                search = GridSearchCV(
                    estimator,
                    param_grid,
                    cv=tscv,
                    scoring="neg_root_mean_squared_error",
                    n_jobs=-1,
                )
                search.fit(X_train, y_train)
                best_estimator = search.best_estimator_
                best_params = search.best_params_
                cv_rmse = -search.best_score_
            else:
                # Linear Regression: still report CV RMSE via manual TSCV
                scores = []
                for tr_idx, val_idx in tscv.split(X_train):
                    m = LinearRegression().fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
                    pred = m.predict(X_train.iloc[val_idx])
                    rmse = np.sqrt(np.mean((y_train.iloc[val_idx] - pred) ** 2))
                    scores.append(rmse)
                best_estimator = LinearRegression().fit(X_train, y_train)
                best_params = {}
                cv_rmse = float(np.mean(scores))

            self.trained_models[name] = TrainedModel(
                name=name, estimator=best_estimator, best_params=best_params, cv_rmse=cv_rmse
            )
            logger.info(f"{name}: CV RMSE = {cv_rmse:,.2f}  best_params = {best_params}")

        return self.trained_models

    def save(self, name: str, path=None):
        model = self.trained_models[name]
        out_path = path or (settings.MODEL_DIR / f"{name}.joblib")
        joblib.dump(model.estimator, out_path)
        logger.info(f"Saved model '{name}' -> {out_path}")
        return out_path


def _grid_size(param_grid: dict) -> int:
    if not param_grid:
        return 1
    size = 1
    for v in param_grid.values():
        size *= len(v)
    return size


def time_series_train_test_split(
    df: pd.DataFrame, feature_cols: list[str], target_col: str, test_size: float | None = None
):
    """Chronological split (no shuffling) — critical for time series so the
    model is never trained on future data."""
    test_size = test_size or settings.TEST_SIZE
    split_idx = int(len(df) * (1 - test_size))
    train, test = df.iloc[:split_idx], df.iloc[split_idx:]

    X_train, y_train = train[feature_cols], train[target_col]
    X_test, y_test = test[feature_cols], test[target_col]
    return X_train, X_test, y_train, y_test
