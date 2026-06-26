"""
Model Evaluation Module
==========================
Computes MAE, MSE, RMSE, R², and MAPE for each trained model, persists the
results, and automatically selects the best-performing model (lowest RMSE
by default — configurable).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EvaluationResult:
    model_name: str
    mae: float
    mse: float
    rmse: float
    mape: float
    r2: float

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "mae": round(self.mae, 4),
            "mse": round(self.mse, 4),
            "rmse": round(self.rmse, 4),
            "mape": round(self.mape, 4),
            "r2_score": round(self.r2, 4),
        }


def mean_absolute_percentage_error(y_true, y_pred) -> float:
    y_true, y_pred = np.array(y_true, dtype=float), np.array(y_pred, dtype=float)
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


class ModelEvaluator:
    def __init__(self):
        self.results: dict[str, EvaluationResult] = {}

    def evaluate(self, model_name: str, y_true, y_pred) -> EvaluationResult:
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = float(np.sqrt(mse))
        mape = mean_absolute_percentage_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        result = EvaluationResult(model_name=model_name, mae=mae, mse=mse, rmse=rmse, mape=mape, r2=r2)
        self.results[model_name] = result
        logger.info(
            f"{model_name}: MAE={mae:,.2f} RMSE={rmse:,.2f} MAPE={mape:.2f}% R2={r2:.4f}"
        )
        return result

    def comparison_table(self) -> pd.DataFrame:
        rows = [r.to_dict() for r in self.results.values()]
        df = pd.DataFrame(rows).sort_values("rmse")
        return df.reset_index(drop=True)

    def best_model(self, metric: str = "rmse") -> str:
        """Lower-is-better for mae/mse/rmse/mape; higher-is-better for r2_score."""
        ascending = metric != "r2_score" and metric != "r2"
        key = "r2" if metric in ("r2", "r2_score") else metric
        best = sorted(self.results.values(), key=lambda r: getattr(r, key), reverse=not ascending)[0]
        logger.info(f"Best model selected ({metric}): {best.model_name}")
        return best.model_name
