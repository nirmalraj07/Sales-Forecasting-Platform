"""
Forecasting Engine
====================
Generates forward-looking predictions using a trained model and recursive
(multi-step) forecasting — each predicted day is fed back in as history so
lag/rolling features stay valid arbitrarily far into the future.

Supports:
  - Daily / weekly / monthly / quarterly aggregated outputs
  - Single product, category, or company-wide forecasting scope
  - Approximate confidence intervals (derived from residual std on the
    held-out test set)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.feature_engineering.feature_builder import FeatureBuilder, FEATURE_COLUMNS
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ForecastEngine:
    def __init__(self, model, target_col: str = "revenue", residual_std: float | None = None):
        """
        model: a fitted sklearn-compatible regressor (.predict(X))
        residual_std: std-dev of test-set residuals, used to build an
                      approximate 95% confidence interval (±1.96σ, widening
                      with the forecast horizon).
        """
        self.model = model
        self.target_col = target_col
        self.residual_std = residual_std or 0.0
        self.feature_builder = FeatureBuilder(target_col=target_col)

    def forecast(self, history_df: pd.DataFrame, horizon_days: int = 30) -> pd.DataFrame:
        """
        history_df: daily aggregated DataFrame with ['sales_date', 'quantity_sold', target_col],
                    sorted ascending, with enough history to cover the longest
                    lag/rolling window (>=30 days recommended).
        Returns a DataFrame with one row per forecasted day.
        """
        working = history_df[["sales_date", "quantity_sold", self.target_col]].copy()
        working["sales_date"] = pd.to_datetime(working["sales_date"])
        working = working.sort_values("sales_date").reset_index(drop=True)

        last_date = working["sales_date"].max()
        forecasts = []

        for step in range(1, horizon_days + 1):
            next_date = last_date + pd.Timedelta(days=step)
            # Append a placeholder row for the day we're about to predict
            placeholder = pd.DataFrame(
                {"sales_date": [next_date], "quantity_sold": [np.nan], self.target_col: [np.nan]}
            )
            extended = pd.concat([working, placeholder], ignore_index=True)

            featured = self.feature_builder.build(extended, drop_warmup_na=False)
            row = featured.iloc[[-1]]

            X = row[FEATURE_COLUMNS].copy()
            # Any remaining NaNs (very short history) -> 0 so predict() doesn't error
            X = X.fillna(0)

            pred = float(self.model.predict(X)[0])
            pred = max(pred, 0.0)

            # Confidence interval widens slightly with horizon (sqrt-of-time heuristic)
            margin = 1.96 * self.residual_std * np.sqrt(step)
            lower = max(pred - margin, 0.0)
            upper = pred + margin
            confidence = float(max(0.0, min(1.0, 1 - (margin / (pred + 1e-6)) * 0.25)))

            forecasts.append(
                {
                    "forecast_date": next_date,
                    "predicted_sales": round(pred, 2),
                    "lower_bound": round(lower, 2),
                    "upper_bound": round(upper, 2),
                    "confidence_score": round(confidence, 4),
                }
            )

            # Feed the prediction back in as "actuals" for the next iteration
            working = pd.concat(
                [
                    working,
                    pd.DataFrame(
                        {
                            "sales_date": [next_date],
                            "quantity_sold": [working["quantity_sold"].tail(28).mean()],
                            self.target_col: [pred],
                        }
                    ),
                ],
                ignore_index=True,
            )

        return pd.DataFrame(forecasts)

    @staticmethod
    def aggregate_forecast(forecast_df: pd.DataFrame, granularity: str = "daily") -> pd.DataFrame:
        """Roll a daily forecast up into weekly / monthly / quarterly buckets."""
        df = forecast_df.copy()
        df["forecast_date"] = pd.to_datetime(df["forecast_date"])

        freq_map = {"daily": "D", "weekly": "W", "monthly": "ME", "quarterly": "QE"}
        if granularity not in freq_map:
            raise ValueError(f"Unknown granularity: {granularity}")
        if granularity == "daily":
            return df

        agg = (
            df.set_index("forecast_date")
            .resample(freq_map[granularity])
            .agg(
                predicted_sales=("predicted_sales", "sum"),
                lower_bound=("lower_bound", "sum"),
                upper_bound=("upper_bound", "sum"),
                confidence_score=("confidence_score", "mean"),
            )
            .reset_index()
        )
        agg["confidence_score"] = agg["confidence_score"].round(4)
        return agg
