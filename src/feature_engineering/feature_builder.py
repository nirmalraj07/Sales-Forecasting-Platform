"""
Feature Engineering Module
============================
Builds the full feature set used by the forecasting models:
  - Calendar features      (day, week, month, quarter, year, day-of-week)
  - Weekend / holiday indicators
  - Seasonal features       (cyclical sin/cos encodings)
  - Lag features            (t-1, t-7, t-14, t-28)
  - Rolling statistics      (mean, std, min, max over multiple windows)
  - Expanding / previous-sales-history features

Operates on an aggregated daily time series (either company-wide, a single
category, or a single product) — call `aggregate_daily()` first if you're
starting from raw transactional rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Approximate US federal holidays (month, day) — good enough as a feature
# signal for a synthetic/demo retail dataset; swap in `holidays` package for
# a production deployment with exact regional calendars.
FIXED_HOLIDAYS = {
    (1, 1), (2, 14), (7, 4), (10, 31),
    (11, 24), (11, 25), (11, 28), (11, 29),
    (12, 24), (12, 25), (12, 31),
}


def aggregate_daily(
    df: pd.DataFrame,
    scope: str = "company",
    scope_value: str | None = None,
) -> pd.DataFrame:
    """Collapse transactional rows into a single daily time series.

    scope: 'company' | 'category' | 'product'
    """
    data = df.copy()
    if scope == "category" and scope_value:
        data = data[data["category"] == scope_value]
    elif scope == "product" and scope_value:
        data = data[data["product_id"] == scope_value]

    daily = (
        data.groupby("sales_date")
        .agg(quantity_sold=("quantity_sold", "sum"), revenue=("revenue", "sum"))
        .reset_index()
        .sort_values("sales_date")
    )

    # Fill any missing calendar days with 0 so lag/rolling windows stay valid
    full_range = pd.date_range(daily["sales_date"].min(), daily["sales_date"].max(), freq="D")
    daily = (
        daily.set_index("sales_date")
        .reindex(full_range)
        .rename_axis("sales_date")
        .fillna(0)
        .reset_index()
    )
    return daily


class FeatureBuilder:
    """Adds calendar, lag, rolling, and seasonal features to a daily series."""

    def __init__(self, target_col: str = "revenue"):
        self.target_col = target_col

    def build(self, daily_df: pd.DataFrame, drop_warmup_na: bool = True) -> pd.DataFrame:
        df = daily_df.copy()
        df["sales_date"] = pd.to_datetime(df["sales_date"])
        df = df.sort_values("sales_date").reset_index(drop=True)

        df = self._add_calendar_features(df)
        df = self._add_seasonal_features(df)
        df = self._add_lag_features(df)
        df = self._add_rolling_features(df)
        df = self._add_history_features(df)

        if drop_warmup_na:
            before = len(df)
            df = df.dropna().reset_index(drop=True)
            logger.info(
                f"Feature engineering complete: dropped {before - len(df)} warm-up rows "
                f"(insufficient lag history), {len(df)} rows remain"
            )
        return df

    # ── Calendar / indicator features ───────────────────
    def _add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df["sales_date"].dt
        df["day"] = d.day
        df["day_of_week"] = d.dayofweek  # 0=Mon
        df["week"] = d.isocalendar().week.astype(int)
        df["month"] = d.month
        df["quarter"] = d.quarter
        df["year"] = d.year
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_month_start"] = d.is_month_start.astype(int)
        df["is_month_end"] = d.is_month_end.astype(int)
        df["is_holiday"] = df["sales_date"].apply(
            lambda ts: 1 if (ts.month, ts.day) in FIXED_HOLIDAYS else 0
        )
        return df

    # ── Seasonal cyclical encodings ─────────────────────
    def _add_seasonal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        day_of_year = df["sales_date"].dt.dayofyear
        df["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
        df["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
        return df

    # ── Lag features ─────────────────────────────────────
    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for lag in (1, 2, 3, 7, 14, 28):
            df[f"lag_{lag}"] = df[self.target_col].shift(lag)
        return df

    # ── Rolling statistics / moving averages ────────────
    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for window in (7, 14, 30):
            shifted = df[self.target_col].shift(1)  # avoid leaking current day
            df[f"rolling_mean_{window}"] = shifted.rolling(window).mean()
            df[f"rolling_std_{window}"] = shifted.rolling(window).std()
            df[f"rolling_min_{window}"] = shifted.rolling(window).min()
            df[f"rolling_max_{window}"] = shifted.rolling(window).max()
        return df

    # ── Previous-sales-history / expanding features ─────
    def _add_history_features(self, df: pd.DataFrame) -> pd.DataFrame:
        shifted = df[self.target_col].shift(1)
        df["expanding_mean"] = shifted.expanding(min_periods=7).mean()
        df["pct_change_1"] = df[self.target_col].pct_change(1).shift(1)
        df["pct_change_7"] = df[self.target_col].pct_change(7).shift(1)
        df["same_dow_last_week"] = df[self.target_col].shift(7)
        return df


FEATURE_COLUMNS = [
    "day", "day_of_week", "week", "month", "quarter", "year",
    "is_weekend", "is_month_start", "is_month_end", "is_holiday",
    "month_sin", "month_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_std_7", "rolling_min_7", "rolling_max_7",
    "rolling_mean_14", "rolling_std_14", "rolling_min_14", "rolling_max_14",
    "rolling_mean_30", "rolling_std_30", "rolling_min_30", "rolling_max_30",
    "expanding_mean", "pct_change_1", "pct_change_7", "same_dow_last_week",
]
