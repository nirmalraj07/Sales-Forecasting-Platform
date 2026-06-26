"""
Exploratory Data Analysis (EDA) Module
=========================================
Computes structured analytical summaries (returned as dicts / DataFrames so
they're easy to serve via the API or render in the dashboard):
  - Sales trend analysis
  - Seasonal pattern detection
  - Product performance analysis
  - Customer purchase analysis (proxied via order/transaction patterns)
  - Revenue growth analysis
  - Correlation analysis
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


class SalesEDA:
    def __init__(self, df: pd.DataFrame):
        """df: cleaned transactional sales DataFrame."""
        self.df = df.copy()
        self.df["sales_date"] = pd.to_datetime(self.df["sales_date"])

    # ── 1. Sales trend ───────────────────────────────────
    def sales_trend(self, freq: str = "D") -> pd.DataFrame:
        trend = (
            self.df.set_index("sales_date")
            .resample(freq)
            .agg(quantity_sold=("quantity_sold", "sum"), revenue=("revenue", "sum"))
            .reset_index()
        )
        return trend

    # ── 2. Seasonal pattern detection ───────────────────
    def seasonal_patterns(self) -> dict:
        df = self.df.copy()
        df["month"] = df["sales_date"].dt.month_name()
        df["day_of_week"] = df["sales_date"].dt.day_name()

        monthly = (
            df.groupby("month")["revenue"].sum().reindex(
                [
                    "January", "February", "March", "April", "May", "June",
                    "July", "August", "September", "October", "November", "December",
                ]
            )
        )
        dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        weekday = df.groupby("day_of_week")["revenue"].sum().reindex(dow_order)

        return {
            "monthly_revenue": monthly.to_dict(),
            "day_of_week_revenue": weekday.to_dict(),
            "peak_month": monthly.idxmax(),
            "lowest_month": monthly.idxmin(),
            "peak_day_of_week": weekday.idxmax(),
        }

    # ── 3. Product performance ──────────────────────────
    def product_performance(self, top_n: int = 10) -> pd.DataFrame:
        perf = (
            self.df.groupby(["product_id", "product_name", "category"])
            .agg(
                total_quantity=("quantity_sold", "sum"),
                total_revenue=("revenue", "sum"),
                avg_daily_quantity=("quantity_sold", "mean"),
                num_selling_days=("sales_date", "nunique"),
            )
            .reset_index()
            .sort_values("total_revenue", ascending=False)
        )
        return perf.head(top_n)

    # ── 4. Customer purchase analysis (transaction-pattern proxy) ──
    def purchase_patterns(self) -> dict:
        df = self.df.copy()
        avg_order_value = df["revenue"].sum() / max(len(df), 1)
        avg_units_per_transaction = df["quantity_sold"].mean()
        category_share = (
            df.groupby("category")["revenue"].sum() / df["revenue"].sum() * 100
        ).round(2).to_dict()

        return {
            "avg_transaction_value": round(float(avg_order_value), 2),
            "avg_units_per_transaction": round(float(avg_units_per_transaction), 2),
            "category_revenue_share_pct": category_share,
        }

    # ── 5. Revenue growth analysis ──────────────────────
    def revenue_growth(self) -> pd.DataFrame:
        monthly = (
            self.df.set_index("sales_date")
            .resample("ME")["revenue"]
            .sum()
            .reset_index()
        )
        monthly["mom_growth_pct"] = monthly["revenue"].pct_change() * 100
        monthly["yoy_growth_pct"] = monthly["revenue"].pct_change(12) * 100
        numeric_cols = ["revenue", "mom_growth_pct", "yoy_growth_pct"]
        monthly[numeric_cols] = monthly[numeric_cols].round(2)
        return monthly

    # ── 6. Correlation analysis ─────────────────────────
    def correlation_matrix(self, featured_df: pd.DataFrame | None = None) -> pd.DataFrame:
        """If a feature-engineered daily DataFrame is supplied, correlate the
        engineered features against the target. Otherwise correlate the raw
        numeric transactional columns."""
        if featured_df is not None:
            numeric = featured_df.select_dtypes(include=[np.number])
        else:
            numeric = self.df[["quantity_sold", "unit_price", "revenue"]]
        return numeric.corr()

    def summary_stats(self) -> dict:
        return {
            "date_range": {
                "start": str(self.df["sales_date"].min().date()),
                "end": str(self.df["sales_date"].max().date()),
            },
            "total_records": len(self.df),
            "total_revenue": round(float(self.df["revenue"].sum()), 2),
            "total_units_sold": int(self.df["quantity_sold"].sum()),
            "num_products": int(self.df["product_id"].nunique()),
            "num_categories": int(self.df["category"].nunique()),
            "avg_daily_revenue": round(
                float(self.df.groupby("sales_date")["revenue"].sum().mean()), 2
            ),
        }
