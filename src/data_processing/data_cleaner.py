"""
Data Preprocessing Module
==========================
Handles:
  - Missing value imputation
  - Duplicate removal
  - Outlier detection (IQR + z-score) and treatment
  - Data normalization / feature scaling helpers
  - Type coercion and basic transformations
"""
from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataCleaner:
    """Cleans a raw sales DataFrame, producing an analysis-ready dataset."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.cleaning_log: list[str] = []

    # ── Pipeline entry point ────────────────────────────
    def clean(
        self,
        outlier_method: str = "iqr",
        outlier_action: str = "cap",
    ) -> pd.DataFrame:
        self._coerce_types()
        self._remove_duplicates()
        self._handle_missing_values()
        self._detect_and_treat_outliers(method=outlier_method, action=outlier_action)
        self._recompute_revenue()
        self._final_sort()

        logger.info("Cleaning steps applied:")
        for step in self.cleaning_log:
            logger.info(f"  - {step}")

        return self.df

    # ── Steps ────────────────────────────────────────────
    def _coerce_types(self):
        before = len(self.df)
        self.df["sales_date"] = pd.to_datetime(self.df["sales_date"], errors="coerce")
        self.df["quantity_sold"] = pd.to_numeric(self.df["quantity_sold"], errors="coerce")
        self.df["unit_price"] = pd.to_numeric(self.df["unit_price"], errors="coerce")
        self.df["revenue"] = pd.to_numeric(self.df["revenue"], errors="coerce")

        invalid_dates = self.df["sales_date"].isna().sum()
        if invalid_dates:
            self.df = self.df.dropna(subset=["sales_date"])
        self.cleaning_log.append(
            f"Type coercion: dropped {invalid_dates} rows with unparseable dates "
            f"({before} -> {len(self.df)})"
        )

    def _remove_duplicates(self):
        before = len(self.df)
        self.df = self.df.drop_duplicates(
            subset=["product_id", "sales_date"], keep="first"
        ).reset_index(drop=True)
        removed = before - len(self.df)
        self.cleaning_log.append(f"Removed {removed} duplicate (product_id, sales_date) rows")

    def _handle_missing_values(self):
        # Quantity: impute with the product's rolling median (falls back to
        # category median, then global median) rather than a single global
        # constant, since demand varies a lot by product.
        missing_before = int(self.df["quantity_sold"].isna().sum())

        self.df["quantity_sold"] = self.df.groupby("product_id")["quantity_sold"].transform(
            lambda s: s.fillna(s.median())
        )
        self.df["quantity_sold"] = self.df.groupby("category")["quantity_sold"].transform(
            lambda s: s.fillna(s.median())
        )
        global_median = self.df["quantity_sold"].median()
        self.df["quantity_sold"] = self.df["quantity_sold"].fillna(global_median)
        self.df["quantity_sold"] = self.df["quantity_sold"].round().astype(int)

        # Unit price: forward/backward fill within product (price is mostly
        # static per product), then fall back to category mean.
        self.df["unit_price"] = self.df.groupby("product_id")["unit_price"].transform(
            lambda s: s.fillna(s.median())
        )
        self.df["unit_price"] = self.df["unit_price"].fillna(self.df["unit_price"].median())

        self.cleaning_log.append(
            f"Imputed {missing_before} missing quantity_sold values "
            f"(product median -> category median -> global median)"
        )

    def _detect_and_treat_outliers(self, method: str = "iqr", action: str = "cap"):
        col = "quantity_sold"
        flagged = pd.Series(False, index=self.df.index)

        if method == "iqr":
            for _, group in self.df.groupby("product_id"):
                q1, q3 = group[col].quantile([0.25, 0.75])
                iqr = q3 - q1
                lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
                mask = (self.df["product_id"] == group["product_id"].iloc[0]) & (
                    (self.df[col] < lower) | (self.df[col] > upper)
                )
                flagged |= mask
                if action == "cap":
                    self.df.loc[mask & (self.df[col] > upper), col] = upper
                    self.df.loc[mask & (self.df[col] < lower), col] = max(lower, 0)
        elif method == "zscore":
            z = (self.df[col] - self.df[col].mean()) / self.df[col].std()
            flagged = z.abs() > 3
            if action == "cap":
                cap_upper = self.df[col].mean() + 3 * self.df[col].std()
                self.df.loc[flagged, col] = cap_upper

        self.df[col] = self.df[col].clip(lower=0).round().astype(int)
        self.cleaning_log.append(
            f"Outlier detection ({method}): flagged {int(flagged.sum())} rows, action='{action}'"
        )

    def _recompute_revenue(self):
        self.df["revenue"] = (self.df["quantity_sold"] * self.df["unit_price"]).round(2)
        self.cleaning_log.append("Recomputed revenue = quantity_sold * unit_price for consistency")

    def _final_sort(self):
        self.df = self.df.sort_values(["sales_date", "product_id"]).reset_index(drop=True)


# ── Scaling helpers (used by feature engineering before model training) ──
def scale_features(
    df: pd.DataFrame, columns: list[str], method: str = "standard"
) -> tuple[pd.DataFrame, object]:
    """Returns a copy of df with `columns` scaled, plus the fitted scaler
    (needed to inverse-transform predictions / scale new data identically)."""
    scaler = StandardScaler() if method == "standard" else MinMaxScaler()
    out = df.copy()
    out[columns] = scaler.fit_transform(out[columns])
    return out, scaler
