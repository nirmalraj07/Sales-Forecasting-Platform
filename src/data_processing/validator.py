"""
Data Validation
================
Runs schema, type, and business-rule checks on incoming sales data and
returns a structured report. Used both by the pipeline and the
`/api/upload-data` endpoint so bad data is caught before it reaches the
model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = [
    "product_id",
    "product_name",
    "category",
    "sales_date",
    "quantity_sold",
    "unit_price",
    "revenue",
]


@dataclass
class ValidationReport:
    is_valid: bool = True
    row_count: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "is_valid": self.is_valid,
            "row_count": self.row_count,
            "errors": self.errors,
            "warnings": self.warnings,
        }


class DataValidator:
    """Validates a raw sales DataFrame before it enters the cleaning stage."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def validate(self) -> ValidationReport:
        report = ValidationReport(row_count=len(self.df))

        # 1. Required columns present
        missing = set(REQUIRED_COLUMNS) - set(self.df.columns)
        if missing:
            report.errors.append(f"Missing required columns: {sorted(missing)}")
            report.is_valid = False
            return report  # can't continue further checks without columns

        # 2. Empty dataset
        if self.df.empty:
            report.errors.append("Dataset contains zero rows.")
            report.is_valid = False
            return report

        # 3. Type checks
        if not pd.api.types.is_numeric_dtype(self.df["quantity_sold"]):
            report.warnings.append("'quantity_sold' is not numeric; will attempt coercion.")
        if not pd.api.types.is_numeric_dtype(self.df["unit_price"]):
            report.warnings.append("'unit_price' is not numeric; will attempt coercion.")
        if not pd.api.types.is_numeric_dtype(self.df["revenue"]):
            report.warnings.append("'revenue' is not numeric; will attempt coercion.")

        # 4. Date parsing
        parsed_dates = pd.to_datetime(self.df["sales_date"], errors="coerce")
        bad_dates = parsed_dates.isna().sum()
        if bad_dates:
            report.warnings.append(f"{bad_dates} rows have unparseable sales_date values.")

        # 5. Negative values
        neg_qty = (pd.to_numeric(self.df["quantity_sold"], errors="coerce") < 0).sum()
        neg_price = (pd.to_numeric(self.df["unit_price"], errors="coerce") < 0).sum()
        if neg_qty:
            report.warnings.append(f"{neg_qty} rows have negative quantity_sold.")
        if neg_price:
            report.warnings.append(f"{neg_price} rows have negative unit_price.")

        # 6. Missing values
        null_counts = self.df[REQUIRED_COLUMNS].isna().sum()
        for col, count in null_counts.items():
            if count > 0:
                report.warnings.append(f"Column '{col}' has {int(count)} missing values.")

        # 7. Duplicate rows
        dup_count = self.df.duplicated(
            subset=["product_id", "sales_date"], keep=False
        ).sum()
        if dup_count:
            report.warnings.append(
                f"{dup_count} rows share the same (product_id, sales_date) — possible duplicates."
            )

        # Hard failure threshold: if more than 50% of rows have missing
        # critical fields, refuse the dataset outright.
        critical_missing_ratio = self.df[["quantity_sold", "unit_price"]].isna().mean().max()
        if critical_missing_ratio > 0.5:
            report.errors.append(
                "Over 50% of critical numeric fields are missing — dataset rejected."
            )
            report.is_valid = False

        logger.info(
            f"Validation complete: valid={report.is_valid}, "
            f"errors={len(report.errors)}, warnings={len(report.warnings)}"
        )
        return report
