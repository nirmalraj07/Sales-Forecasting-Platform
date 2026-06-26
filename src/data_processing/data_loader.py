"""
Data Collection Module
=======================
Handles importing sales data from CSV files or from the configured
database (PostgreSQL in production, SQLite by default).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.config import settings
from src.database.connection import engine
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


class DataLoader:
    """Loads raw sales data from CSV or the database into a DataFrame."""

    @staticmethod
    def from_csv(path: str | Path) -> pd.DataFrame:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        logger.info(f"Loading CSV: {path}")
        df = pd.read_csv(path)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

        df["sales_date"] = pd.to_datetime(df["sales_date"], errors="coerce")
        logger.info(f"Loaded {len(df):,} rows from CSV")
        return df

    @staticmethod
    def from_database(limit: int | None = None) -> pd.DataFrame:
        query = "SELECT * FROM sales_data ORDER BY sales_date"
        if limit:
            query += f" LIMIT {int(limit)}"

        logger.info("Loading sales data from database")
        with engine.connect() as conn:
            df = pd.read_sql(text(query), conn)

        if "sales_date" in df.columns:
            df["sales_date"] = pd.to_datetime(df["sales_date"])
        logger.info(f"Loaded {len(df):,} rows from database")
        return df

    @staticmethod
    def save_to_database(df: pd.DataFrame, if_exists: str = "append") -> int:
        cols = [c for c in REQUIRED_COLUMNS if c in df.columns]
        write_df = df[cols].copy()
        write_df.to_sql("sales_data", engine, if_exists=if_exists, index=False)
        logger.info(f"Wrote {len(write_df):,} rows to database (mode={if_exists})")
        return len(write_df)
