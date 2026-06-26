"""
Generates a realistic synthetic sales dataset so the whole pipeline can be
run, tested, and demonstrated end-to-end without needing a real retailer's
data on day one.

The data simulates 3 years of daily sales across 5 categories / 18 products,
with:
  - an overall upward business growth trend
  - yearly seasonality (Nov/Dec holiday spike, summer lull)
  - day-of-week effects (weekend lift)
  - named holiday spikes
  - random demand noise + occasional promo / stockout shocks

Run directly:  python -m scripts.generate_sample_data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

RANDOM_STATE = settings.RANDOM_STATE
rng = np.random.default_rng(RANDOM_STATE)

START_DATE = "2023-01-01"
END_DATE = "2025-12-31"

CATEGORIES = {
    "Electronics": [
        ("ELEC-001", "Wireless Earbuds Pro", 49.99),
        ("ELEC-002", "Smartwatch Series X", 129.99),
        ("ELEC-003", "Bluetooth Speaker Mini", 34.99),
        ("ELEC-004", "USB-C Fast Charger", 19.99),
    ],
    "Home & Kitchen": [
        ("HOME-001", "Stainless Steel Cookware Set", 89.99),
        ("HOME-002", "Air Fryer 5L", 64.99),
        ("HOME-003", "Memory Foam Pillow", 24.99),
        ("HOME-004", "Ceramic Coffee Mug Set", 14.99),
    ],
    "Fashion": [
        ("FASH-001", "Men's Running Shoes", 59.99),
        ("FASH-002", "Women's Denim Jacket", 44.99),
        ("FASH-003", "Unisex Backpack", 39.99),
        ("FASH-004", "Cotton T-Shirt Pack (3)", 17.99),
    ],
    "Beauty & Personal Care": [
        ("BEAU-001", "Vitamin C Serum", 22.99),
        ("BEAU-002", "Hair Dryer Pro", 34.99),
        ("BEAU-003", "Electric Toothbrush", 27.99),
    ],
    "Sports & Outdoors": [
        ("SPRT-001", "Yoga Mat Premium", 21.99),
        ("SPRT-002", "Adjustable Dumbbell Set", 79.99),
        ("SPRT-003", "Insulated Water Bottle", 12.99),
    ],
}

# Fixed-date "holiday" demand spikes (month, day, lift multiplier, label)
HOLIDAYS = [
    (1, 1, 1.6, "New Year"),
    (2, 14, 1.4, "Valentine's Day"),
    (7, 4, 1.3, "Independence Day"),
    (10, 31, 1.3, "Halloween"),
    (11, 24, 2.6, "Black Friday"),  # approx; not exact floating date but fine for synthetic data
    (11, 25, 2.2, "Black Friday Weekend"),
    (12, 24, 1.8, "Christmas Eve"),
    (12, 25, 0.3, "Christmas Day (stores closed)"),
    (12, 31, 1.5, "New Year's Eve"),
]


def _seasonal_multiplier(day_of_year: int, days_in_year: int = 365) -> float:
    """Smooth annual seasonality: low in Jan/Feb, rising into a Nov/Dec peak."""
    angle = 2 * np.pi * (day_of_year - 45) / days_in_year
    return 1.0 + 0.35 * np.sin(angle - np.pi / 2) + 0.15 * np.sin(2 * angle)


def _holiday_multiplier(date: pd.Timestamp) -> float:
    for month, day, lift, _label in HOLIDAYS:
        if date.month == month and date.day == day:
            return lift
    return 1.0


def generate_dataset() -> pd.DataFrame:
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    total_days = len(dates)
    rows = []

    for category, products in CATEGORIES.items():
        # Each category has its own baseline popularity and growth rate
        category_base = rng.uniform(8, 22)
        category_growth = rng.uniform(0.00010, 0.00045)  # daily compounding growth

        for product_id, product_name, unit_price in products:
            product_popularity = rng.uniform(0.6, 1.6)
            weekend_lift = rng.uniform(1.15, 1.45)
            noise_scale = rng.uniform(0.12, 0.22)
            launch_offset = rng.integers(0, 60)  # some products "launch" slightly later

            for i, date in enumerate(dates):
                if i < launch_offset:
                    continue

                day_of_year = date.timetuple().tm_yday
                trend = (1 + category_growth) ** i
                seasonal = _seasonal_multiplier(day_of_year)
                holiday = _holiday_multiplier(date)
                weekend = weekend_lift if date.weekday() >= 5 else 1.0

                # Occasional promo (5% of days) or stockout (1.5% of days)
                shock = 1.0
                rnd = rng.random()
                if rnd < 0.015:
                    shock = 0.0  # stockout
                elif rnd < 0.065:
                    shock = rng.uniform(1.4, 1.9)  # promo spike

                base_demand = category_base * product_popularity * trend
                noisy = base_demand * seasonal * holiday * weekend * shock
                noisy *= rng.normal(1.0, noise_scale)

                quantity = max(0, int(round(noisy)))
                revenue = round(quantity * unit_price, 2)

                rows.append(
                    {
                        "product_id": product_id,
                        "product_name": product_name,
                        "category": category,
                        "sales_date": date.strftime("%Y-%m-%d"),
                        "quantity_sold": quantity,
                        "unit_price": unit_price,
                        "revenue": revenue,
                    }
                )

    df = pd.DataFrame(rows)
    df.insert(0, "id", range(1, len(df) + 1))
    df["sales_date"] = pd.to_datetime(df["sales_date"])
    df = df.sort_values(["sales_date", "category", "product_id"]).reset_index(drop=True)
    df["id"] = range(1, len(df) + 1)

    # Inject a small amount of realistic dirtiness for the cleaning module
    # to demonstrate handling missing values, duplicates, and outliers.
    dirty_idx = rng.choice(df.index, size=int(len(df) * 0.004), replace=False)
    df.loc[dirty_idx, "quantity_sold"] = np.nan

    dup_rows = df.sample(n=25, random_state=RANDOM_STATE)
    df = pd.concat([df, dup_rows], ignore_index=True)

    outlier_idx = rng.choice(df.index, size=15, replace=False)
    df.loc[outlier_idx, "quantity_sold"] = df.loc[outlier_idx, "quantity_sold"].fillna(0) * 25 + 500

    return df


def main():
    df = generate_dataset()
    out_path = settings.RAW_DATA_DIR / "sales_data.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"Generated {len(df):,} rows -> {out_path}")
    logger.info(f"Date range: {df['sales_date'].min().date()} to {df['sales_date'].max().date()}")
    logger.info(f"Categories: {df['category'].nunique()}  Products: {df['product_id'].nunique()}")
    logger.info(f"Total simulated revenue: ${df['revenue'].sum():,.2f}")


if __name__ == "__main__":
    main()
