"""
Central configuration for the AI-Based Sales Forecasting System.

All values can be overridden via environment variables or a `.env` file
in the project root (see `.env.example`).
"""
from __future__ import annotations

from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent  # project root


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── App ────────────────────────────────────────────
    APP_NAME: str = "AI-Based Sales Forecasting System"
    ENVIRONMENT: str = "development"  # development | staging | production
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api"

    # ── Database ───────────────────────────────────────
    # Defaults to a local SQLite file so the project runs out-of-the-box
    # without requiring a PostgreSQL server. Set DATABASE_URL to a
    # postgresql+psycopg2:// URL in production (see .env.example).
    DATABASE_URL: str = f"sqlite:///{BASE_DIR / 'data' / 'sales_forecast.db'}"

    # ── Paths ──────────────────────────────────────────
    RAW_DATA_DIR: Path = BASE_DIR / "data" / "raw"
    PROCESSED_DATA_DIR: Path = BASE_DIR / "data" / "processed"
    MODEL_DIR: Path = BASE_DIR / "saved_models"
    REPORTS_DIR: Path = BASE_DIR / "reports"
    FIGURES_DIR: Path = BASE_DIR / "reports" / "figures"

    # ── ML ─────────────────────────────────────────────
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    TARGET_COLUMN: str = "revenue"
    CV_FOLDS: int = 5

    # ── Security (placeholder for future auth) ─────────
    SECRET_KEY: str = "change-me-in-production"

    # ── CORS ─────────────────────────────────────────────
    ALLOWED_ORIGINS: list[str] = ["*"]


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance — import this everywhere instead of
    instantiating Settings() directly."""
    return Settings()


settings = get_settings()

# Ensure required directories exist at import time.
for _dir in (
    settings.RAW_DATA_DIR,
    settings.PROCESSED_DATA_DIR,
    settings.MODEL_DIR,
    settings.REPORTS_DIR,
    settings.FIGURES_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)
