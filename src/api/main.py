"""
AI-Based Sales Forecasting System — FastAPI application entry point.

Run locally:
    uvicorn src.api.main:app --reload --port 8000

Interactive docs:
    http://localhost:8000/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config import settings
from src.database.connection import init_db
from src.api.routes import data_routes, forecast_routes, analytics_routes, export_routes
from src.utils.logger import get_logger
from src.utils.scheduler import start_scheduler, stop_scheduler

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if settings.ENVIRONMENT == "production":
        start_scheduler()
    logger.info(f"{settings.APP_NAME} started in '{settings.ENVIRONMENT}' mode")
    yield
    stop_scheduler()


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "An end-to-end AI-powered sales forecasting platform: data ingestion, "
        "cleaning, feature engineering, multi-model training, evaluation, "
        "forecasting, and business insights, exposed over a REST API."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(data_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(forecast_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(analytics_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(export_routes.router, prefix=settings.API_V1_PREFIX)

STATIC_DIR = Path(__file__).resolve().parent.parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root():
    dashboard_path = STATIC_DIR / "dashboard.html"
    if dashboard_path.exists():
        return HTMLResponse(dashboard_path.read_text())
    return HTMLResponse("<h1>AI Sales Forecasting System</h1><p>See <a href='/docs'>/docs</a>.</p>")


@app.get("/health", tags=["System"])
async def health_check():
    return {"status": "ok", "app": settings.APP_NAME, "environment": settings.ENVIRONMENT}


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled error on {request.method} {request.url.path}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
