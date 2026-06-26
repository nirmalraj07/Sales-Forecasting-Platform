"""
Automated Retraining & Scheduled Forecast Scheduler
======================================================
Uses APScheduler (BackgroundScheduler) to run recurring jobs:

  Job 1 — retrain_models (weekly, Sunday 02:00)
    Re-runs the full ML pipeline on the latest dataset and saves new model
    files, so the system continuously improves as more sales data accumulates.

  Job 2 — generate_forecast (daily, 06:00)
    Uses the current best model to generate and persist a fresh 90-day
    forward forecast, making it instantly available via the GET /api/forecast
    endpoint without requiring a training run.

  Job 3 — health_ping (every 5 min)
    Lightweight internal watchdog that logs scheduler state so ops teams
    have a heartbeat without setting up a separate monitoring service.

Usage — integrate with FastAPI lifespan:

    from src.utils.scheduler import start_scheduler, stop_scheduler

    @asynccontextmanager
    async def lifespan(app):
        start_scheduler()
        yield
        stop_scheduler()

Or run as a standalone daemon:
    python -m src.utils.scheduler
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from src.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_scheduler: BackgroundScheduler | None = None


# ── Individual job functions ──────────────────────────────────────────────────

def job_retrain_models():
    """Full pipeline retraining job — runs every Sunday at 02:00."""
    logger.info("[ SCHEDULER ] Starting scheduled model retraining …")
    try:
        from src.api.services import train_for_scope
        result = train_for_scope(scope="company", scope_value=None)
        logger.info(
            f"[ SCHEDULER ] Retraining complete. Best model: {result['best_model']} "
            f"on {len(result['trained_models'])} models, "
            f"{result['training_rows']} training rows."
        )
        # Write a timestamped audit log entry
        audit_path = settings.REPORTS_DIR / "retraining_audit.jsonl"
        with open(audit_path, "a") as f:
            f.write(json.dumps({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": "retrain_success",
                "best_model": result["best_model"],
                "training_rows": result["training_rows"],
            }) + "\n")
    except Exception as e:
        logger.exception(f"[ SCHEDULER ] Retraining failed: {e}")
        audit_path = settings.REPORTS_DIR / "retraining_audit.jsonl"
        with open(audit_path, "a") as f:
            f.write(json.dumps({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": "retrain_error",
                "error": str(e),
            }) + "\n")


def job_generate_forecast():
    """Daily forecast generation job — runs every day at 06:00."""
    logger.info("[ SCHEDULER ] Generating scheduled 90-day forecast …")
    try:
        from src.api.services import predict_for_scope
        result = predict_for_scope(
            scope="company",
            scope_value=None,
            horizon_days=90,
            granularity="daily",
        )
        fc_df_records = result["forecast"]
        out_path = settings.REPORTS_DIR / "scheduled_forecast_90d.json"
        with open(out_path, "w") as f:
            json.dump({
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "model_used": result["model_used"],
                "horizon_days": 90,
                "forecast": fc_df_records,
            }, f, indent=2, default=str)
        logger.info(
            f"[ SCHEDULER ] Forecast written → {out_path} "
            f"(model={result['model_used']}, {len(fc_df_records)} days)"
        )
    except FileNotFoundError:
        logger.warning(
            "[ SCHEDULER ] No trained model found — skipping scheduled forecast. "
            "Train a model first via POST /api/train-model."
        )
    except Exception as e:
        logger.exception(f"[ SCHEDULER ] Forecast job failed: {e}")


def job_health_ping():
    """5-minute heartbeat — confirms scheduler is alive."""
    next_retrain = "unknown"
    next_forecast = "unknown"
    if _scheduler:
        for job in _scheduler.get_jobs():
            if job.id == "retrain_models":
                next_retrain = str(job.next_run_time)
            elif job.id == "generate_forecast":
                next_forecast = str(job.next_run_time)
    logger.info(
        f"[ SCHEDULER ] ♥ alive | "
        f"next_retrain={next_retrain} | next_forecast={next_forecast}"
    )


# ── Scheduler lifecycle ───────────────────────────────────────────────────────

def start_scheduler() -> BackgroundScheduler:
    """Instantiate and start the scheduler. Call once at app startup."""
    global _scheduler

    if _scheduler and _scheduler.running:
        logger.warning("[ SCHEDULER ] Already running — ignoring start_scheduler() call.")
        return _scheduler

    _scheduler = BackgroundScheduler(timezone="UTC", job_defaults={"misfire_grace_time": 600})

    _scheduler.add_job(
        job_retrain_models,
        trigger=CronTrigger(day_of_week="sun", hour=2, minute=0, timezone="UTC"),
        id="retrain_models",
        name="Weekly model retraining",
        replace_existing=True,
    )

    _scheduler.add_job(
        job_generate_forecast,
        trigger=CronTrigger(hour=6, minute=0, timezone="UTC"),
        id="generate_forecast",
        name="Daily forecast generation",
        replace_existing=True,
    )

    _scheduler.add_job(
        job_health_ping,
        trigger=IntervalTrigger(minutes=5),
        id="health_ping",
        name="Scheduler heartbeat",
        replace_existing=True,
    )

    _scheduler.start()
    logger.info("[ SCHEDULER ] Started — jobs: " + ", ".join(j.id for j in _scheduler.get_jobs()))
    return _scheduler


def stop_scheduler():
    """Gracefully shut down the scheduler. Call on app shutdown."""
    global _scheduler
    if _scheduler and _scheduler.running:
        _scheduler.shutdown(wait=False)
        logger.info("[ SCHEDULER ] Stopped.")
    _scheduler = None


def get_scheduler_status() -> dict:
    """Return current scheduler state for the /health or an /admin endpoint."""
    if not _scheduler or not _scheduler.running:
        return {"running": False, "jobs": []}
    return {
        "running": True,
        "jobs": [
            {
                "id": j.id,
                "name": j.name,
                "next_run_time": str(j.next_run_time),
                "trigger": str(j.trigger),
            }
            for j in _scheduler.get_jobs()
        ],
    }


# ── Standalone daemon entry point ─────────────────────────────────────────────
if __name__ == "__main__":
    import time

    logger.info("Starting Sales Forecast Scheduler as standalone daemon …")
    start_scheduler()
    # Run a first forecast immediately if it hasn't been done today
    job_generate_forecast()

    try:
        while True:
            time.sleep(30)
    except (KeyboardInterrupt, SystemExit):
        stop_scheduler()
        logger.info("Scheduler daemon stopped.")
