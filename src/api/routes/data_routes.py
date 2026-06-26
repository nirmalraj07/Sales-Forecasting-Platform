"""Data APIs: POST /api/upload-data, GET /api/dataset-summary"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from src.api import services
from src.api.schemas import UploadResponse, DatasetSummary
from src.data_processing.data_loader import DataLoader
from src.data_processing.validator import DataValidator
from src.eda.analysis import SalesEDA
from src.utils.logger import get_logger

router = APIRouter(tags=["Data"])
logger = get_logger(__name__)


@router.post("/upload-data", response_model=UploadResponse)
async def upload_data(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        raw_df = DataLoader.from_csv(tmp_path)
        report = DataValidator(raw_df).validate()

        rows_saved = None
        if report.is_valid:
            clean_df = services.ingest_csv(tmp_path)
            rows_saved = len(clean_df)

        return UploadResponse(
            filename=file.filename,
            is_valid=report.is_valid,
            row_count=report.row_count,
            errors=report.errors,
            warnings=report.warnings,
            rows_saved=rows_saved,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        tmp_path.unlink(missing_ok=True)


@router.get("/dataset-summary", response_model=DatasetSummary)
async def dataset_summary():
    try:
        df = services.get_clean_dataset()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    summary = SalesEDA(df).summary_stats()
    return DatasetSummary(**summary)
