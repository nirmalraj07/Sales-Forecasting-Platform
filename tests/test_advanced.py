"""
Additional tests covering:
  - Anomaly detection (IQR, z-score, Isolation Forest, CUSUM, composite)
  - Excel & PDF report export
  - Scheduler lifecycle
  - Export API endpoints
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings


# ── Shared daily fixture ──────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def daily_df_module():
    from src.data_processing.data_loader import DataLoader
    from src.data_processing.data_cleaner import DataCleaner
    from src.feature_engineering.feature_builder import aggregate_daily

    csv_path = settings.RAW_DATA_DIR / "sales_data.csv"
    if not csv_path.exists():
        pytest.skip("Raw dataset not found — run generate_sample_data.py first")

    df = DataLoader.from_csv(csv_path)
    clean_df = DataCleaner(df).clean()
    return aggregate_daily(clean_df, scope="company")


# ═════════════════════════════════════════════════════════════════════════════
# Anomaly Detection Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestAnomalyDetector:
    def test_returns_correct_columns(self, daily_df_module):
        from src.models.anomaly import AnomalyDetector
        result = AnomalyDetector().detect(daily_df_module, target_col="revenue")
        for col in ["sales_date", "revenue", "zscore", "iqr_flag",
                    "isolation_score", "cusum_flag", "anomaly_score", "label"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_same_length_as_input(self, daily_df_module):
        from src.models.anomaly import AnomalyDetector
        result = AnomalyDetector().detect(daily_df_module)
        assert len(result) == len(daily_df_module)

    def test_anomaly_score_range(self, daily_df_module):
        from src.models.anomaly import AnomalyDetector
        result = AnomalyDetector().detect(daily_df_module)
        assert result["anomaly_score"].between(0, 1).all()

    def test_labels_are_valid(self, daily_df_module):
        from src.models.anomaly import AnomalyDetector
        result = AnomalyDetector().detect(daily_df_module)
        valid_labels = {"normal", "spike", "drop", "anomaly", "structural_break"}
        assert set(result["label"].unique()).issubset(valid_labels)

    def test_spike_injection_detected(self):
        """Artificially inject a massive spike and confirm it gets flagged."""
        from src.models.anomaly import AnomalyDetector
        dates = pd.date_range("2024-01-01", periods=120, freq="D")
        rng = np.random.default_rng(0)
        revenues = rng.normal(20000, 3000, size=120)
        revenues[60] = 200000   # extreme spike

        df = pd.DataFrame({"sales_date": dates, "revenue": revenues})
        result = AnomalyDetector(contamination=0.05).detect(df)
        spike_row = result[result["sales_date"] == pd.Timestamp("2024-03-01")]
        assert len(spike_row) == 1
        assert spike_row.iloc[0]["anomaly_score"] > 0.5, "Injected spike not detected"

    def test_summary_keys(self, daily_df_module):
        from src.models.anomaly import AnomalyDetector
        detector = AnomalyDetector()
        result = detector.detect(daily_df_module)
        summary = detector.summary(result)
        for key in ["total_days_analysed", "anomalies_detected",
                    "anomaly_rate_pct", "top_anomalies"]:
            assert key in summary

    def test_contamination_affects_count(self, daily_df_module):
        """Higher contamination → more anomalies flagged by IsolationForest."""
        from src.models.anomaly import AnomalyDetector
        r_low  = AnomalyDetector(contamination=0.02).detect(daily_df_module)
        r_high = AnomalyDetector(contamination=0.15).detect(daily_df_module)
        # More contamination should generally flag as many or more days
        flagged_low  = (r_low["anomaly_score"]  >= 0.5).sum()
        flagged_high = (r_high["anomaly_score"] >= 0.5).sum()
        assert flagged_high >= flagged_low


# ═════════════════════════════════════════════════════════════════════════════
# Report Export Tests
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def export_inputs(daily_df_module):
    from src.data_processing.data_loader import DataLoader
    from src.data_processing.data_cleaner import DataCleaner
    from src.eda.analysis import SalesEDA

    csv_path = settings.RAW_DATA_DIR / "sales_data.csv"
    df = DataLoader.from_csv(csv_path)
    clean_df = DataCleaner(df).clean()
    summary = SalesEDA(clean_df).summary_stats()
    top_products = SalesEDA(clean_df).product_performance(top_n=5)
    model_comparison = pd.DataFrame(services_get_model_comparison())
    insights = {"demand_trends": {"direction": "increasing", "last_4_week_avg_revenue": 25000,
                                   "prior_4_week_avg_revenue": 22000, "change_pct": 13.6},
                "seasonal_demand_insights": {"peak_month": "November", "lowest_month": "February",
                                              "peak_day_of_week": "Saturday"}}
    forecast_df = pd.DataFrame({
        "forecast_date": pd.date_range("2026-01-01", periods=10),
        "predicted_sales": [22000.0] * 10,
        "lower_bound": [18000.0] * 10,
        "upper_bound": [26000.0] * 10,
        "confidence_score": [0.85] * 10,
    })
    return summary, forecast_df, model_comparison, top_products, insights


def services_get_model_comparison():
    """Helper to pull model comparison without importing services (circular)."""
    comp_path = settings.REPORTS_DIR / "model_comparison.csv"
    if comp_path.exists():
        return pd.read_csv(comp_path).to_dict(orient="records")
    return [{"model_name": "LinearRegression", "mae": 1811, "mse": 8709801,
             "rmse": 2951, "mape": 9.1, "r2_score": 0.786, "is_best_model": True}]


class TestExcelExport:
    def test_excel_file_created(self, export_inputs, tmp_path):
        from src.dashboard.report_exporter import ExcelReportExporter
        summary, forecast_df, model_comparison, top_products, insights = export_inputs
        exporter = ExcelReportExporter()
        out_path = exporter.export(
            summary=summary, forecast_df=forecast_df,
            model_comparison=model_comparison, top_products=top_products,
            insights=insights, out_path=tmp_path / "test_report.xlsx",
        )
        assert out_path.exists()
        assert out_path.stat().st_size > 3_000, "Excel file suspiciously small"

    def test_excel_has_expected_sheets(self, export_inputs, tmp_path):
        from src.dashboard.report_exporter import ExcelReportExporter
        import openpyxl
        summary, forecast_df, model_comparison, top_products, insights = export_inputs
        exporter = ExcelReportExporter()
        out_path = exporter.export(
            summary=summary, forecast_df=forecast_df,
            model_comparison=model_comparison, top_products=top_products,
            insights=insights, out_path=tmp_path / "test_report2.xlsx",
        )
        wb = openpyxl.load_workbook(out_path)
        sheet_names = [s.lower() for s in wb.sheetnames]
        assert any("summary" in s for s in sheet_names)
        assert any("forecast" in s for s in sheet_names)
        assert any("model" in s for s in sheet_names)

    def test_excel_with_anomaly_sheet(self, export_inputs, daily_df_module, tmp_path):
        from src.dashboard.report_exporter import ExcelReportExporter
        from src.models.anomaly import AnomalyDetector
        import openpyxl
        summary, forecast_df, model_comparison, top_products, insights = export_inputs
        anomaly_df = AnomalyDetector().detect(daily_df_module)
        anomaly_df["sales_date"] = anomaly_df["sales_date"].dt.strftime("%Y-%m-%d")
        exporter = ExcelReportExporter()
        out_path = exporter.export(
            summary=summary, forecast_df=forecast_df,
            model_comparison=model_comparison, top_products=top_products,
            insights=insights, anomaly_df=anomaly_df,
            out_path=tmp_path / "test_report_anomaly.xlsx",
        )
        wb = openpyxl.load_workbook(out_path)
        assert any("anomal" in s.lower() for s in wb.sheetnames)


class TestPDFExport:
    def test_pdf_file_created(self, export_inputs, tmp_path):
        from src.dashboard.report_exporter import PDFReportExporter
        summary, forecast_df, model_comparison, _, insights = export_inputs
        exporter = PDFReportExporter()
        out_path = exporter.export(
            summary=summary, forecast_df=forecast_df,
            model_comparison=model_comparison, insights=insights,
            out_path=tmp_path / "test_report.pdf",
        )
        assert out_path.exists()
        assert out_path.stat().st_size > 2_000

    def test_pdf_is_valid_pdf(self, export_inputs, tmp_path):
        from src.dashboard.report_exporter import PDFReportExporter
        summary, forecast_df, model_comparison, _, insights = export_inputs
        exporter = PDFReportExporter()
        out_path = exporter.export(
            summary=summary, forecast_df=forecast_df,
            model_comparison=model_comparison, insights=insights,
            out_path=tmp_path / "test_report2.pdf",
        )
        # PDF files start with %PDF-
        with open(out_path, "rb") as f:
            header = f.read(5)
        assert header == b"%PDF-"

    def test_pdf_with_figure_images(self, export_inputs, tmp_path):
        from src.dashboard.report_exporter import PDFReportExporter
        summary, forecast_df, model_comparison, _, insights = export_inputs
        fig_paths = [str(p) for p in settings.FIGURES_DIR.glob("*.png")]
        exporter = PDFReportExporter()
        out_path = exporter.export(
            summary=summary, forecast_df=forecast_df,
            model_comparison=model_comparison, insights=insights,
            figure_paths=fig_paths[:2],   # just 2 charts to keep test fast
            out_path=tmp_path / "test_report_figs.pdf",
        )
        assert out_path.exists()
        # File with images should be larger than without
        assert out_path.stat().st_size > 50_000


# ═════════════════════════════════════════════════════════════════════════════
# Scheduler Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestScheduler:
    def test_start_stop_lifecycle(self):
        from src.utils.scheduler import start_scheduler, stop_scheduler, get_scheduler_status
        sched = start_scheduler()
        assert sched.running
        status = get_scheduler_status()
        assert status["running"] is True
        assert len(status["jobs"]) >= 3   # retrain, forecast, heartbeat
        stop_scheduler()
        status_after = get_scheduler_status()
        assert status_after["running"] is False

    def test_job_ids_present(self):
        from src.utils.scheduler import start_scheduler, stop_scheduler, get_scheduler_status
        start_scheduler()
        status = get_scheduler_status()
        job_ids = {j["id"] for j in status["jobs"]}
        assert "retrain_models" in job_ids
        assert "generate_forecast" in job_ids
        assert "health_ping" in job_ids
        stop_scheduler()

    def test_double_start_is_safe(self):
        from src.utils.scheduler import start_scheduler, stop_scheduler
        start_scheduler()
        start_scheduler()  # should not raise
        stop_scheduler()

    def test_stop_without_start_is_safe(self):
        from src.utils.scheduler import stop_scheduler
        stop_scheduler()  # should not raise even if not running


# ═════════════════════════════════════════════════════════════════════════════
# Export API Endpoint Tests
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def api_client_extended():
    from fastapi.testclient import TestClient
    from src.api.main import app
    with TestClient(app) as client:
        yield client


class TestExportAPIEndpoints:
    def test_anomalies_endpoint(self, api_client_extended):
        r = api_client_extended.get("/api/anomalies?summary_only=true")
        assert r.status_code == 200
        data = r.json()
        assert "total_days_analysed" in data
        assert "anomalies_detected" in data
        assert "anomaly_rate_pct" in data

    def test_anomalies_full_response(self, api_client_extended):
        r = api_client_extended.get("/api/anomalies?contamination=0.05")
        assert r.status_code == 200
        data = r.json()
        assert "anomalies" in data
        assert "summary" in data
        assert data["scope"] == "company"

    def test_anomalies_invalid_contamination(self, api_client_extended):
        r = api_client_extended.get("/api/anomalies?contamination=0.99")
        assert r.status_code == 422   # FastAPI validation error

    def test_excel_export_returns_xlsx(self, api_client_extended):
        r = api_client_extended.get("/api/export/excel?horizon_days=7")
        assert r.status_code == 200
        assert "spreadsheetml" in r.headers["content-type"]
        assert len(r.content) > 5_000

    def test_pdf_export_returns_pdf(self, api_client_extended):
        r = api_client_extended.get("/api/export/pdf?horizon_days=7")
        assert r.status_code == 200
        assert "pdf" in r.headers["content-type"]
        assert r.content[:4] == b"%PDF"

    def test_scheduler_status_endpoint(self, api_client_extended):
        r = api_client_extended.get("/api/scheduler-status")
        assert r.status_code == 200
        data = r.json()
        assert "running" in data

    def test_retrain_now_endpoint(self, api_client_extended):
        r = api_client_extended.post("/api/scheduler/retrain-now")
        assert r.status_code == 200
        assert "message" in r.json()
