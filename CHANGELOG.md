# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

_Changes merged to `develop` but not yet released._

---

## [1.0.0] — 2025-01-01

### Added

**Core ML Pipeline**
- `DataLoader` — CSV and PostgreSQL loading with automatic column normalisation
- `DataValidator` — schema, type, and business-rule validation with structured report
- `DataCleaner` — missing value imputation (product median → category median → global median), duplicate removal, IQR-based outlier capping, revenue recomputation
- `FeatureBuilder` — 38 engineered features: day/week/month/quarter/year, weekend and holiday indicators, cyclical sin/cos encodings (month, day-of-week, day-of-year), lag features (1/2/3/7/14/28 days), rolling statistics (7/14/30-day windows), expanding mean, pct change, same-day-of-week-last-week
- `SalesEDA` — sales trend, seasonal patterns, product performance, purchase patterns, revenue growth, correlation analysis
- 7 dark Tokyo-Night themed charts: sales trend, monthly revenue, product comparison, seasonal analysis, forecast vs actual, feature importance, correlation heatmap
- `ModelTrainer` — trains and tunes 5 models with GridSearchCV + TimeSeriesSplit: LinearRegression, DecisionTree, RandomForest, GradientBoosting, XGBoost
- `ModelEvaluator` — MAE, MSE, RMSE, MAPE, R² with automatic best-model selection
- `ForecastEngine` — recursive multi-step forecasting with confidence intervals that widen with horizon (√t · residual σ)
- Multi-scope forecasting: company-wide, per category, per product
- Multi-granularity output: daily, weekly, monthly, quarterly
- `BusinessInsightsGenerator` — top products, growth opportunities (90-day momentum), demand trends, seasonal insights, inventory recommendations, risk analysis

**Advanced Features**
- `AnomalyDetector` — IQR fence, Z-score, Isolation Forest, CUSUM; composite anomaly score (0–1); labels: normal/spike/drop/anomaly/structural_break
- `ExcelReportExporter` — 6-sheet dark-themed openpyxl workbook with embedded Chart.js charts
- `PDFReportExporter` — A4 executive summary with ReportLab (KPI tables, model comparison, forecast preview, chart images)
- `BackgroundScheduler` — APScheduler jobs: weekly retraining (Sun 02:00 UTC), daily forecast (06:00 UTC), 5-minute heartbeat

**REST API (14 Endpoints)**
- `POST /api/upload-data` — CSV upload, validate, clean, store
- `GET /api/dataset-summary` — date range, revenue totals, product counts
- `POST /api/train-model` — train all 5 models, scope-keyed storage
- `GET /api/model-performance` — MAE/RMSE/MAPE/R² comparison
- `POST /api/predict-sales` — forward forecast with granularity
- `GET /api/forecast` — GET shortcut for predict-sales
- `GET /api/trends` — time-series revenue trend (D/W/ME), category filter
- `GET /api/top-products` — top-N products by revenue
- `GET /api/business-insights` — auto-generated growth/inventory/risk insights
- `GET /api/anomalies` — multi-method anomaly detection
- `GET /api/export/excel` — download Excel workbook
- `GET /api/export/pdf` — download PDF report
- `GET /api/scheduler-status` — APScheduler job status
- `POST /api/scheduler/retrain-now` — trigger immediate background retrain

**Infrastructure**
- Interactive dark glassmorphism dashboard (`static/dashboard.html`) with Chart.js
- SQLAlchemy ORM models: `SalesData`, `ForecastResult`, `ModelPerformance`
- SQLite (development) → PostgreSQL (production) without code changes
- Multi-stage Dockerfile (builder + runtime, non-root user, healthcheck)
- Docker Compose stack: API + PostgreSQL 16 + Redis 7
- GitHub Actions CI/CD: lint (Ruff) → test (pytest 78 tests) → Docker build/push → Render deploy
- Postman collection (14 requests, collection variables for baseUrl)

**Testing**
- 78 tests across 14 test classes in 2 test files
- Coverage: data loading, validation, cleaning, feature engineering, EDA, model training, evaluation, forecasting, business insights, API integration, data quality, anomaly detection, Excel/PDF export, scheduler lifecycle

**Documentation**
- `README.md` — full project overview with badges, screenshots, API reference, DB schema, tech stack, contributing guide
- `docs/INSTALLATION.md` — beginner-friendly step-by-step setup (3 dataset options, individual pipeline steps, all output files explained, full troubleshooting)
- `docs/DEPLOYMENT.md` — GitHub repo setup, Git workflow, GitHub Actions, Render, Railway, Docker, AWS EC2 (with Nginx + HTTPS + auto-deploy)
- `CONTRIBUTING.md` — fork/clone/branch/commit/PR workflow, code style guide, test patterns, good first issues
- `CHANGELOG.md` (this file)
- `SECURITY.md`
- `.github/ISSUE_TEMPLATE/` — bug report and feature request templates
- `.github/pull_request_template.md`

---

## Versioning Policy

- **MAJOR** (1.x.x → 2.x.x): breaking API changes (endpoint renamed, response schema changed)
- **MINOR** (1.0.x → 1.1.x): new features, new endpoints (backward compatible)
- **PATCH** (1.0.0 → 1.0.1): bug fixes, documentation, dependency updates

[Unreleased]: https://github.com/nirmalraj07/Sales-Forecasting-Platform/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/nirmalraj07/Sales-Forecasting-Platform/releases/tag/v1.0.0
