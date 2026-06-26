<div align="center">

<h1>🔮 AI-Based Sales Forecasting System</h1>

<p>
  <strong>An end-to-end, production-ready platform for retail sales prediction.</strong><br/>
  From raw CSV ingestion → multi-model ML training → live REST API → interactive dark dashboard.
</p>

<!-- Badges -->
<p>
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/FastAPI-0.112-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/XGBoost-2.1-EC5C24?style=for-the-badge" alt="XGBoost"/>
  <img src="https://img.shields.io/badge/PostgreSQL-16-336791?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL"/>
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker"/>
</p>

<p>
  <img src="https://img.shields.io/badge/Tests-78%20Passing-brightgreen?style=flat-square" alt="Tests"/>
  <img src="https://img.shields.io/badge/Coverage-85%25-brightgreen?style=flat-square" alt="Coverage"/>
  <img src="https://img.shields.io/badge/API%20Endpoints-14-blue?style=flat-square" alt="Endpoints"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square" alt="License"/>
  <img src="https://img.shields.io/badge/PRs-Welcome-brightgreen?style=flat-square" alt="PRs Welcome"/>
</p>

<p>
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-features">Features</a> •
  <a href="#-api-reference">API Docs</a> •
  <a href="#-project-structure">Structure</a> •
  <a href="docs/INSTALLATION.md">Installation</a> •
  <a href="docs/DEPLOYMENT.md">Deployment</a> •
  <a href="#-contributing">Contributing</a>
</p>

</div>

---

## 📸 Screenshots

| Dark Dashboard          | Forecast vs Actual                       | Feature Importance                       |
|-------------------------|------------------------------------------|------------------------------------------|
| `http://localhost:8000` | `reports/figures/forecast_vs_actual.png` | `reports/figures/feature_importance.png` |


| Sales Trend                                  | Seasonal Analysis                       | Model Comparison             |
|----------------------------------------------|-----------------------------------------|------------------------------|
| `reports/figures/sales_trend_line_chart.png` | `reports/figures/seasonal_analysis.png` | `GET /api/model-performance` |

> All charts use a **Tokyo Night** dark colour palette with neon accents — suitable for both portfolio presentations and production dashboards.

---

## ✨ Features

### 🧠 Machine Learning Pipeline
- **5 algorithms** trained and compared in every run: Linear Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost
- **Grid-search hyperparameter tuning** with **TimeSeriesSplit cross-validation** — no future data leakage
- **38 engineered features** per daily row: calendar, lag (1/2/3/7/14/28 days), rolling statistics (7/14/30-day windows), cyclical sin/cos encodings, holiday and weekend indicators
- **Automatic best-model selection** by RMSE on a chronological held-out test set
- **Recursive multi-step forecasting** — each predicted day is fed back as history, enabling arbitrarily long horizons

### 📊 Forecasting Engine
- Forecast **daily, weekly, monthly, or quarterly** revenue
- Scope: **company-wide**, **per category**, or **per product**
- **Confidence intervals** that widen realistically with forecast horizon (√t scaling of residual σ)
- **30-day, 90-day, 365-day** horizons supported out of the box

### 🚨 Anomaly Detection
- **4 complementary detectors**: IQR fence, Z-score, Isolation Forest, CUSUM change-point
- Per-day composite score (0–1) and human-readable labels: `normal | spike | drop | structural_break`
- Fully parametric — adjust `contamination` via API query param

### 📤 Report Export
- **Excel workbook**: 6 dark-themed sheets with embedded charts (Summary, Forecast, Model Comparison, Top Products, Insights, Anomalies)
- **PDF report**: executive A4 summary with KPI tables, model comparison, 10-day forecast preview, and embedded chart images

### 🔌 REST API (14 Endpoints)
- Full **FastAPI** backend with auto-generated Swagger UI (`/docs`) and ReDoc (`/redoc`)
- Upload CSV → validate → clean → store in one `POST` call
- CORS-enabled, lifespan-managed, production-ready

### ⏰ Automated Scheduler
- **APScheduler** background jobs: weekly model retraining (Sundays 02:00 UTC) + daily forecast generation (06:00 UTC)
- Trigger retraining on-demand via `POST /api/scheduler/retrain-now`
- Audit log at `reports/retraining_audit.jsonl`

### 🐳 Production Infrastructure
- **Multi-stage Dockerfile** (builder + slim runtime, non-root user)
- **Docker Compose** stack: API + PostgreSQL 16 + Redis
- **GitHub Actions** CI/CD: lint → test → Docker build → Render auto-deploy
- Zero-config **SQLite** locally, **PostgreSQL** in production — same codebase, no changes

---

## ⚡ Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/nirmalraj07/Sales-Forecasting-Platform.git
cd Sales-Forecasting-Platform

# 2. Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Generate the sample dataset (3 years · 18 products · 5 categories)
python -m scripts.generate_sample_data

# 4. Run the full ML pipeline (trains all 5 models, saves artifacts)
python -m scripts.run_pipeline

# 5. Start the API server
uvicorn src.api.main:app --reload --port 8000
```

Then open:
- **Dashboard** → http://localhost:8000
- **Swagger UI** → http://localhost:8000/docs
- **ReDoc** → http://localhost:8000/redoc

### 🐳 Or use Docker (zero setup)

```bash
docker compose up --build
# API live at http://localhost:8000
```

---

# 🏗️ Project Architecture

```text

CSV Dataset
      │
      ▼
Data Validation
      │
      ▼
Data Cleaning
      │
      ▼
Feature Engineering
      │
      ▼
Model Training
      │
      ▼
Model Evaluation
      │
      ▼
Forecast Generation
      │
      ▼
Analytics & Insights
      │
      ▼
REST API + Dashboard
```

---

## 📐 Project Structure

```
ai-sales-forecasting/
│
├── src/                            # All application source code
│   ├── config.py                   # Central settings (pydantic-settings, .env)
│   │
│   ├── database/
│   │   ├── models.py               # SQLAlchemy ORM: SalesData, ForecastResult, ModelPerformance
│   │   └── connection.py           # Engine, session factory, init_db()
│   │
│   ├── data_processing/
│   │   ├── data_loader.py          # Load from CSV or PostgreSQL
│   │   ├── validator.py            # Schema + business-rule validation
│   │   └── data_cleaner.py         # Dedup, median imputation, IQR outlier capping
│   │
│   ├── feature_engineering/
│   │   └── feature_builder.py      # 38 calendar/lag/rolling/seasonal features
│   │
│   ├── eda/
│   │   ├── analysis.py             # Trend, seasonal, product, growth, correlation
│   │   └── visualizations.py       # 7 Matplotlib/Seaborn charts + Plotly JSON
│   │
│   ├── models/
│   │   ├── trainer.py              # 5-model grid-search + TimeSeriesCV pipeline
│   │   ├── evaluator.py            # MAE, MSE, RMSE, MAPE, R² + best-model selector
│   │   ├── forecaster.py           # Recursive multi-step forecast engine
│   │   └── anomaly.py              # IQR + Z-score + Isolation Forest + CUSUM
│   │
│   ├── insights/
│   │   └── business_insights.py    # Growth opps, inventory recs, risk flags
│   │
│   ├── dashboard/
│   │   └── report_exporter.py      # Excel (openpyxl) + PDF (ReportLab) exporters
│   │
│   ├── api/
│   │   ├── main.py                 # FastAPI app + CORS + lifespan + static files
│   │   ├── schemas.py              # Pydantic I/O models (request & response)
│   │   ├── services.py             # Service layer shared by all routes
│   │   └── routes/
│   │       ├── data_routes.py      # POST /upload-data · GET /dataset-summary
│   │       ├── forecast_routes.py  # POST /train-model · GET /model-performance …
│   │       ├── analytics_routes.py # GET /trends · /top-products · /business-insights
│   │       └── export_routes.py    # GET /export/excel · /export/pdf · /anomalies
│   │
│   └── utils/
│       ├── logger.py               # Structured stdout logger
│       └── scheduler.py            # APScheduler background jobs
│
├── scripts/
│   ├── generate_sample_data.py     # Synthetic 3-year retail dataset generator
│   └── run_pipeline.py             # Full end-to-end ML pipeline runner
│
├── tests/
│   ├── conftest.py                 # Pytest config + shared fixtures
│   ├── test_all.py                 # 54 core unit + integration tests
│   └── test_advanced.py            # 24 anomaly, export & scheduler tests
│
├── static/
│   └── dashboard.html              # Dark glassmorphism dashboard (Chart.js)
│
├── data/
│   ├── raw/                        # Original uploaded CSVs
│   └── processed/                  # Cleaned + feature-engineered data
│
├── saved_models/                   # Trained .joblib files per scope
├── reports/
│   └── figures/                    # 7 generated PNG charts (Tokyo Night theme)
│
├── docs/
│   ├── INSTALLATION.md             # Step-by-step setup guide (beginner-friendly)
│   ├── DEPLOYMENT.md               # Render · Railway · AWS EC2 · Docker guides
│   └── postman_collection.json     # Import into Postman to test all endpoints
│
├── .github/
│   └── workflows/
│       └── ci.yml                  # Lint → Test → Docker build → Deploy
│
├── Dockerfile                      # Multi-stage production Docker image
├── docker-compose.yml              # API + PostgreSQL + Redis stack
├── requirements.txt                # Pinned production dependencies
├── pyproject.toml                  # Build config, ruff, pytest, coverage settings
├── .env.example                    # Environment variable template
├── .gitignore
└── README.md
```

---

## 🔌 API Reference

### Base URL
```
Local:      http://localhost:8000/api
Production: https://your-app.onrender.com/api
```

### Data Endpoints

| Method | Path               | Description                                                                        |
|--------|--------------------|------------------------------------------------------------------------------------|
| `POST` | `/upload-data`     | Upload a sales CSV. Validates, cleans, and stores it as the active dataset.        |
| `GET`  | `/dataset-summary` | Date range, total revenue, units sold, product/category counts, avg daily revenue. |

**Example — Upload CSV:**
```bash
curl -X POST http://localhost:8000/api/upload-data \
  -F "file=@data/raw/sales_data.csv"
```
```json
{
  "filename": "sales_data.csv",
  "is_valid": true,
  "row_count": 19271,
  "errors": [],
  "warnings": ["25 duplicate rows removed"],
  "rows_saved": 19246
}
```

---

### Forecasting Endpoints

| Method | Path                 | Description                                                                           |
|--------|----------------------|---------------------------------------------------------------------------------------|
| `POST` | `/train-model`       | Train & tune all 5 models with TimeSeriesCV. Scope: `company \| category \| product`. |
| `GET`  | `/model-performance` | MAE / RMSE / MAPE / R² for each trained model, best model flagged.                    |
| `POST` | `/predict-sales`     | Forward revenue forecast: daily / weekly / monthly / quarterly.                       |
| `GET`  | `/forecast`          | GET shortcut for predict-sales with query params.                                     |

**Example — Train models:**
```bash
curl -X POST http://localhost:8000/api/train-model \
  -H "Content-Type: application/json" \
  -d '{"scope": "company"}'
```
```json
{
  "scope": "company",
  "scope_value": null,
  "best_model": "LinearRegression",
  "training_rows": 850,
  "test_rows": 213,
  "trained_models": [
    { "model_name": "LinearRegression", "mae": 1810.67, "rmse": 2951.09, "r2_score": 0.7858, "is_best_model": true },
    { "model_name": "XGBoost",          "mae": 1944.86, "rmse": 2999.27, "r2_score": 0.7788, "is_best_model": false }
  ]
}
```

**Example — Monthly 6-month forecast:**
```bash
curl -X POST http://localhost:8000/api/predict-sales \
  -H "Content-Type: application/json" \
  -d '{"scope":"company","horizon_days":180,"granularity":"monthly"}'
```
```json
{
  "scope": "company",
  "granularity": "monthly",
  "model_used": "LinearRegression",
  "forecast": [
    { "forecast_date": "2026-01-31", "predicted_sales": 612450.80, "lower_bound": 558320.10, "upper_bound": 666581.50, "confidence_score": 0.912 },
    { "forecast_date": "2026-02-28", "predicted_sales": 588220.40, "lower_bound": 527890.30, "upper_bound": 648550.50, "confidence_score": 0.897 }
  ]
}
```

---

### Analytics Endpoints

| Method | Path                 | Description                                                                                   |
|--------|----------------------|-----------------------------------------------------------------------------------------------|
| `GET`  | `/trends`            | Time-series revenue trend. `freq`: `D`=daily, `W`=weekly, `ME`=monthly. Filter by `category`. |
| `GET`  | `/top-products`      | Top-N products by total revenue. `top_n` (default 10).                                        |
| `GET`  | `/business-insights` | Auto-generated growth opportunities, inventory recommendations, and risk flags.               |

---

### Export & Anomaly Endpoints

| Method | Path                     | Description                                                                |
|--------|--------------------------|----------------------------------------------------------------------------|
| `GET`  | `/export/excel`          | Download full Excel workbook (6 sheets with embedded charts).              |
| `GET`  | `/export/pdf`            | Download PDF executive summary with chart images.                          |
| `GET`  | `/anomalies`             | Multi-method anomaly detection (IQR + Z-score + Isolation Forest + CUSUM). |
| `GET`  | `/scheduler-status`      | APScheduler job list and next run times.                                   |
| `POST` | `/scheduler/retrain-now` | Trigger immediate background model retraining.                             |

---

## 📊 Model Performance Results

Results on the synthetic 3-year dataset (80/20 chronological split, ~1,065 training rows):

| Rank  | Model                 | MAE    | RMSE   | MAPE   | R²        |
|-------|-----------------------|--------|--------|--------|-----------|
| 1     | **Linear Regression** | $1,811 | $2,951 | 9.11%  | **0.786** |
| 2     | XGBoost               | $1,945 | $2,999 | 8.76%  | 0.779     |
| 3     | Random Forest         | $2,108 | $3,297 | 9.38%  | 0.733     |
| 4     | Gradient Boosting     | $2,215 | $3,356 | 9.80%  | 0.723     |
| 5     | Decision Tree         | $2,827 | $4,533 | 11.61% | 0.495     |

> Linear Regression with 38 engineered features (especially holiday and weekend indicators + lag/rolling stats) outperforms tree-based models on this clean periodic series — a common result in time-series ML. XGBoost edges ahead on noisier real-world datasets.

---

## 🗄️ Database Schema

```sql
-- Historical and imported sales records
CREATE TABLE sales_data (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id    VARCHAR(50)  NOT NULL,
    product_name  VARCHAR(255) NOT NULL,
    category      VARCHAR(100) NOT NULL,
    sales_date    DATE         NOT NULL,
    quantity_sold INTEGER      NOT NULL DEFAULT 0,
    unit_price    FLOAT        NOT NULL,
    revenue       FLOAT        NOT NULL
);

-- Generated forward-looking forecasts
CREATE TABLE forecast_results (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    forecast_date    DATE         NOT NULL,
    scope            VARCHAR(20)  NOT NULL,  -- company | category | product
    scope_value      VARCHAR(100),
    granularity      VARCHAR(10)  NOT NULL,  -- daily | weekly | monthly | quarterly
    predicted_sales  FLOAT        NOT NULL,
    confidence_score FLOAT,
    lower_bound      FLOAT,
    upper_bound      FLOAT,
    model_name       VARCHAR(100) NOT NULL,
    created_at       DATETIME
);

-- Per-model evaluation metrics from each training run
CREATE TABLE model_performance (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name    VARCHAR(100) NOT NULL,
    mae           FLOAT        NOT NULL,
    rmse          FLOAT        NOT NULL,
    mse           FLOAT        NOT NULL,
    mape          FLOAT        NOT NULL,
    r2_score      FLOAT        NOT NULL,
    is_best_model INTEGER      DEFAULT 0,
    training_date DATETIME
);
```

---

# 📥 Example Usage

## Upload Sales Data

```bash
curl -X POST http://localhost:8000/api/upload-data \
-F "file=@sales.csv"
```

## Train Model

```bash
curl -X POST http://localhost:8000/api/train-model \
-H "Content-Type: application/json" \
-d '{"scope":"company"}'
```

## Predict Future Sales

```bash
curl -X POST http://localhost:8000/api/predict-sales \
-H "Content-Type: application/json" \
-d '{"scope":"company","horizon_days":30}'
```

---


## 🧪 Testing

```bash
# Run all 78 tests
pytest tests/ -v

# With HTML coverage report
pytest tests/ --cov=src --cov-report=html
open htmlcov/index.html

# Run only fast unit tests
pytest tests/ -m unit

# Run only API integration tests
pytest tests/test_all.py::TestAPIEndpoints -v

# Run anomaly + export tests
pytest tests/test_advanced.py -v
```

**Test coverage breakdown (78 tests):**

| Module                      | Tests |
|-----------------------------|-------|
| Data Loading                |   4   |
| Validation                  |   3   |
| Cleaning                    |   5   |
| Feature Engineering         |   6   |
| EDA Analysis                |   4   |
| Model Training & Evaluation |   5   |
| Forecasting Engine          |   6   |
| Business Insights           |   3   |
| API Integration (core)      |  12   |
| Data Quality                |   5   |
| Anomaly Detection           |   7   |
| Report Export (Excel + PDF) |   6   |
| Scheduler Lifecycle         |   4   |
| Export API Endpoints        |   8   |

---

## 🚀 Deployment

Three deployment targets are fully documented in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md):

| Platform    | Best For                | Free Tier | Setup Time |
|-------------|-------------------------|-----------|------------|
| **Render**  | Portfolio demos         |    Yes    | ~10 min    |
| **Railway** | Dev/staging             |    Yes    | ~5 min     |
| **AWS EC2** | Production              |     No    | ~30 min    |
| **Docker**  | Any cloud / self-hosted |     —     | ~5 min     |

---

## 🤝 Contributing

Contributions are welcome! Here is how to get started:

### 1. Fork and clone
```bash
git clone https://github.com/nirmalraj07/Sales-Forecasting-Platform.git
cd Sales-Forecasting-Platform
```

### 2. Create a feature branch
```bash
# Branch naming: type/short-description
git checkout -b feature/add-lstm-model
git checkout -b fix/forecast-weekly-aggregation
git checkout -b docs/update-deployment-guide
```

### 3. Set up the dev environment
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install ruff          # linter
```

### 4. Make your changes and test
```bash
# Run linter
ruff check src/ scripts/ tests/

# Run full test suite
pytest tests/ -v

# Ensure all 78 tests pass before submitting
```

### 5. Commit with conventional commit messages
```bash
# Format: type(scope): description
git commit -m "feat(models): add LSTM model for sequence forecasting"
git commit -m "fix(api): handle empty forecast_df in export route"
git commit -m "test(anomaly): add edge case for all-zero revenue series"
git commit -m "docs: update AWS deployment section with new AMI IDs"
```

### 6. Open a Pull Request
- Target: `main` branch
- Title: follow the conventional commit format
- Description: what changed and why; link to any related issues
- Ensure the CI workflow passes (lint → test → Docker build)

### Good First Issues
- Add a new ML model (LSTM, Prophet, SARIMA)
- Add `product_id` filter to `/api/trends`
- Add email alert when anomaly score > threshold
- Add dark/light toggle to the dashboard
- Write tests for `src/eda/visualizations.py`

---

## 📦 Tech Stack

| Layer             | Technology                  | Version         |
|-------------------|-----------------------------|-----------------|
| Language          | Python                      | 3.12+           |
| API Framework     | FastAPI + Uvicorn           | 0.112 / 0.30    |
| ML Core           | scikit-learn                | 1.5             |
| Gradient Boosting | XGBoost                     | 2.1             |
| Data Processing   | pandas, NumPy               | 2.2, 1.26       |
| Visualization     | Matplotlib, Seaborn, Plotly | 3.9, 0.13, 5.23 |
| Frontend          | Vanilla JS + Chart.js       | 4.4             |
| ORM               | SQLAlchemy                  | 2.0             |
| Database (dev)    | SQLite                      | built-in        |
| Database (prod)   | PostgreSQL                  | 16              |
| Configuration     | pydantic-settings           | 2.4             |
| Serialization     | Pydantic                    | 2.8             |
| Model Persistence | joblib                      | 1.4             |
| Scheduling        | APScheduler                 | 3.10            |
| Excel Export      | openpyxl                    | 3.1             |
| PDF Export        | ReportLab                   | 4.2             |
| Testing           | pytest + httpx              | 8.3 / 0.27      |
| Linting           | Ruff                        | 0.5             |
| Containerization  | Docker + Compose            | 24+             |
| CI/CD             | GitHub Actions              | —               |

---

## 📄 License

```
This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

```

---

## 👤 Author

<div align="center">

**Nirmal Raj**
Python Developer | AI & Machine Learning Enthusiast

[![GitHub](https://img.shields.io/badge/GitHub-nirmalraj07-181717?style=for-the-badge&logo=github)](https://github.com/nirmalraj07)

*Built with ❤️ in Tamil Nadu, India*

</div>

---

### Connect With Me

* GitHub: https://github.com/nirmalraj07
* LinkedIn: https://linkedin.com/in/nirmalraj007
* Email: dnirmalraj07@gmail.com

---

<div align="center">
  <sub>⭐ If you found this project useful, consider giving it a star on GitHub. Happy Coding! 🚀</sub>
</div>

