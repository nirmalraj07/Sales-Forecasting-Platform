# 📦 Installation Guide

> **Complete step-by-step guide for beginners.** Every command is explained. No assumed knowledge beyond basic terminal use.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Environment Setup](#2-environment-setup)
3. [Project Installation](#3-project-installation)
4. [Dataset Setup](#4-dataset-setup)
5. [Running the ML Pipeline](#5-running-the-ml-pipeline)
6. [API Setup](#6-api-setup)
7. [Dashboard Setup](#7-dashboard-setup)
8. [Testing](#8-testing)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Prerequisites

Before starting, ensure you have the following installed. Click each link if you need to install them.

| Tool | Minimum Version | Check Command | Download |
|------|----------------|---------------|----------|
| Python | 3.12+ | `python --version` | [python.org](https://www.python.org/downloads/) |
| pip | 23+ | `pip --version` | Bundled with Python |
| Git | 2.40+ | `git --version` | [git-scm.com](https://git-scm.com/downloads) |
| Docker *(optional)* | 24+ | `docker --version` | [docker.com](https://www.docker.com/get-started/) |

### Checking your Python version

```bash
python --version
# Expected output: Python 3.12.x
# If you see Python 2.x, try: python3 --version
```

> **Windows users:** Use `python` instead of `python3` throughout this guide.  
> **Mac/Linux users:** You may need to use `python3` and `pip3`.

---

## 2. Environment Setup

### Step 2.1 — Install Python 3.12 (if not already installed)

**Windows:**
1. Download the installer from https://www.python.org/downloads/
2. Run the installer. **Check the box** "Add Python to PATH" before clicking Install.
3. Open a new terminal and verify: `python --version`

**macOS:**
```bash
# Using Homebrew (recommended)
brew install python@3.12

# Or download from python.org
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install python3.12 python3.12-venv python3.12-pip -y
```

---

### Step 2.2 — Create a virtual environment

A virtual environment keeps this project's packages separate from other Python projects on your system.

```bash
# Navigate to your projects folder first
cd ~/projects    # Mac/Linux
# or
cd C:\Users\YourName\projects    # Windows

# Create the virtual environment
python -m venv .venv
```

This creates a `.venv` folder containing an isolated Python installation.

---

### Step 2.3 — Activate the virtual environment

You **must** activate the environment every time you open a new terminal to work on this project.

**Mac/Linux:**
```bash
source .venv/bin/activate
```

**Windows (Command Prompt):**
```cmd
.venv\Scripts\activate.bat
```

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**How to know it is activated:** Your terminal prompt will show `(.venv)` at the beginning:
```
(.venv) nirmal@machine:~/projects/sales-forecast$
```

---

## 3. Project Installation

### Step 3.1 — Clone the repository

```bash
git clone https://github.com/nirmalraj07/ai-sales-forecasting.git
cd ai-sales-forecasting
```

> Don't have the repository yet? If you downloaded a ZIP file, extract it and `cd` into the folder.

---

### Step 3.2 — Install all dependencies

Make sure your virtual environment is activated (you should see `(.venv)` in your prompt), then run:

```bash
pip install -r requirements.txt
```

This installs all required packages. It takes 2–5 minutes depending on your internet speed.

**What gets installed:**

| Package | Purpose |
|---------|---------|
| `pandas` | Data loading, cleaning, and manipulation |
| `numpy` | Numerical computing |
| `scikit-learn` | Linear Regression, Random Forest, Gradient Boosting |
| `xgboost` | XGBoost regressor |
| `fastapi` | REST API framework |
| `uvicorn` | ASGI web server for FastAPI |
| `sqlalchemy` | Database ORM (works with SQLite and PostgreSQL) |
| `plotly` | Interactive visualizations |
| `matplotlib` | Static chart generation |
| `seaborn` | Statistical chart styling |
| `openpyxl` | Excel report export |
| `reportlab` | PDF report generation |
| `apscheduler` | Background scheduled jobs |
| `joblib` | Model saving/loading |
| `pytest` | Test runner |

---

### Step 3.3 — Set up environment variables

```bash
# Copy the example file
cp .env.example .env
```

Open `.env` in any text editor and review the settings. For local development, the defaults are fine — no changes needed. The app will use SQLite (no database server required).

```env
# .env  — default values work for local development
ENVIRONMENT=development
DATABASE_URL=sqlite:///./data/sales_forecast.db
SECRET_KEY=change-me-in-production
```

> For production, replace `DATABASE_URL` with your PostgreSQL URL and set a strong `SECRET_KEY`.

---

### Step 3.4 — Verify the installation

```bash
python -c "
import pandas, numpy, sklearn, xgboost, fastapi, sqlalchemy, plotly
print('✅ All packages imported successfully')
print(f'   pandas     {pandas.__version__}')
print(f'   numpy      {numpy.__version__}')
print(f'   sklearn    {sklearn.__version__}')
print(f'   xgboost    {xgboost.__version__}')
print(f'   fastapi    {fastapi.__version__}')
"
```

Expected output:
```
✅ All packages imported successfully
   pandas     2.2.x
   numpy      1.26.x
   sklearn    1.5.x
   xgboost    2.1.x
   fastapi    0.112.x
```

---

## 4. Dataset Setup

The system needs sales data to work. You have three options.

---

### Option A — Generate sample data (recommended for first run)

This script creates 3 years of realistic synthetic retail sales data with built-in seasonality, trends, holidays, and noise:

```bash
python -m scripts.generate_sample_data
```

Expected output:
```
2025-01-01 10:00:00 | INFO | Generated 19,296 rows -> data/raw/sales_data.csv
2025-01-01 10:00:00 | INFO | Date range: 2023-01-08 to 2025-12-31
2025-01-01 10:00:00 | INFO | Categories: 5  Products: 18
2025-01-01 10:00:00 | INFO | Total simulated revenue: $21,274,186.57
```

The generated file is saved at `data/raw/sales_data.csv`.

---

### Option B — Import your own CSV

Your CSV must have these columns (names are case-insensitive):

```
product_id, product_name, category, sales_date, quantity_sold, unit_price, revenue
```

**Example CSV structure:**
```csv
product_id,product_name,category,sales_date,quantity_sold,unit_price,revenue
ELEC-001,Wireless Earbuds Pro,Electronics,2024-01-01,25,49.99,1249.75
ELEC-001,Wireless Earbuds Pro,Electronics,2024-01-02,18,49.99,899.82
HOME-001,Air Fryer 5L,Home & Kitchen,2024-01-01,12,64.99,779.88
```

**Supported date formats:** `YYYY-MM-DD`, `DD/MM/YYYY`, `MM/DD/YYYY`

**Placing your file:**
```bash
# Copy your file into the raw data folder
cp /path/to/your/sales_data.csv data/raw/sales_data.csv
```

Or use the upload API (covered in [Step 6](#6-api-setup)).

---

### Option C — Import from PostgreSQL

If you have an existing PostgreSQL database with sales data:

1. Set your database URL in `.env`:
   ```env
   DATABASE_URL=postgresql+psycopg2://user:password@host:5432/dbname
   ```

2. Ensure the `sales_data` table exists with the correct schema (see README → Database Schema).

3. The API will load data from the database automatically when the CSV is absent.

---

### Validate your dataset

```bash
python -c "
from src.data_processing.data_loader import DataLoader
from src.data_processing.validator import DataValidator

df = DataLoader.from_csv('data/raw/sales_data.csv')
report = DataValidator(df).validate()
print('Valid:', report.is_valid)
print('Rows:', report.row_count)
if report.errors:   print('Errors:', report.errors)
if report.warnings: print('Warnings (first 3):', report.warnings[:3])
"
```

---

## 5. Running the ML Pipeline

### The full pipeline (recommended — does everything at once)

```bash
python -m scripts.run_pipeline
```

This single command runs all 11 steps automatically:

```
STEP 1-2: Load + validate + clean data
STEP 3:   Exploratory Data Analysis → saves 7 charts to reports/figures/
STEP 4:   Feature engineering → 38 features per daily row
STEP 5:   Chronological 80/20 train/test split
STEP 6:   Train & tune 5 models with GridSearchCV + TimeSeriesCV
STEP 7:   Evaluate all models → saves reports/model_comparison.csv
STEP 8:   Save all model .joblib files → saved_models/
STEP 9:   Generate 30-day forward forecast → reports/forecast_30_day.csv
STEP 10:  Store predictions
STEP 11:  Generate business insights → reports/business_insights.json
```

**Expected runtime:** 3–8 minutes (depends on CPU; grid search is the slow part).

**Expected final output:**
```
BEST MODEL: LinearRegression
model_name             mae        rmse    mape    r2_score
LinearRegression    1810.67    2951.09    9.11      0.786
XGBoost             1944.86    2999.27    8.76      0.779
RandomForest        2107.55    3296.93    9.38      0.733
GradientBoosting    2215.34    3356.21    9.80      0.723
DecisionTree        2826.61    4532.95   11.61      0.495

PIPELINE COMPLETE ✅
```

---

### Running individual steps

If you want to explore each module separately:

```bash
# Step 1: Load and inspect raw data
python -c "
from src.data_processing.data_loader import DataLoader
df = DataLoader.from_csv('data/raw/sales_data.csv')
print(df.shape)
print(df.dtypes)
print(df.head())
"

# Step 2: Clean data
python -c "
from src.data_processing.data_loader import DataLoader
from src.data_processing.data_cleaner import DataCleaner
df = DataLoader.from_csv('data/raw/sales_data.csv')
clean = DataCleaner(df).clean()
print('After cleaning:', clean.shape)
print('Nulls remaining:', clean.isna().sum().sum())
"

# Step 3: Feature engineering
python -c "
from src.data_processing.data_loader import DataLoader
from src.data_processing.data_cleaner import DataCleaner
from src.feature_engineering.feature_builder import aggregate_daily, FeatureBuilder
df = DataLoader.from_csv('data/raw/sales_data.csv')
clean = DataCleaner(df).clean()
daily = aggregate_daily(clean, scope='company')
featured = FeatureBuilder(target_col='revenue').build(daily)
print('Feature columns:', featured.shape[1])
print(featured.columns.tolist())
"

# Step 4: Run EDA and generate charts
python -c "
from src.data_processing.data_loader import DataLoader
from src.data_processing.data_cleaner import DataCleaner
from src.eda.visualizations import SalesVisualizer
df = DataLoader.from_csv('data/raw/sales_data.csv')
clean = DataCleaner(df).clean()
viz = SalesVisualizer(clean)
viz.sales_trend_chart()
viz.monthly_revenue_chart()
viz.product_comparison_chart()
viz.seasonal_analysis_chart()
viz.correlation_heatmap()
print('Charts saved to reports/figures/')
"

# Step 5: Train a quick model (LinearRegression only, for speed)
python -c "
from src.api.services import train_for_scope
result = train_for_scope('company', None, models=['LinearRegression'])
print('Best model:', result['best_model'])
print('Test rows:', result['test_rows'])
"
```

---

### Understanding the output files

After the pipeline runs, these files are created:

```
data/
  processed/
    sales_data_clean.csv      ← Cleaned dataset (no nulls, no dupes, no outliers)
    featured_daily.csv        ← Daily series with all 38 features

saved_models/
  LinearRegression.joblib     ← Trained Linear Regression model
  RandomForest.joblib         ← Trained Random Forest model
  GradientBoosting.joblib     ← Trained Gradient Boosting model
  XGBoost.joblib              ← Trained XGBoost model
  DecisionTree.joblib         ← Trained Decision Tree model
  best_model.joblib           ← Copy of the best model (company-wide)
  best_model_meta.json        ← Metadata: which model won, feature list, RMSE
  company/                    ← Scope-specific models (used by the API)
    best_model.joblib
    meta.json

reports/
  model_comparison.csv        ← Side-by-side metric table
  forecast_30_day.csv         ← 30-day forward forecast
  business_insights.json      ← Auto-generated business insights
  figures/
    sales_trend_line_chart.png
    monthly_revenue_chart.png
    product_sales_comparison.png
    seasonal_analysis.png
    forecast_vs_actual.png
    feature_importance.png
    correlation_heatmap.png
```

---

## 6. API Setup

### Step 6.1 — Start the FastAPI server

```bash
uvicorn src.api.main:app --reload --port 8000
```

**`--reload`** means the server automatically restarts when you edit any source file — great for development.

Expected output:
```
INFO:     Started server process [12345]
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

---

### Step 6.2 — Access the Swagger UI

Open your browser and navigate to:

```
http://localhost:8000/docs
```

This is an **interactive API explorer** where you can test every endpoint without writing any code. Click on any endpoint, click "Try it out", fill in the parameters, and click "Execute".

![Swagger UI shows all 14 endpoints organised into groups: System, Data, Forecasting, Analytics, Export & Anomalies]

---

### Step 6.3 — Test your first API call

**Option A — Browser (Swagger UI):**
1. Go to `http://localhost:8000/docs`
2. Click `GET /api/dataset-summary`
3. Click "Try it out" → "Execute"
4. View the JSON response

**Option B — curl (terminal):**
```bash
# Health check
curl http://localhost:8000/health

# Dataset summary
curl http://localhost:8000/api/dataset-summary

# Top 5 products
curl "http://localhost:8000/api/top-products?top_n=5"

# Train all models
curl -X POST http://localhost:8000/api/train-model \
  -H "Content-Type: application/json" \
  -d '{"scope": "company"}'

# Get a 30-day daily forecast
curl -X POST http://localhost:8000/api/predict-sales \
  -H "Content-Type: application/json" \
  -d '{"scope":"company","horizon_days":30,"granularity":"daily"}'
```

**Option C — Postman:**
1. Open Postman
2. Click "Import" → select `docs/postman_collection.json`
3. Set the `baseUrl` variable to `http://localhost:8000`
4. Run any request from the collection

---

### Step 6.4 — Upload your own data via API

```bash
curl -X POST http://localhost:8000/api/upload-data \
  -F "file=@/path/to/your/sales_data.csv"
```

The response tells you whether the file is valid and how many rows were saved:
```json
{
  "filename": "sales_data.csv",
  "is_valid": true,
  "row_count": 5000,
  "errors": [],
  "warnings": ["12 duplicate (product_id, sales_date) rows removed"],
  "rows_saved": 4988
}
```

---

### Running in production mode (no auto-reload)

```bash
# Single worker (minimum)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Multiple workers for better throughput (use on a multi-core server)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

---

## 7. Dashboard Setup

### Step 7.1 — Access the dashboard

The dashboard is automatically served by the FastAPI server. With the server running:

```
http://localhost:8000
```

The dashboard is a single HTML page (`static/dashboard.html`) that calls the live API and renders:
- **KPI cards** — total revenue, units sold, avg daily revenue, best model info
- **Revenue trend + forecast chart** — historical weekly revenue with the 30-day prediction overlaid
- **Model performance table** — all 5 models with RMSE, R², and best-model badge
- **Top products bar chart** — horizontal bar chart of revenue by product
- **Business insights panel** — auto-generated growth opportunities, demand trend, seasonal notes

> **Note:** The forecast section of the dashboard requires a trained model. Run `POST /api/train-model` or `python -m scripts.run_pipeline` first.

---

### Step 7.2 — View generated chart files

All static charts are saved to `reports/figures/` after running the pipeline:

```bash
# On Mac — open all charts
open reports/figures/*.png

# On Linux
xdg-open reports/figures/sales_trend_line_chart.png

# On Windows
start reports\figures\sales_trend_line_chart.png
```

| Chart File | What it Shows |
|------------|---------------|
| `sales_trend_line_chart.png` | Daily revenue over 3 years showing growth trend + seasonality |
| `monthly_revenue_chart.png` | Bar chart of revenue per month |
| `product_sales_comparison.png` | Horizontal bar: top 10 products by total revenue |
| `seasonal_analysis.png` | Revenue by month (left) and day-of-week (right) |
| `forecast_vs_actual.png` | Actual vs predicted on the test period |
| `feature_importance.png` | Top 15 features by importance (best model) |
| `correlation_heatmap.png` | Feature-to-feature and feature-to-target correlation matrix |

---

### Step 7.3 — Download reports

```bash
# Download Excel report (opens in Excel/LibreOffice)
curl -O http://localhost:8000/api/export/excel

# Download PDF executive summary
curl -O http://localhost:8000/api/export/pdf
```

Or just click the links from Swagger UI at `http://localhost:8000/docs`.

---

## 8. Testing

### Run all 78 tests

```bash
pytest tests/ -v
```

Expected final output:
```
=================== 78 passed in 163.64s ===================
```

---

### Run with coverage report

```bash
# Terminal coverage summary
pytest tests/ --cov=src --cov-report=term-missing

# HTML report (open in browser)
pytest tests/ --cov=src --cov-report=html
open htmlcov/index.html   # Mac
# or: start htmlcov/index.html  (Windows)
```

---

### Run specific test groups

```bash
# Only data processing tests (fast, ~5 seconds)
pytest tests/test_all.py::TestDataLoader \
       tests/test_all.py::TestDataValidator \
       tests/test_all.py::TestDataCleaner -v

# Only feature engineering tests
pytest tests/test_all.py::TestFeatureBuilder -v

# Only model training and evaluation
pytest tests/test_all.py::TestModelTrainer -v

# Only API tests (requires clean dataset + trained model)
pytest tests/test_all.py::TestAPIEndpoints -v

# Only anomaly detection tests
pytest tests/test_advanced.py::TestAnomalyDetector -v

# Only export tests (Excel + PDF)
pytest tests/test_advanced.py::TestExcelExport \
       tests/test_advanced.py::TestPDFExport -v

# Only scheduler tests
pytest tests/test_advanced.py::TestScheduler -v
```

---

### What each test class covers

**`tests/test_all.py`** — Core pipeline (54 tests)

| Class | What is tested |
|-------|----------------|
| `TestDataLoader` | CSV loading, required columns, date parsing, FileNotFoundError |
| `TestDataValidator` | Valid/invalid datasets, missing columns, empty DataFrames |
| `TestDataCleaner` | No nulls/negatives/duplicates, revenue = qty × price |
| `TestFeatureBuilder` | All 38 features present, lag correlation > 0.7, no NaNs |
| `TestSalesEDA` | Summary keys, sorted product rankings, 12 monthly bins |
| `TestModelTrainer` | Predictions positive, metric ranges, best-model selection |
| `TestForecastEngine` | Correct horizon, consecutive dates, CI bounds, aggregation |
| `TestBusinessInsights` | Key presence, non-empty results, valid month names |
| `TestAPIEndpoints` | All 9 core endpoints, 400/404 error paths, upload validation |
| `TestDataQuality` | No future dates, non-negative revenue, consistent product IDs |

**`tests/test_advanced.py`** — Advanced features (24 tests)

| Class | What is tested |
|-------|----------------|
| `TestAnomalyDetector` | Column presence, length, score range, spike injection, contamination sensitivity |
| `TestExcelExport` | File created, correct sheets, anomaly sheet present |
| `TestPDFExport` | File created, `%PDF-` header, larger file with images |
| `TestScheduler` | Start/stop, double-start safety, 3 expected job IDs |
| `TestExportAPIEndpoints` | `/anomalies`, `/export/excel`, `/export/pdf`, `/scheduler-status`, `/scheduler/retrain-now` |

---

### Model validation tests

To check if a specific trained model is performing within acceptable thresholds:

```bash
python -c "
import joblib, json, pandas as pd
from src.feature_engineering.feature_builder import FEATURE_COLUMNS
from src.models.evaluator import ModelEvaluator
from src.models.trainer import time_series_train_test_split
from src.data_processing.data_loader import DataLoader
from src.data_processing.data_cleaner import DataCleaner
from src.feature_engineering.feature_builder import aggregate_daily, FeatureBuilder

# Load data
df = DataLoader.from_csv('data/raw/sales_data.csv')
clean = DataCleaner(df).clean()
daily = aggregate_daily(clean)
featured = FeatureBuilder().build(daily)

# Load best model
model = joblib.load('saved_models/best_model.joblib')
meta  = json.load(open('saved_models/best_model_meta.json'))

# Evaluate on test set
_, X_test, _, y_test = time_series_train_test_split(featured, FEATURE_COLUMNS, 'revenue')
preds = model.predict(X_test).clip(min=0)
result = ModelEvaluator().evaluate(meta['best_model_name'], y_test, preds)

# Validate against thresholds
assert result.r2    > 0.70, f'R² too low: {result.r2:.3f}'
assert result.mape  < 15.0, f'MAPE too high: {result.mape:.1f}%'
assert result.rmse  < 6000, f'RMSE too high: \${result.rmse:,.0f}'
print(f'✅ Model validation PASSED')
print(f'   R²   = {result.r2:.4f}  (threshold > 0.70)')
print(f'   MAPE = {result.mape:.2f}%  (threshold < 15%)')
print(f'   RMSE = \${result.rmse:,.0f}  (threshold < \$6,000)')
"
```

---

## 9. Troubleshooting

### ❌ `ModuleNotFoundError: No module named 'src'`

**Cause:** Python can't find the `src` package because the current directory isn't in the path.

**Fix:** Always run commands from the project root (the folder containing `src/`, `scripts/`, and `tests/`):
```bash
cd /path/to/ai-sales-forecasting   # go to project root
python -m scripts.run_pipeline      # use -m flag, not direct path
```

---

### ❌ `FileNotFoundError: No dataset found`

**Cause:** You haven't generated or uploaded a dataset yet.

**Fix:**
```bash
python -m scripts.generate_sample_data
```

---

### ❌ `No trained model found for scope='company'`

**Cause:** You're trying to forecast before training models.

**Fix:** Train the models first:
```bash
# Option A — full pipeline (recommended)
python -m scripts.run_pipeline

# Option B — API call
curl -X POST http://localhost:8000/api/train-model \
  -H "Content-Type: application/json" \
  -d '{"scope":"company"}'
```

---

### ❌ Port 8000 already in use

**Cause:** Another process (maybe a previous server) is using port 8000.

**Fix:**
```bash
# Use a different port
uvicorn src.api.main:app --reload --port 8001

# Or find and kill the process using 8000
# Mac/Linux:
lsof -i :8000
kill -9 <PID>

# Windows:
netstat -ano | findstr :8000
taskkill /PID <PID> /F
```

---

### ❌ `pip install` fails on `psycopg2-binary`

**Cause:** Missing C compiler or PostgreSQL client libraries.

**Fix (Linux):**
```bash
sudo apt install libpq-dev gcc -y
pip install psycopg2-binary
```

**Fix (Mac):**
```bash
brew install postgresql
pip install psycopg2-binary
```

**Alternative (all platforms):** The app works perfectly with SQLite (the default). `psycopg2` is only needed if you set a PostgreSQL `DATABASE_URL`.

---

### ❌ Tests fail with `slow machine timeout`

The model training tests run a full GridSearchCV which takes 2–5 minutes on a slow machine.

**Fix:** Skip training-heavy tests and run only the fast ones:
```bash
# Skip the slow training tests
pytest tests/ -v --ignore=tests/test_advanced.py -k "not TestModelTrainer"
```

---

### ❌ Dashboard shows "No dataset loaded"

**Cause:** The API server can't find the processed dataset.

**Fix:** Run the pipeline or generate sample data while the server is stopped, then restart:
```bash
# Stop the server (Ctrl+C), then:
python -m scripts.generate_sample_data
python -m scripts.run_pipeline
# Then restart the server
uvicorn src.api.main:app --reload --port 8000
```

---

### Getting more help

- Open the interactive API docs at `http://localhost:8000/docs` — every endpoint shows its schema and error codes.
- Check the logs — the server prints detailed INFO logs to the terminal for every request.
- Run a single test with verbose output: `pytest tests/test_all.py::TestAPIEndpoints::test_health_check -v -s`
