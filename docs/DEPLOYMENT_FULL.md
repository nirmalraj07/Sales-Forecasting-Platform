# 🚀 Deployment Guide

> Complete deployment guide for the AI-Based Sales Forecasting System.
> Covers GitHub publishing, Render, Railway, AWS EC2, and Docker.

---

## Table of Contents

1. [GitHub Repository Setup](#1-github-repository-setup)
2. [Git Workflow and Branching Strategy](#2-git-workflow-and-branching-strategy)
3. [GitHub Actions CI/CD](#3-github-actions-cicd)
4. [Render Deployment](#4-render-deployment)
5. [Railway Deployment](#5-railway-deployment)
6. [Docker Deployment](#6-docker-deployment)
7. [AWS EC2 Deployment](#7-aws-ec2-deployment)
8. [Environment Variable Reference](#8-environment-variable-reference)
9. [Post-Deployment Checklist](#9-post-deployment-checklist)

---

## 1. GitHub Repository Setup

### Step 1.1 — Create a new GitHub repository

1. Go to https://github.com/new
2. Fill in the details:
   - **Repository name:** `ai-sales-forecasting`
   - **Description:** `End-to-end AI-based sales forecasting system — FastAPI + scikit-learn + XGBoost`
   - **Visibility:** Public (so CI/CD minutes are free)
   - **Do NOT** check "Add a README file" (we already have one)
3. Click **"Create repository"**

---

### Step 1.2 — Initialise Git in your project

```bash
# Navigate to your project folder
cd ai-sales-forecasting

# Initialise Git (if not already done)
git init

# Check the current status — shows which files will be committed
git status
```

---

### Step 1.3 — Create `.gitignore`

Make sure the `.gitignore` file is in the project root. It prevents large binary files, secrets, and generated artifacts from being committed:

```bash
cat .gitignore
```

The file should exist already. Key entries that are excluded:
- `.env` — your secrets (never commit this!)
- `saved_models/*.joblib` — large binary model files
- `data/processed/` — generated data
- `__pycache__/` — Python bytecode
- `.venv/` — virtual environment

---

### Step 1.4 — Stage and commit files

```bash
# Add all files to the staging area
git add .

# Verify what will be committed (should NOT include .env or .joblib files)
git status

# Make the first commit
git commit -m "feat: initial project setup — AI Sales Forecasting System

- Complete ML pipeline: data loading, cleaning, feature engineering,
  5-model training (LR, DT, RF, GB, XGB), evaluation, forecasting
- FastAPI backend with 14 REST endpoints
- Dark glassmorphism interactive dashboard (Chart.js)
- Anomaly detection (IQR + Z-score + Isolation Forest + CUSUM)
- Excel + PDF report export
- APScheduler background retraining
- 78 passing unit + integration tests
- Docker + Docker Compose + GitHub Actions CI/CD
- Render / Railway / AWS EC2 deployment guides"
```

---

### Step 1.5 — Connect to GitHub and push

```bash
# Replace YOUR_USERNAME with your actual GitHub username
git remote add origin https://github.com/YOUR_USERNAME/ai-sales-forecasting.git

# Rename the default branch to 'main' (GitHub's default)
git branch -M main

# Push your code to GitHub
git push -u origin main
```

You will be prompted for your GitHub username and password. Use a **Personal Access Token** instead of your password:
1. Go to https://github.com/settings/tokens/new
2. Select scopes: `repo` and `write:packages`
3. Generate and copy the token — use it as the password when prompted

---

## 2. Git Workflow and Branching Strategy

This project follows **GitHub Flow** — a simple, production-friendly branching strategy.

### Branch structure

```
main              ← Production-ready code. Protected. Never commit directly.
  │
  ├─ develop      ← Integration branch. All features merge here first.
  │    │
  │    ├─ feature/add-lstm-model           ← New features
  │    ├─ feature/product-filter-trends    ← New features
  │    ├─ fix/weekly-aggregation-bounds    ← Bug fixes
  │    └─ docs/update-aws-guide           ← Documentation only
```

### Creating a feature branch

```bash
# Always start from the latest main
git checkout main
git pull origin main

# Create and switch to your feature branch
git checkout -b feature/add-lstm-model

# ... make changes, write tests ...

# Stage your changes
git add src/models/lstm_model.py tests/test_lstm.py

# Commit with a descriptive message
git commit -m "feat(models): add LSTM model for sequence forecasting

- Implements a 2-layer LSTM with dropout regularisation
- Integrates with ModelTrainer and ModelEvaluator interfaces
- Adds 6 new tests in test_all.py::TestLSTMModel
- Achieves R²=0.81 on the test dataset"

# Push the branch to GitHub
git push origin feature/add-lstm-model
```

### Creating a Pull Request

1. Go to your repository on GitHub
2. Click **"Compare & pull request"** (appears automatically after pushing)
3. Fill in:
   - **Title:** `feat(models): add LSTM model for sequence forecasting`
   - **Description:** Explain what changed, why, and link any related issues
4. Click **"Create pull request"**
5. Wait for the CI workflow to pass (lint + tests + Docker build)
6. Merge into `main` once approved

### Commit message format

Follow **Conventional Commits** for clear history:

```bash
# Format: type(scope): short description
#
# Types:
#   feat     — new feature
#   fix      — bug fix
#   test     — adding or updating tests
#   docs     — documentation only
#   refactor — code change that isn't a feat or fix
#   perf     — performance improvement
#   chore    — dependency updates, tooling

# Examples:
git commit -m "feat(api): add GET /api/export/excel endpoint"
git commit -m "fix(forecaster): prevent negative predictions with clip(min=0)"
git commit -m "test(anomaly): add spike injection edge case"
git commit -m "docs: add Railway deployment section to DEPLOYMENT.md"
git commit -m "perf(trainer): reduce grid search space for faster CI runs"
```

### Tagging a release

```bash
# Tag the current commit as a release
git tag -a v1.0.0 -m "Release v1.0.0 — initial production release"

# Push the tag to GitHub
git push origin v1.0.0
```

GitHub will automatically create a release page at `github.com/YOUR_USERNAME/ai-sales-forecasting/releases`.

---

## 3. GitHub Actions CI/CD

The CI/CD workflow (`.github/workflows/ci.yml`) runs automatically on every push to `main` or `develop` and on every pull request.

### What the workflow does

```
Push to GitHub
      │
      ▼
[1] Lint (ruff)
      │  ✅ pass
      ▼
[2] Test (pytest, 78 tests, with coverage)
      │  ✅ pass
      ▼
[3] Docker build + push to ghcr.io  ← only on main branch
      │  ✅ pass
      ▼
[4] Deploy to Render  ← only on main branch (if hook configured)
```

### Setting up GitHub Secrets

The workflow needs two secrets. Add them at:
`github.com/YOUR_USERNAME/ai-sales-forecasting/settings/secrets/actions`

| Secret Name | How to get it |
|-------------|---------------|
| `CODECOV_TOKEN` | Sign up at codecov.io, connect your repo, copy the token |
| `RENDER_DEPLOY_HOOK_URL` | See [Render section](#step-42--configure-auto-deploy-from-github) below |

---

### Viewing workflow runs

1. Go to your repository on GitHub
2. Click the **"Actions"** tab
3. Click any workflow run to see detailed logs for each step

### Re-running a failed workflow

```bash
# From the Actions tab on GitHub:
# Click the failed run → Click "Re-run all jobs" (top right)

# Or trigger a new run by pushing any change:
git commit --allow-empty -m "chore: trigger CI rebuild"
git push origin main
```

---

## 4. Render Deployment

Render is the easiest way to deploy this project for free. It supports Docker deployments and managed PostgreSQL.

### Step 4.1 — Create a Render account

1. Go to https://render.com and sign up (free tier is sufficient for demos)
2. Connect your GitHub account when prompted

---

### Step 4.2 — Create a PostgreSQL database

1. In the Render dashboard, click **"New +"** → **"PostgreSQL"**
2. Configure:
   - **Name:** `sales-forecast-db`
   - **Region:** Choose the closest to you
   - **Plan:** Free (for demos) or Starter ($7/month for production)
3. Click **"Create Database"**
4. Wait 1–2 minutes for provisioning
5. Copy the **"Internal Database URL"** — you'll need it in the next step

---

### Step 4.3 — Create a Web Service

1. In the Render dashboard, click **"New +"** → **"Web Service"**
2. Connect your GitHub repository `ai-sales-forecasting`
3. Configure:

| Field | Value |
|-------|-------|
| Name | `ai-sales-forecasting` |
| Region | Same as your database |
| Branch | `main` |
| Runtime | **Docker** |
| Dockerfile Path | `./Dockerfile` |
| Docker Build Target | `runtime` |
| Health Check Path | `/health` |
| Plan | Free (1 instance, sleeps after 15 min idle) or Starter ($7/mo) |

4. Click **"Advanced"** and add these **Environment Variables**:

| Key | Value |
|-----|-------|
| `DATABASE_URL` | Paste the Internal Database URL from Step 4.2 |
| `ENVIRONMENT` | `production` |
| `SECRET_KEY` | Generate with: `python -c "import secrets; print(secrets.token_hex(32))"` |

5. Click **"Create Web Service"**

---

### Step 4.4 — Configure auto-deploy from GitHub

1. In your Web Service settings → **"Deploy"** tab
2. Scroll down to **"Deploy Hooks"**
3. Copy the deploy hook URL
4. Add it as a GitHub secret named `RENDER_DEPLOY_HOOK_URL` (see [Section 3](#setting-up-github-secrets))

Now every push to `main` will:
1. Run CI (lint + tests)
2. Build and push Docker image
3. Trigger a Render deploy automatically

---

### Step 4.5 — First deployment behaviour

On first deploy, the container startup command will:
1. Run `scripts/generate_sample_data.py` (creates synthetic data, ~10 seconds)
2. Run `scripts/run_pipeline.py` (trains all 5 models, ~3–5 minutes)
3. Start the Uvicorn server

The deployment log will show all of this in the Render dashboard. Subsequent deployments skip the pipeline if processed data already exists.

---

### Step 4.6 — Verify the deployment

```bash
# Replace with your actual Render URL
export APP_URL=https://ai-sales-forecasting.onrender.com

# Health check
curl $APP_URL/health

# Dataset summary
curl $APP_URL/api/dataset-summary

# Open dashboard
open $APP_URL    # Mac
# or visit in browser: https://ai-sales-forecasting.onrender.com
```

---

## 5. Railway Deployment

Railway is slightly more developer-friendly than Render and has a generous free tier.

### Step 5.1 — Install the Railway CLI

```bash
npm install -g @railway/cli
```

> If you don't have Node.js, install it from https://nodejs.org first.

---

### Step 5.2 — Login and create a project

```bash
# Login to Railway
railway login

# Navigate to your project folder
cd ai-sales-forecasting

# Initialise a new Railway project
railway init
# Choose: "Empty project"
# Name: ai-sales-forecasting
```

---

### Step 5.3 — Add a PostgreSQL database

1. Go to https://railway.app and open your project
2. Click **"New Service"** → **"Database"** → **"Add PostgreSQL"**
3. Wait 30 seconds for provisioning
4. Railway automatically creates a `DATABASE_URL` variable in your project

---

### Step 5.4 — Deploy the application

```bash
# Link your local folder to the Railway project
railway link

# Set environment variables
railway variables set ENVIRONMENT=production
railway variables set SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))")

# Deploy (Railway detects Dockerfile automatically)
railway up
```

Watch the deployment logs:
```bash
railway logs
```

---

### Step 5.5 — Get your public URL

```bash
railway open
# Opens the dashboard showing your deployment URL
```

Or get it from the CLI:
```bash
railway status
```

---

### Step 5.6 — Connect GitHub for auto-deploy

1. In Railway dashboard → your project → service settings
2. Click **"Connect Repo"**
3. Select your `ai-sales-forecasting` repository
4. Set the target branch to `main`
5. Every push to `main` now triggers an automatic Railway redeploy

---

## 6. Docker Deployment

Use Docker when deploying to any server (VPS, DigitalOcean, Hetzner, your own machine) or for local testing in a production-like environment.

### Understanding the Dockerfile

```dockerfile
# Stage 1: Builder — installs all packages (includes build tools)
FROM python:3.12-slim AS builder
# ... installs packages to /install prefix ...

# Stage 2: Runtime — tiny image, no build tools (more secure, smaller)
FROM python:3.12-slim AS runtime
# Copies only the installed packages from builder
# Runs as non-root user 'forecast' (security best practice)
```

The two-stage build keeps the final image small (~500 MB vs ~1.5 GB single-stage).

---

### Option A — Build and run manually

```bash
# Build the image (takes 3-5 minutes first time)
docker build -t ai-sales-forecasting:latest .

# Check the image was created
docker images | grep ai-sales-forecasting

# Run with SQLite (simplest — no external database needed)
docker run -d \
  --name sales-forecast-app \
  -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/saved_models:/app/saved_models \
  -v $(pwd)/reports:/app/reports \
  -e ENVIRONMENT=production \
  -e SECRET_KEY=your-secret-key-here \
  ai-sales-forecasting:latest

# Check the container is running
docker ps

# Watch the logs (first run generates data + trains models)
docker logs -f sales-forecast-app

# Test the API
curl http://localhost:8000/health

# Stop the container
docker stop sales-forecast-app

# Remove the container
docker rm sales-forecast-app
```

---

### Option B — Docker Compose (recommended — includes PostgreSQL + Redis)

```bash
# Start the full stack (API + PostgreSQL + Redis)
docker compose up --build

# Run in background (detached mode)
docker compose up --build -d

# Watch all logs
docker compose logs -f

# Watch only the API logs
docker compose logs -f app

# Stop everything
docker compose down

# Stop and remove volumes (WARNING: deletes all database data)
docker compose down -v
```

**What `docker compose up` starts:**

| Service | Image | Port | Role |
|---------|-------|------|------|
| `app` | Built from local Dockerfile | 8000 | FastAPI application |
| `db` | `postgres:16-alpine` | 5432 | PostgreSQL database |
| `redis` | `redis:7-alpine` | 6379 | Cache (future Celery use) |

**The PostgreSQL data is persisted** in a Docker volume named `postgres_data`. It survives container restarts.

---

### Running database operations in Docker

```bash
# Access PostgreSQL CLI inside the container
docker compose exec db psql -U forecast -d forecast_db

# Common SQL commands once inside psql:
\dt               -- list tables
\d sales_data     -- describe sales_data table
SELECT COUNT(*) FROM sales_data;
SELECT model_name, rmse, r2_score FROM model_performance ORDER BY rmse;
\q                -- quit

# Run the pipeline inside the container
docker compose exec app python -m scripts.run_pipeline

# Run tests inside the container
docker compose exec app pytest tests/ -v
```

---

### Building for multiple platforms (optional — for deployment to ARM servers like AWS Graviton)

```bash
# Set up multi-platform builder
docker buildx create --name multiplatform --use

# Build for both x86 and ARM
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  -t ghcr.io/YOUR_USERNAME/ai-sales-forecasting:latest \
  --push \
  .
```

---

## 7. AWS EC2 Deployment

This section covers deploying to AWS EC2 with Nginx as a reverse proxy and automatic HTTPS via Let's Encrypt.

### Step 7.1 — Launch an EC2 instance

1. Go to https://console.aws.amazon.com/ec2 → **"Launch Instance"**
2. Configure:

| Setting | Recommended Value |
|---------|------------------|
| Name | `ai-sales-forecasting-prod` |
| AMI | Ubuntu Server 22.04 LTS (free tier eligible) |
| Instance type | `t3.medium` (2 vCPU, 4 GB RAM) — minimum for ML training |
| Key pair | Create new → download `.pem` file (keep it safe!) |
| Storage | 20 GB gp3 |

---

### Step 7.2 — Configure Security Groups

In the instance configuration, under **"Network settings"** → **"Edit"**, add these inbound rules:

| Type | Port | Source | Purpose |
|------|------|--------|---------|
| SSH | 22 | My IP | Terminal access |
| HTTP | 80 | Anywhere (0.0.0.0/0) | Web traffic (Nginx) |
| HTTPS | 443 | Anywhere (0.0.0.0/0) | SSL web traffic |
| Custom TCP | 8000 | My IP only | Direct API access (optional, can remove after Nginx setup) |

---

### Step 7.3 — Connect to your instance

```bash
# Make the key file private (required by SSH)
chmod 400 ~/Downloads/your-key.pem

# SSH into your instance (replace with your actual public IP)
ssh -i ~/Downloads/your-key.pem ubuntu@YOUR_EC2_PUBLIC_IP

# Confirm you're connected
whoami    # → ubuntu
hostname  # → ip-172-xx-xx-xx
```

---

### Step 7.4 — Install dependencies on the server

```bash
# Update package list
sudo apt update && sudo apt upgrade -y

# Install Docker
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu

# Install Docker Compose plugin
sudo apt install docker-compose-plugin -y

# Install Nginx
sudo apt install nginx -y

# Install Certbot for HTTPS
sudo apt install certbot python3-certbot-nginx -y

# Apply group changes (or log out and back in)
newgrp docker
```

---

### Step 7.5 — Deploy the application

```bash
# Clone your repository
git clone https://github.com/YOUR_USERNAME/ai-sales-forecasting.git
cd ai-sales-forecasting

# Create the .env file
cat > .env << 'EOF'
ENVIRONMENT=production
SECRET_KEY=REPLACE_WITH_A_STRONG_RANDOM_SECRET
DATABASE_URL=postgresql+psycopg2://forecast:REPLACE_WITH_STRONG_DB_PASSWORD@db:5432/forecast_db
EOF

# Update the docker-compose.yml to use your strong DB password
# Edit POSTGRES_PASSWORD in docker-compose.yml to match DATABASE_URL above
nano docker-compose.yml

# Start the application
docker compose up --build -d

# Watch the startup logs (first run takes 3-5 minutes)
docker compose logs -f app
```

Wait until you see:
```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

Test it's working (from within the EC2 instance):
```bash
curl http://localhost:8000/health
```

---

### Step 7.6 — Configure Nginx as a reverse proxy

```bash
# Create the Nginx config file
sudo nano /etc/nginx/sites-available/ai-sales-forecasting
```

Paste this configuration (replace `yourdomain.com` with your actual domain or EC2 public IP):

```nginx
server {
    listen 80;
    server_name yourdomain.com www.yourdomain.com;

    # Maximum upload size for CSV files
    client_max_body_size 50M;

    location / {
        proxy_pass         http://127.0.0.1:8000;
        proxy_http_version 1.1;

        # Pass real IP to the application
        proxy_set_header   Host              $host;
        proxy_set_header   X-Real-IP         $remote_addr;
        proxy_set_header   X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header   X-Forwarded-Proto $scheme;

        # Long timeouts for ML training endpoints
        proxy_read_timeout    300s;
        proxy_connect_timeout  75s;
        proxy_send_timeout    300s;
    }
}
```

```bash
# Enable the site (create a symlink)
sudo ln -s /etc/nginx/sites-available/ai-sales-forecasting \
           /etc/nginx/sites-enabled/

# Test the config for syntax errors
sudo nginx -t
# Expected: nginx: configuration file /etc/nginx/nginx.conf test is successful

# Apply the config
sudo systemctl reload nginx
```

---

### Step 7.7 — Point your domain to EC2

If you have a domain name, add an A record pointing to your EC2 public IP:

| Type | Name | Value | TTL |
|------|------|-------|-----|
| A | `@` | `YOUR_EC2_PUBLIC_IP` | 300 |
| A | `www` | `YOUR_EC2_PUBLIC_IP` | 300 |

DNS changes take 5–60 minutes to propagate.

---

### Step 7.8 — Enable HTTPS with Let's Encrypt (free SSL)

```bash
# Obtain and install SSL certificate automatically
sudo certbot --nginx -d yourdomain.com -d www.yourdomain.com

# Follow the prompts:
# - Enter your email
# - Agree to terms
# - Choose "2: Redirect" (redirects HTTP to HTTPS automatically)

# Test auto-renewal (certificate expires every 90 days, but auto-renews)
sudo certbot renew --dry-run
```

After this, your application is live at `https://yourdomain.com`.

---

### Step 7.9 — Set up automatic updates (CI/CD to EC2)

The simplest approach: add an EC2 deploy step to your GitHub Actions workflow.

**On EC2 — create a deploy script:**
```bash
cat > /home/ubuntu/deploy.sh << 'EOF'
#!/bin/bash
set -e
cd /home/ubuntu/ai-sales-forecasting
git pull origin main
docker compose pull
docker compose up --build -d --no-deps app
docker compose logs app --tail 50
EOF
chmod +x /home/ubuntu/deploy.sh
```

**In GitHub — add an SSH deploy action** (`.github/workflows/ci.yml`):
```yaml
  deploy-ec2:
    name: Deploy to EC2
    runs-on: ubuntu-latest
    needs: docker
    if: github.ref == 'refs/heads/main'
    steps:
      - name: SSH deploy
        uses: appleboy/ssh-action@v1
        with:
          host: ${{ secrets.EC2_HOST }}
          username: ubuntu
          key: ${{ secrets.EC2_SSH_KEY }}
          script: /home/ubuntu/deploy.sh
```

Add these GitHub secrets:
- `EC2_HOST` → your EC2 public IP
- `EC2_SSH_KEY` → contents of your `.pem` file (the full private key text)

---

### Useful EC2 management commands

```bash
# Check application logs
docker compose logs -f app

# Check database logs
docker compose logs -f db

# Restart just the app (after code update)
docker compose up --build -d --no-deps app

# Check disk usage (ML model files can be large)
df -h
du -sh saved_models/ data/ reports/

# Check memory usage
free -h
docker stats

# Monitor CPU
top

# Check Nginx status and logs
sudo systemctl status nginx
sudo tail -f /var/log/nginx/access.log
sudo tail -f /var/log/nginx/error.log
```

---

## 8. Environment Variable Reference

All variables can be set in the `.env` file or as system environment variables (on Render/Railway/EC2).

| Variable | Default | Required in Prod | Description |
|----------|---------|-----------------|-------------|
| `ENVIRONMENT` | `development` | ✅ | Set to `production` — enables scheduler, stricter error handling |
| `DATABASE_URL` | SQLite path | ✅ | Full database connection string |
| `SECRET_KEY` | `change-me-...` | ✅ | Random secret for future JWT auth. Min 32 characters. |
| `DEBUG` | `true` | — | Set to `false` in production |
| `RANDOM_STATE` | `42` | — | ML reproducibility seed |
| `TEST_SIZE` | `0.2` | — | Fraction of data held out for testing |
| `CV_FOLDS` | `5` | — | Number of time-series cross-validation folds |
| `ALLOWED_ORIGINS` | `["*"]` | ✅ | CORS: set to your frontend domain in production |

### Database URL formats

```bash
# SQLite (local development — no server needed)
DATABASE_URL=sqlite:///./data/sales_forecast.db

# PostgreSQL — local Docker
DATABASE_URL=postgresql+psycopg2://forecast:forecast@localhost:5432/forecast_db

# PostgreSQL — Render (uses internal network)
DATABASE_URL=postgresql+psycopg2://user:pass@host.render.com/dbname

# PostgreSQL — Railway (auto-injected by Railway)
DATABASE_URL=postgresql://user:pass@host.railway.app:5432/dbname

# PostgreSQL — AWS RDS
DATABASE_URL=postgresql+psycopg2://user:pass@your-rds.rds.amazonaws.com:5432/forecast_db
```

### Generating a strong SECRET_KEY

```bash
python -c "import secrets; print(secrets.token_hex(32))"
# Output: 8f14e45fceea167a5a36dedd4bea2543...  (64 hex chars)
```

---

## 9. Post-Deployment Checklist

Run through this list after every deployment to confirm everything is working.

### ✅ Health and API

```bash
export APP_URL=https://your-app-url.com   # change this

# 1. Health check
curl $APP_URL/health
# Expected: {"status":"ok","app":"AI-Based Sales Forecasting System","environment":"production"}

# 2. Dataset summary
curl $APP_URL/api/dataset-summary
# Expected: JSON with total_records, total_revenue, etc.

# 3. Top products
curl "$APP_URL/api/top-products?top_n=5"
# Expected: array of 5 product objects

# 4. Trends
curl "$APP_URL/api/trends?freq=W"
# Expected: array of weekly revenue data points

# 5. Swagger docs accessible
curl -o /dev/null -s -w "%{http_code}" $APP_URL/docs
# Expected: 200
```

### ✅ Model Training and Forecasting

```bash
# Train all models (takes 3-8 minutes)
curl -X POST $APP_URL/api/train-model \
  -H "Content-Type: application/json" \
  -d '{"scope":"company"}'
# Expected: JSON with trained_models array, best_model name, training_rows > 0

# Generate a 30-day daily forecast
curl -X POST $APP_URL/api/predict-sales \
  -H "Content-Type: application/json" \
  -d '{"scope":"company","horizon_days":30,"granularity":"daily"}'
# Expected: JSON with forecast array of 30 items, all predicted_sales > 0

# Business insights
curl $APP_URL/api/business-insights
# Expected: JSON with top_selling_products, demand_trends, risk_analysis, etc.
```

### ✅ Exports and Anomalies

```bash
# Check anomaly detection
curl "$APP_URL/api/anomalies?summary_only=true"
# Expected: {total_days_analysed, anomalies_detected, anomaly_rate_pct, ...}

# Download Excel report (check file downloads correctly)
curl -L -o test_report.xlsx "$APP_URL/api/export/excel?horizon_days=7"
ls -lh test_report.xlsx
# Expected: file size > 10KB

# Download PDF report
curl -L -o test_report.pdf "$APP_URL/api/export/pdf?horizon_days=7"
file test_report.pdf
# Expected: "PDF document, version 1.x"
```

### ✅ Dashboard

- Open `https://your-app-url.com` in a browser
- Confirm KPI cards load (total revenue, units, avg daily revenue, best model)
- Confirm the chart renders with historical + forecast lines
- Confirm the model performance table shows all 5 models
- Confirm the business insights section shows at least 3 insights

### ✅ Scheduler (production only)

```bash
# Check scheduler is running
curl $APP_URL/api/scheduler-status
# Expected: {"running":true,"jobs":[...]} with 3 jobs listed
# NOTE: Scheduler only starts when ENVIRONMENT=production
```

### ✅ Security

```bash
# Confirm .env is not publicly accessible
curl -s $APP_URL/.env
# Expected: 404 Not Found (NOT your secrets!)

# Confirm debug endpoints are disabled
curl $APP_URL/api/non-existent-endpoint
# Expected: {"detail":"Not Found"}  (not a Python traceback)
```

---

## Migrating from SQLite to PostgreSQL

If you started with SQLite locally and want to migrate your data to PostgreSQL in production:

```bash
# 1. Export data from SQLite
python - << 'EOF'
import pandas as pd
from sqlalchemy import create_engine

sqlite_engine = create_engine("sqlite:///data/sales_forecast.db")
pg_engine = create_engine("postgresql+psycopg2://user:pass@host/dbname")

for table in ["sales_data", "forecast_results", "model_performance"]:
    try:
        df = pd.read_sql_table(table, sqlite_engine)
        if len(df) > 0:
            df.to_sql(table, pg_engine, if_exists="append", index=False)
            print(f"✅ Migrated {len(df):,} rows from '{table}'")
        else:
            print(f"⏭  Skipped '{table}' (empty)")
    except Exception as e:
        print(f"⚠️  Could not migrate '{table}': {e}")
EOF

# 2. Verify the migration
psql postgresql+psycopg2://user:pass@host/dbname \
  -c "SELECT COUNT(*) FROM sales_data; SELECT model_name, rmse FROM model_performance;"
```

---

## Keeping the deployment updated

```bash
# Pull latest code
git pull origin main

# Rebuild and restart (zero-downtime if using multiple workers)
docker compose up --build -d --no-deps app

# Or on Render/Railway: just push to main
git push origin main
# CI runs → if tests pass → auto-deploys
```
