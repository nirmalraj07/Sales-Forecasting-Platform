# ─────────────────────────────────────────────────────────────────────────────
# AI-Based Sales Forecasting System — Production Dockerfile
#
# Two-stage build:
#   Stage 1 (builder)  — installs packages using build tools (gcc, libpq-dev)
#   Stage 2 (runtime)  — copies only the installed packages; no build tools
#                        Result: ~500 MB image instead of ~1.5 GB
#
# Build:  docker build -t ai-sales-forecasting .
# Run:    docker run -p 8000:8000 ai-sales-forecasting
# ─────────────────────────────────────────────────────────────────────────────


# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

# Set the working directory inside the container
WORKDIR /app

# Install system libraries needed to COMPILE Python packages:
#   gcc        — C compiler (needed by some Python packages)
#   libpq-dev  — PostgreSQL client headers (needed by psycopg2)
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first (Docker layer caching — rebuilds this layer
# only when requirements.txt changes, not when source code changes)
COPY requirements.txt .

# Install all Python packages into /install prefix (not system Python)
# This lets us copy just this folder to the runtime stage
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

WORKDIR /app

# Install ONLY the runtime library for PostgreSQL (psycopg2 needs libpq at
# runtime but doesn't need the full development headers)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libpq5 curl \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user named 'forecast' for security.
# Running as root inside a container is a security risk.
RUN useradd --create-home --shell /bin/bash forecast

# Switch to the non-root user for all subsequent commands
USER forecast

# Copy installed packages from the builder stage
COPY --from=builder /install /usr/local

# Copy the entire project source code, owned by our non-root user
COPY --chown=forecast:forecast . .

# Create data/model/report directories (the app needs to write to these)
# The source code mounts volumes over these, but they must exist in the image
RUN mkdir -p data/raw data/processed saved_models reports/figures static

# Expose the port the application listens on
EXPOSE 8000

# Environment variables — can all be overridden at runtime via -e flags
# or docker-compose.yml
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ENVIRONMENT=production

# Health check — Docker will restart the container if this fails 3 times
HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=60s \
  CMD curl -f http://localhost:8000/health || exit 1

# Default startup command:
# 1. Generate sample data if no raw CSV exists (first run only)
# 2. Run the ML pipeline if no processed data exists (first run only)
# 3. Start the Uvicorn server with 2 workers
#
# Override this in docker-compose.yml or with:
#   docker run ai-sales-forecasting uvicorn src.api.main:app --host 0.0.0.0 --port 8000
CMD ["sh", "-c", \
     "[ -f data/raw/sales_data.csv ] || python -m scripts.generate_sample_data && \
      [ -f data/processed/sales_data_clean.csv ] || python -m scripts.run_pipeline && \
      uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 2"]
