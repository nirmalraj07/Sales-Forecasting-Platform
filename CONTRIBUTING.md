# 🤝 Contributing to AI-Based Sales Forecasting System

Thank you for considering contributing! Every contribution — whether it's fixing a typo, adding a test, or building a new ML model — is valued and appreciated.

---

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Ways to Contribute](#ways-to-contribute)
- [Development Setup](#development-setup)
- [Branching and Commit Strategy](#branching-and-commit-strategy)
- [Code Style Guide](#code-style-guide)
- [Writing Tests](#writing-tests)
- [Submitting a Pull Request](#submitting-a-pull-request)
- [Good First Issues](#good-first-issues)

---

## Code of Conduct

This project follows a simple rule: **be kind, be constructive, be patient**.

- Critique the code, not the person.
- Welcome contributors of all experience levels.
- Give helpful, specific feedback on pull requests.

---

## Ways to Contribute

### 🐛 Report a bug
Open a GitHub Issue with:
- A clear title: `bug: forecast endpoint returns 500 when scope=product`
- Steps to reproduce (copy-paste the exact command that fails)
- Expected vs actual behaviour
- Python version, OS, and any relevant log output

### 💡 Suggest a feature
Open a GitHub Issue with:
- A clear title: `feat: add Prophet model for better seasonality handling`
- The problem it solves or the use case it enables
- A rough description of how you'd implement it (optional)

### 📝 Improve documentation
Documentation PRs are always welcome — typo fixes, better explanations, new examples, translated guides.

### 🧪 Add tests
Especially welcome: edge-case tests, tests for currently untested code paths, performance tests.

### 🔧 Fix a bug or implement a feature
See [Good First Issues](#good-first-issues) for beginner-friendly starting points.

---

## Development Setup

### 1. Fork and clone

```bash
# 1. Fork the repo on GitHub (click the Fork button)

# 2. Clone YOUR fork (not the original)
git clone https://github.com/YOUR_USERNAME/ai-sales-forecasting.git
cd ai-sales-forecasting

# 3. Add the original repo as 'upstream' to pull future changes
git remote add upstream https://github.com/nirmalraj07/Sales-Forecasting-Platform.git
```

### 2. Create and activate virtual environment

```bash
python -m venv .venv

# Mac/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 3. Install all dependencies including dev tools

```bash
pip install -r requirements.txt
pip install ruff          # linter
pip install pytest-cov    # coverage (already in requirements but verify)
```

### 4. Generate data and run the pipeline

```bash
python -m scripts.generate_sample_data
python -m scripts.run_pipeline
```

### 5. Verify your setup

```bash
# All 78 tests should pass
pytest tests/ -v

# Linter should report zero issues
ruff check src/ scripts/ tests/
```

### 6. Start the development server

```bash
uvicorn src.api.main:app --reload --port 8000
# Dashboard: http://localhost:8000
# Swagger:   http://localhost:8000/docs
```

---

## Branching and Commit Strategy

### Branch naming

```bash
feature/add-prophet-model          # New features
fix/weekly-aggregation-off-by-one  # Bug fixes
test/add-edge-cases-for-cusum      # Test-only changes
docs/improve-deployment-guide      # Documentation-only
refactor/simplify-feature-builder  # Code quality (no behaviour change)
perf/cache-daily-aggregation       # Performance improvements
```

### Creating a branch

```bash
# Always branch from the latest main
git checkout main
git pull upstream main
git checkout -b feature/add-prophet-model
```

### Commit messages — Conventional Commits format

```
type(scope): short description in imperative mood

Optional longer body explaining WHY the change was made,
not just WHAT was changed. Wrap at 72 characters.

Optional footer: Closes #42
```

**Types:**

| Type       | Use when                                 |
|------------|------------------------------------------|
| `feat`     | Adding a new capability                  |
| `fix`      | Repairing a broken behaviour             |
| `test`     | Adding or updating tests                 |
| `docs`     | Documentation only                       |
| `refactor` | Code change with no behaviour change     |
| `perf`     | Speed or memory improvement              |
| `chore`    | Dependency bump, CI config, tooling      |
| `style`    | Formatting, whitespace (no logic change) |

**Examples:**

```bash
git commit -m "feat(models): add Facebook Prophet for trend + seasonality modelling

Implements Prophet as a 6th candidate model in ModelTrainer.
Integrates with the same ModelEvaluator and ForecastEngine interfaces
so it competes with the existing 5 models automatically.

Closes #15"

git commit -m "fix(forecaster): clip negative predictions to zero after scaling"

git commit -m "test(api): add test for /api/trends?category= filter with unknown category"

git commit -m "docs: add troubleshooting entry for port 8000 conflict on Windows"
```

---

## Code Style Guide

### Formatting

This project uses **Ruff** for linting. Before committing, run:

```bash
# Check for issues
ruff check src/ scripts/ tests/

# Auto-fix what can be fixed automatically
ruff check --fix src/ scripts/ tests/
```

The ruff config is in `pyproject.toml`. Key rules:
- Max line length: 100 characters
- Import sorting: `I` (isort-compatible)
- No unused imports (`F401`)
- No unused variables (`F841`)
- Use `f-strings` instead of `.format()` (`UP032`)

### Type hints

Use type hints on all public functions:

```python
# ✅ Good
def aggregate_daily(
    df: pd.DataFrame,
    scope: str = "company",
    scope_value: str | None = None,
) -> pd.DataFrame:

# ❌ Avoid
def aggregate_daily(df, scope="company", scope_value=None):
```

### Docstrings

Every public class and function should have a docstring:

```python
def detect(self, daily_df: pd.DataFrame, target_col: str = "revenue") -> pd.DataFrame:
    """
    Run multi-method anomaly detection on a daily time series.

    Parameters
    ----------
    daily_df : pd.DataFrame
        Aggregated daily series with 'sales_date' and `target_col` columns.
    target_col : str
        Column name to analyse. Default 'revenue'.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with anomaly metadata columns appended:
        zscore, iqr_flag, isolation_score, cusum_flag, anomaly_score, label.
    """
```

### Logging — use `get_logger`, never `print`

```python
# ✅ Good
from src.utils.logger import get_logger
logger = get_logger(__name__)
logger.info(f"Trained {name}: RMSE={rmse:,.2f}")

# ❌ Avoid
print(f"Trained {name}: RMSE={rmse}")
```

### Error handling — raise specific exceptions

```python
# ✅ Good
if len(df) < 60:
    raise ValueError(
        f"Not enough data to train: {len(df)} rows after feature engineering. "
        "Need at least 60 rows (30+ days of history plus warm-up period)."
    )

# ❌ Avoid
if len(df) < 60:
    raise Exception("Not enough data")
```

### Keep modules focused (Single Responsibility)

Each module in `src/` does exactly one thing:
- `data_loader.py` — loads data; does NOT clean it
- `data_cleaner.py` — cleans data; does NOT engineer features
- `feature_builder.py` — builds features; does NOT train models
- `trainer.py` — trains models; does NOT evaluate them
- `evaluator.py` — evaluates models; does NOT forecast

If you add a new capability, consider whether it belongs in an existing module or deserves its own file.

---

## Writing Tests

All new code must come with tests. Here are the patterns we use.

### Test file location

```
tests/
  test_all.py          # Core pipeline: data → features → models → API
  test_advanced.py     # Advanced: anomaly, export, scheduler
  test_your_feature.py # Your new tests
```

### Test class pattern

```python
class TestYourFeature:
    """Tests for the YourFeature module."""

    def test_happy_path(self, shared_fixture):
        """The most basic, expected use case."""
        result = your_function(valid_input)
        assert result is not None
        assert len(result) > 0

    def test_edge_case_empty_input(self):
        """What happens when the input is empty."""
        with pytest.raises(ValueError, match="at least"):
            your_function(empty_df)

    def test_output_schema(self, shared_fixture):
        """Verify the return type and column names."""
        result = your_function(shared_fixture)
        assert isinstance(result, pd.DataFrame)
        for col in ["expected_col_1", "expected_col_2"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_values_in_expected_range(self, shared_fixture):
        """Numeric outputs should be non-negative, within [0,1], etc."""
        result = your_function(shared_fixture)
        assert (result["score"] >= 0).all()
        assert (result["score"] <= 1).all()
```

### Fixtures — use `scope="session"` for expensive setup

```python
@pytest.fixture(scope="session")
def clean_df_session():
    """Load and clean data once for the entire test session."""
    df = DataLoader.from_csv(settings.RAW_DATA_DIR / "sales_data.csv")
    return DataCleaner(df).clean()

def test_something(clean_df_session):
    # Uses the cached fixture — does NOT re-run cleaning for each test
    ...
```

### Running only your new tests while developing

```bash
# Run a specific test file
pytest tests/test_your_feature.py -v

# Run a specific test class
pytest tests/test_your_feature.py::TestYourFeature -v

# Run a specific test function
pytest tests/test_your_feature.py::TestYourFeature::test_happy_path -v -s

# Stop on first failure (faster feedback loop)
pytest tests/ -x -v
```

### Checking coverage for your new code

```bash
pytest tests/ --cov=src/your_new_module --cov-report=term-missing
```

---

## Submitting a Pull Request

### Before opening a PR, verify this checklist:

```bash
# 1. Linter passes with zero errors
ruff check src/ scripts/ tests/

# 2. All 78+ tests pass
pytest tests/ -v

# 3. Your new code has tests
pytest tests/test_your_feature.py -v

# 4. No secrets or large binary files staged
git status
# Should NOT show: .env, *.joblib (except sample), data/processed/

# 5. Commit messages follow Conventional Commits format
git log --oneline -5
```

### Push and open the PR

```bash
git push origin feature/your-feature-name
```

1. Go to GitHub → your fork → click **"Compare & pull request"**
2. Set the base to `main` (the original repo's main branch)
3. Fill in the PR template:
   - **Title:** follows Conventional Commits format
   - **What changed:** bullet list of the key changes
   - **Why:** the problem this solves or feature this enables
   - **How to test:** command(s) a reviewer can run to verify
   - **Closes:** link to the issue if applicable

### PR review process

- A maintainer will review within a few days
- Automated CI must pass (lint → tests → Docker build)
- You may be asked to make changes — this is normal and expected
- Once approved, your PR is merged via **"Squash and merge"** to keep the git history clean

---

## Good First Issues

These are well-scoped, beginner-friendly tasks that don't require deep understanding of the full codebase:

| Label              | Task                                                           | Files involved                                             |
|--------------------|----------------------------------------------------------------|------------------------------------------------------------|
| `good first issue` | Add `product_id` filter to `GET /api/trends`                   | `src/api/routes/analytics_routes.py`                       |
| `good first issue` | Add `scope_value` query param to `GET /api/model-performance`  | `src/api/routes/forecast_routes.py`, `src/api/services.py` |
| `good first issue` | Fix the `utcnow()` deprecation warning in `report_exporter.py` | `src/dashboard/report_exporter.py`                         |
| `good first issue` | Add a `--models` CLI flag to `run_pipeline.py`                 | `scripts/run_pipeline.py`                                  |
| `good first issue` | Add a test for `GET /api/trends?category=Electronics`          | `tests/test_all.py`                                        |
| `enhancement`      | Add Facebook Prophet as a 6th model option                     | `src/models/trainer.py`                                    |
| `enhancement`      | Add SARIMA model for ARIMA-style baselines                     | `src/models/trainer.py`                                    |
| `enhancement`      | Email alert when anomaly score > configurable threshold        | `src/utils/scheduler.py`                                   |
| `enhancement`      | Dark/light toggle on the dashboard                             | `static/dashboard.html`                                    |
| `enhancement`      | Add `/api/products` endpoint listing all products              | `src/api/routes/analytics_routes.py`                       |
| `enhancement`      | Add pagination to `GET /api/trends` (for large datasets)       | `src/api/routes/analytics_routes.py`                       |
| `docs`             | Add screenshots to README after running the pipeline           | `README.md`                                                |
| `docs`             | Translate INSTALLATION.md to Tamil                             | `docs/INSTALLATION_ta.md`                                  |

To claim an issue: comment on it saying "I'd like to work on this" so maintainers can assign it to you.

---

## Questions?

- Open a **GitHub Discussion** for general questions about the project
- Open a **GitHub Issue** for specific bugs or feature requests
- Check the [INSTALLATION.md](INSTALLATION.md) guide for setup problems

Thank you for contributing! 🙏
