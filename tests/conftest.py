"""
pytest configuration and shared fixtures.
Placed in the root /tests/ directory so fixtures are available to all
test modules without explicit imports.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path regardless of how pytest is invoked.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def pytest_configure(config):
    """Register custom markers so tests can be selected by category."""
    config.addinivalue_line("markers", "unit: fast, no I/O unit tests")
    config.addinivalue_line("markers", "integration: tests that hit the API or disk")
    config.addinivalue_line("markers", "slow: tests that train ML models (>5 s each)")
