"""Shared test fixtures for offshore-dl tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest_plugins = ("scripts.ci.pytest_execution_policy",)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC))


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--sidecar",
        default="reports/rrv1/m4-canary-supersession-e4b03de0.json",
    )
    parser.addoption(
        "--successor",
        default=(
            "reports/rrv1/"
            "hosted-inherited-failure-compatibility-baseline-c14939b5.md"
        ),
    )
    parser.addoption(
        "--manifest",
        default="reports/rrv1/m4-final-manifest-canary-fc-e4b03de0.json",
    )


@pytest.fixture
def project_root() -> Path:
    """Return the project root directory."""
    return PROJECT_ROOT


@pytest.fixture
def configs_dir(project_root: Path) -> Path:
    """Return the configs/ directory."""
    return project_root / "configs"


@pytest.fixture
def raw_data_dir(project_root: Path) -> Path:
    """Return the data/raw/ directory."""
    return project_root / "data" / "raw"


@pytest.fixture
def processed_data_dir(project_root: Path) -> Path:
    """Return the data/processed/ directory."""
    d = project_root / "data" / "processed"
    d.mkdir(parents=True, exist_ok=True)
    return d
