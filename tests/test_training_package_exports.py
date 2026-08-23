from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_EXPORTS = [
    "CostTracker",
    "EarlyStopping",
    "ExperimentRunner",
    "Trainer",
    "convergence_callback",
    "create_study",
    "run_hpo",
]
EXPORT_TARGETS = [
    ("CostTracker", "offshore_dl.training.trainer"),
    ("EarlyStopping", "offshore_dl.training.trainer"),
    ("ExperimentRunner", "offshore_dl.training.experiment"),
    ("Trainer", "offshore_dl.training.trainer"),
    ("convergence_callback", "offshore_dl.training.optuna_utils"),
    ("create_study", "offshore_dl.training.optuna_utils"),
    ("run_hpo", "offshore_dl.training.optuna_utils"),
]


def test_hpo_result_schema_import_does_not_load_training_runtime() -> None:
    probe = """
import importlib
import json
import sys

importlib.import_module("offshore_dl.training.hpo_result_schema")
blocked = [
    name
    for name in (
        "offshore_dl.training.experiment",
        "offshore_dl.training.trainer",
        "offshore_dl.training.optuna_utils",
    )
    if name in sys.modules
]
print(json.dumps(blocked))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")

    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == []


def test_public_export_list_remains_stable() -> None:
    training = importlib.import_module("offshore_dl.training")

    assert training.__all__ == PUBLIC_EXPORTS


@pytest.mark.parametrize(("name", "module_name"), EXPORT_TARGETS)
def test_public_export_resolves_to_underlying_object(
    name: str,
    module_name: str,
) -> None:
    training = importlib.import_module("offshore_dl.training")
    expected = getattr(importlib.import_module(module_name), name)

    assert getattr(training, name) is expected
    assert training.__dict__[name] is expected


def test_unknown_package_attribute_is_rejected() -> None:
    training = importlib.import_module("offshore_dl.training")

    with pytest.raises(AttributeError, match="has no attribute 'missing_export'"):
        _ = training.missing_export
