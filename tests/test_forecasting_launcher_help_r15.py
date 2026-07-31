from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("script", "example"),
    (
        ("scripts/run_production_spe_berg.py", "well_12"),
        ("scripts/run_production_inner_mongolia.py", "54-16X"),
    ),
)
def test_one_well_help_examples_are_truthful_and_parse(
    tmp_path: Path,
    script: str,
    example: str,
) -> None:
    # Given: the two launchers whose old examples advertised plural selection.
    help_result = subprocess.run(
        [sys.executable, script, "--help"],
        capture_output=True,
        check=False,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=30,
    )

    # When: the documented exact example is parsed in a real dry run.
    parse_result = subprocess.run(
        [
            sys.executable,
            script,
            "--models",
            "lstm",
            "--horizons",
            "7",
            "--modes",
            "per_well",
            "--wells",
            example,
            "--results-dir",
            str(tmp_path / "results"),
            "--dry-run",
        ],
        capture_output=True,
        check=False,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=30,
    )

    # Then: the documented example succeeds as written without creating output.
    assert help_result.returncode == 0, help_result.stdout + help_result.stderr
    assert parse_result.returncode == 0, parse_result.stdout + parse_result.stderr
    assert f"well={example}" in parse_result.stdout
    assert not (tmp_path / "results").exists()
