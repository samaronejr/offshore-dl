"""Fail-closed probes for the M4 historical source association."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.m4_historical_source import (
    CANDIDATE,
    assert_source_hash,
    source_bytes,
)


def test_corrupted_historical_bytes_are_rejected(tmp_path: Path) -> None:
    # Independent 3W-1 launcher digest recorded in the sealed M4 candidate.
    expected = "8b80b52c89a84fde9277edd5505dae00c7d6ac5d9320cf503d799ee6b8662df6"
    original = source_bytes(
        CANDIDATE, "scripts/run_production_3w_features.py", expected_revision=CANDIDATE
    )
    copied_source = tmp_path / "launcher.py"
    _ = copied_source.write_bytes(original + b"\n# corrupted disposable copy\n")

    with pytest.raises(AssertionError, match="M4 source digest mismatch"):
        assert_source_hash(copied_source.read_bytes(), expected)


def test_incorrect_source_pin_is_rejected() -> None:
    wrong_pin = "c14939b5d28db26ceed456b6c66a38cb988e57a3"

    with pytest.raises(AssertionError, match="incorrect M4 source pin"):
        _ = source_bytes(wrong_pin, "scripts/run_production_cdf.py", expected_revision=CANDIDATE)


def test_unavailable_required_source_object_is_an_error(tmp_path: Path) -> None:
    _ = subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)

    with pytest.raises(subprocess.CalledProcessError) as error:
        _ = source_bytes(
            CANDIDATE,
            "scripts/run_production_cdf.py",
            expected_revision=CANDIDATE,
            repository=tmp_path,
        )

    assert error.value.returncode != 0
