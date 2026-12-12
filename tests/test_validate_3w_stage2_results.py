"""Stage-2 CPU-lane result validator against the fixed grant envelope."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.stage2_grant_support import (
    PYTHON,
    ROOT,
    VALIDATE,
    VARIANTS,
    make_env,
    make_grant,
    make_result,
    sha,
)


def run_validator(env: dict[str, str], grant_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON, str(VALIDATE), "--grant", str(grant_path)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )


def test_synthetic_complete_result_validates(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    grant_path, grant = make_grant(tmp_path, env)
    for variant in VARIANTS:
        make_result(tmp_path, grant, variant)
    result = run_validator(env, grant_path)
    assert result.returncode == 0, result.stdout + result.stderr
    for variant in VARIANTS:
        assert f"{variant:<16} ok" in result.stdout


def test_expired_grant_still_audits(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    grant_path, grant = make_grant(tmp_path, env)
    for variant in VARIANTS:
        make_result(tmp_path, grant, variant)
    now = datetime.now(UTC)
    grant["issued_utc"] = (now - timedelta(days=2)).isoformat()
    grant["expires_utc"] = (now - timedelta(days=1)).isoformat()
    grant_path.write_text(json.dumps(grant))
    result = run_validator(env, grant_path)
    assert result.returncode == 0, result.stdout + result.stderr


def test_invalid_grant_refuses(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    grant_path, grant = make_grant(tmp_path, env)
    grant["sbatch_lines_sha256"] = "0" * 64
    grant_path.write_text(json.dumps(grant))
    result = run_validator(env, grant_path)
    assert result.returncode == 4
    assert result.stderr.startswith("REFUSED=sbatch_lines_digest"), result.stderr


@pytest.mark.parametrize(
    "case, code",
    [
        ("missing_fold", "cv_folds"),
        ("non_finite_metric", "non_finite_metric"),
        ("data_config_sha", "pin_mismatch"),
        ("unbound_receipt", "publication_binding"),
        ("missing_result", "result_missing"),
        ("holdout_mode", "holdout_contract"),
        ("cache_key", "pin_mismatch"),
        ("source_commit", "pin_mismatch"),
    ],
)
def test_result_rejection_matrix(tmp_path: Path, case: str, code: str) -> None:
    env = make_env(tmp_path)
    grant_path, grant = make_grant(tmp_path, env)
    for variant in VARIANTS:
        make_result(tmp_path, grant, variant)
    root = Path(grant["results_root"]["wavelet_rf"])
    result_path = root / "result.json"
    result = json.loads(result_path.read_text())
    if case == "missing_fold":
        result["cv_fold_results"] = result["cv_fold_results"][:4]
    elif case == "non_finite_metric":
        result["test_metrics"]["f1_macro"] = float("inf")
    elif case == "data_config_sha":
        result["config_sha256"]["data"] = "9" * 64
    elif case == "unbound_receipt":
        receipt = json.loads((root / "receipt.json").read_text())
        receipt["artifacts"]["result.json"] = "0" * 64
        (root / "receipt.json").write_text(json.dumps(receipt))
    elif case == "missing_result":
        result_path.unlink()
    elif case == "holdout_mode":
        result["holdout"]["mode"] = "random"
    elif case == "cache_key":
        result["feature_cache"]["authorized_key"] = "8" * 64
    elif case == "source_commit":
        result["source"]["commit"] = "7" * 40
    if case != "missing_result":
        result_path.write_text(json.dumps(result, allow_nan=True))
        if case != "unbound_receipt":
            # Keep the receipt bound to the mutated bytes so only the named
            # defect is under test.
            receipt = json.loads((root / "receipt.json").read_text())
            receipt["artifacts"]["result.json"] = sha(result_path)
            (root / "receipt.json").write_text(json.dumps(receipt))
    outcome = run_validator(env, grant_path)
    assert outcome.returncode == 1, outcome.stdout + outcome.stderr
    row = next(line for line in outcome.stdout.splitlines() if line.startswith("wavelet_rf"))
    assert "REJECTED" in row and code in row, row
    # Other variants remain accepted: the rejection is per-variant.
    assert "physics_rf       ok" in outcome.stdout


def test_receipt_binding_is_over_bytes(tmp_path: Path) -> None:
    """A receipt naming a real but different digest is still unbound."""
    env = make_env(tmp_path)
    grant_path, grant = make_grant(tmp_path, env)
    for variant in VARIANTS:
        make_result(tmp_path, grant, variant)
    root = Path(grant["results_root"]["physics_rf"])
    receipt = json.loads((root / "receipt.json").read_text())
    receipt["artifacts"]["result.json"] = hashlib.sha256(b"other bytes").hexdigest()
    (root / "receipt.json").write_text(json.dumps(receipt))
    outcome = run_validator(env, grant_path)
    assert outcome.returncode == 1
    row = next(line for line in outcome.stdout.splitlines() if line.startswith("physics_rf"))
    assert "publication_binding" in row
