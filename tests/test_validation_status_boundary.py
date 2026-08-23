from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_MANIFEST_IMPORTS = (
    "offshore_dl.training.hpo_result_schema",
    "offshore_dl.training.hpo_claim_parser",
    "offshore_dl.training.experiment",
    "offshore_dl.training.trainer",
    "offshore_dl.training.optuna_utils",
    "offshore_dl.evaluation.metrics",
    "offshore_dl.evaluation.classification_scores",
)


def test_manifest_import_uses_only_lightweight_validation_status() -> None:
    probe = f"""
import importlib
import json
import sys

importlib.import_module("offshore_dl.campaigns.manifest")
print(json.dumps({{
    "manifest_loaded": "offshore_dl.campaigns.manifest" in sys.modules,
    "status_module_loaded": "offshore_dl.training.validation_status" in sys.modules,
    "forbidden": [
        name
        for name in {FORBIDDEN_MANIFEST_IMPORTS!r}
        if name in sys.modules
    ],
}}))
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
    assert json.loads(completed.stdout) == {
        "manifest_loaded": True,
        "status_module_loaded": True,
        "forbidden": [],
    }


def test_hpo_schema_reexports_shared_validation_status() -> None:
    contract = importlib.import_module("offshore_dl.training.hpo_result_schema")
    status_module = importlib.import_module("offshore_dl.training.validation_status")

    assert contract.ValidationStatus is status_module.ValidationStatus


def test_validation_status_preserves_string_enum_behavior() -> None:
    status_module = importlib.import_module("offshore_dl.training.validation_status")
    validation_status = status_module.ValidationStatus
    expected = (
        ("COMPLETE", "complete", '"complete"'),
        ("INCOMPLETE", "incomplete", '"incomplete"'),
        ("INVALID", "invalid", '"invalid"'),
        ("WAITING", "waiting", '"waiting"'),
    )

    assert tuple(member.name for member in validation_status) == tuple(
        name for name, _, _ in expected
    )
    assert tuple(member.value for member in validation_status) == tuple(
        value for _, value, _ in expected
    )
    for name, value, encoded in expected:
        member = getattr(validation_status, name)
        assert validation_status(value) is member
        assert member == value
        assert hash(member) == hash(value)
        assert str(member) == value
        assert json.dumps(member) == encoded


def test_hpo_parser_returns_shared_validation_status_member() -> None:
    contract = importlib.import_module("offshore_dl.training.hpo_result_schema")
    status_module = importlib.import_module("offshore_dl.training.validation_status")

    parsed = contract.parse_result_artifact(
        {
            "artifact_kind": "hpo_error",
            "hpo_schema_version": 2,
            "validation_status": "invalid",
            "claim_grade": False,
        },
        expected_kind=contract.ArtifactKind.HPO_ERROR,
    )

    assert parsed.validation_status is status_module.ValidationStatus.INVALID
