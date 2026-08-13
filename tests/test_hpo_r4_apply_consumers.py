from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from offshore_dl.evaluation.scalar_metric import JsonObject
from tests.fkmad_canonical_fixtures import canonical_hpo_result

ROOT = Path(__file__).resolve().parents[1]


def _claim(d_model: int) -> JsonObject:
    return canonical_hpo_result(
        "f1_macro",
        trial_values=(0.7, 0.8),
        final_cv_values=(0.72, 0.82),
        best_params={"d_model": d_model, "lr": 0.003},
        test_metrics={"f1_macro": 0.75},
        n_train=80,
        n_test=20,
    )


def _legacy_incomplete() -> JsonObject:
    return {
        "artifact_kind": "legacy_partial",
        "hpo_schema_version": 2,
        "validation_status": "incomplete",
        "claim_grade": False,
        "hpo": {
            "best_params": {"d_model": 999, "lr": 0.1},
            "best_value": 0.99,
            "n_trials": 1,
            "trials": [{"number": 0, "state": "PRUNED"}],
        },
    }


def _write_inputs(
    root: Path,
    model: str,
) -> tuple[Path, Path, Path, bytes, bytes]:
    artifact = root / "results" / "hpo" / "3w" / f"{model}.json"
    yaml_path = root / "configs" / "models" / f"{model}.yaml"
    production = root / "scripts" / "run_production_3w_features.py"
    artifact.parent.mkdir(parents=True)
    yaml_path.parent.mkdir(parents=True)
    production.parent.mkdir(parents=True)
    yaml_bytes = b"model:\n  architecture:\n    d_model: 32\ntraining:\n  lr: 0.01\n"
    production_bytes = f'MODELS["{model}"] = {{"overrides": {{}}}}\n'.encode()
    _ = yaml_path.write_bytes(yaml_bytes)
    _ = production.write_bytes(production_bytes)
    return artifact, yaml_path, production, yaml_bytes, production_bytes


@pytest.mark.parametrize(
    ("script_name", "model"),
    [
        ("_apply_fkmad_hpo_and_rerun.py", "fkmad"),
        ("_apply_mambasl_hpo_and_rerun.py", "mambasl"),
        ("_apply_convtimenet_hpo_and_rerun.py", "convtimenet"),
    ],
)
@pytest.mark.parametrize(
    ("layout", "expected_d_model", "expected_exit"),
    [
        ("basename", 111, 0),
        ("legacy_plus_versioned", 222, 0),
        ("multiple_with_malformed_middle", 333, 0),
        ("malformed_newer_rejects_prior_valid", None, 1),
        ("no_valid_claim", None, 1),
    ],
)
def test_apply_consumers_require_latest_claim_grade_artifact(
    tmp_path: Path,
    script_name: str,
    model: str,
    layout: str,
    expected_d_model: int | None,
    expected_exit: int,
) -> None:
    artifact, yaml_path, production, yaml_bytes, production_bytes = _write_inputs(
        tmp_path, model
    )
    if layout == "basename":
        _ = artifact.write_text(json.dumps(_claim(111), allow_nan=False))
    else:
        _ = artifact.write_text(json.dumps(_legacy_incomplete(), allow_nan=False))
        first = artifact.with_name(f"{model}.hpo-v2.json")
        if layout == "no_valid_claim":
            _ = first.write_text("{")
            wrong = _claim(444)
            wrong["hpo_schema_version"] = 999
            _ = artifact.with_name(f"{model}.hpo-v2-2.json").write_text(
                json.dumps(wrong, allow_nan=False)
            )
        else:
            _ = first.write_text(json.dumps(_claim(222), allow_nan=False))
            if layout in {
                "multiple_with_malformed_middle",
                "malformed_newer_rejects_prior_valid",
            }:
                _ = artifact.with_name(f"{model}.hpo-v2-2.json").write_text("{")
            if layout == "multiple_with_malformed_middle":
                _ = artifact.with_name(f"{model}.hpo-v2-3.json").write_text(
                    json.dumps(_claim(333), allow_nan=False)
                )

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / script_name),
            "--dry-run",
            "--skip-rerun",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT))),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == expected_exit
    assert yaml_path.read_bytes() == yaml_bytes
    assert production.read_bytes() == production_bytes
    if expected_d_model is not None:
        assert f'"d_model": {expected_d_model}' in completed.stdout
    else:
        assert "claim-grade" in completed.stderr
