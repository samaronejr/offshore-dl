from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import scripts.run_optuna_hpo as producer
import scripts.validate_hpo_3w_results as validator

from tests.test_hpo_artifact_pipeline import valid_v2_artifact

ROOT = Path(__file__).resolve().parents[1]


def test_no_complete_trial_is_diagnostic_only() -> None:
    payload = valid_v2_artifact()
    hpo = payload["hpo"]
    assert isinstance(hpo, dict)
    trials = hpo["trials"]
    assert isinstance(trials, list)
    trial = trials[0]
    assert isinstance(trial, dict)
    trial["state"] = "PRUNED"
    trial["aggregate_stage"] = "pruned"
    trial["observed_fold_count"] = 1

    assert producer.is_complete_hpo_result(payload, dataset="3w") is False


def test_pruned_partial_diagnostics_do_not_disqualify_complete_trial() -> None:
    payload = valid_v2_artifact()
    hpo = payload["hpo"]
    assert isinstance(hpo, dict)
    trials = hpo["trials"]
    assert isinstance(trials, list)
    trials.append(
        {
            "number": 1,
            "state": "PRUNED",
            "value": None,
            "params": {"learning_rate": 0.01},
            "observed_fold_count": 1,
            "planned_fold_count": 2,
            "aggregate_stage": "pruned",
        }
    )
    hpo["n_trials"] = 2

    assert producer.is_complete_hpo_result(payload, dataset="3w") is True


def test_mixed_resume_rejects_legacy_complete_trial() -> None:
    payload = valid_v2_artifact()
    hpo = payload["hpo"]
    assert isinstance(hpo, dict)
    trials = hpo["trials"]
    assert isinstance(trials, list)
    trials.append(
        {
            "number": 1,
            "state": "COMPLETE",
            "value": 0.8,
            "params": {"learning_rate": 0.01},
        }
    )
    hpo["n_trials"] = 2

    assert producer.is_complete_hpo_result(payload, dataset="3w") is False


def test_allow_incomplete_environment_never_enables_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = tmp_path / "legacy.json"
    _ = artifact.write_text(json.dumps({"hpo": {"n_trials": 0}}))
    original = artifact.read_bytes()
    monkeypatch.setenv("ALLOW_INCOMPLETE", "1")

    skipped = producer.should_skip_existing(artifact, "3w", skip_existing=True)

    assert skipped is False
    assert artifact.read_bytes() == original


@pytest.mark.parametrize("override", ["argument", "environment"])
def test_validator_incomplete_override_cannot_write_summary_or_exit_zero(
    tmp_path: Path,
    override: str,
) -> None:
    output_dir = tmp_path / "hpo"
    artifact = validator.result_path(output_dir, "campaign", "fkmad")
    artifact.parent.mkdir(parents=True)
    _ = artifact.write_text(json.dumps({"hpo": {"n_trials": 0}}))
    original = artifact.read_bytes()
    command = [
        sys.executable,
        "scripts/validate_hpo_3w_results.py",
        "--campaign-id",
        "campaign",
        "--output-dir",
        str(output_dir),
        "--models",
        "fkmad",
        "--write-summary",
    ]
    env = os.environ.copy()
    if override == "argument":
        command.append("--allow-incomplete")
    else:
        env["ALLOW_INCOMPLETE"] = "1"

    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode != 0
    assert not (artifact.parent / "summary.json").exists()
    assert artifact.read_bytes() == original


@pytest.mark.parametrize(
    ("script_name", "model_name"),
    [
        ("_apply_fkmad_hpo_and_rerun.py", "fkmad"),
        ("_apply_convtimenet_hpo_and_rerun.py", "convtimenet"),
        ("_apply_mambasl_hpo_and_rerun.py", "mambasl"),
    ],
)
def test_apply_scripts_reject_legacy_best_params_before_any_write(
    tmp_path: Path,
    script_name: str,
    model_name: str,
) -> None:
    artifact = tmp_path / "results" / "hpo" / "3w" / f"{model_name}.json"
    yaml_path = tmp_path / "configs" / "models" / f"{model_name}.yaml"
    production = tmp_path / "scripts" / "run_production_3w_features.py"
    artifact.parent.mkdir(parents=True)
    yaml_path.parent.mkdir(parents=True)
    production.parent.mkdir(parents=True)
    original_yaml = b"model:\n  architecture:\n    d_model: 32\ntraining:\n  lr: 0.01\n"
    original_production = f'MODELS["{model_name}"] = {{"overrides": {{}}}}\n'.encode()
    _ = artifact.write_text(
        json.dumps(
            {
                "hpo": {
                    "best_params": {"d_model": 64, "lr": 0.001},
                    "best_value": 0.99,
                    "n_trials": 30,
                }
            }
        )
    )
    _ = yaml_path.write_bytes(original_yaml)
    _ = production.write_bytes(original_production)

    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script_name), "--dry-run", "--skip-rerun"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode != 0
    assert "claim-grade" in completed.stderr
    assert yaml_path.read_bytes() == original_yaml
    assert production.read_bytes() == original_production
