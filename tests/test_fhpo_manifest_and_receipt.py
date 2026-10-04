"""Cross-check the generated campaign against the producer and receipt contracts.

The manifest calls the expected per-invocation artifact path
``chunk_artifact_template``; the collector's ``canonical_artifact_path`` is not
an output of run_optuna_hpo.py. No training, scheduler, or remote host is used.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from omegaconf import OmegaConf

from offshore_dl.training.optuna_invocation import HpoTrialStateFields
from scripts import run_optuna_hpo as producer

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/forecasting_hpo_sd2_launch"
CAMPAIGN_ID = "fhpo-20260916T120000Z"
PLANNED_CELLS = (
    ("fhpo-v1/A1_missing_robust/S4/lstm", "volve", "S4", "lstm", "s1"),
    ("fhpo-v1/A1_missing_robust/S4/deeponet", "volve", "S4", "deeponet", "s1"),
    ("fhpo-v1/A1_missing_robust/S4/tcn", "volve", "S4", "tcn", "s1"),
    ("fhpo-v1/A1_missing_robust/S4/patchtst", "volve", "S4", "patchtst", "s1"),
    ("fhpo-v1/A1_missing_robust/S1/lstm", "ganymede", "S1", "lstm", "excluded"),
    ("fhpo-v1/A1_missing_robust/S1/deeponet", "ganymede", "S1", "deeponet", "excluded"),
    ("fhpo-v1/A1_missing_robust/S1/tcn", "ganymede", "S1", "tcn", "excluded"),
    ("fhpo-v1/A1_missing_robust/S1/patchtst", "ganymede", "S1", "patchtst", "excluded"),
)
REFERENCE_FIELDS = frozenset([
    "schema", "cell_id", "array_index", "attempt", "stage", "campaign", "slurm_job_id",
    "slurm_array_job_id", "slurm_array_task_id", "node", "start_utc", "end_utc", "duration_s",
    "exit_code", "disposition", "gate_failed", "compute_command", "argv", "compute_commit",
    "compute_tree", "source_clean", "config_sha256", "dataset_fingerprint_sha256",
    "sif_sha256", "manifest_sha256", "oci_digest", "artifact_path", "artifact_sha256",
    "artifact_bytes", "summary_path", "epochs", "screening_only", "claim_grade",
    "promotion_allowed", "preprocessing_profile", "split_fingerprint", "gpu_name",
    "log_out", "log_err", "producer_log",
])
STUDY_FIELDS = frozenset([
    "study_name", "study_db_sha256", "study_db_backup_sha256", "search_space_sha256",
    "n_trials_requested", "n_trials_distinct", "converged_early", "imputer_fit_calls",
    "imputer_fit_scope_sha256", "best_trial", "best_value", "sampler_seed", "chunk_index",
    "chunks_total", "trials_at_chunk_start", "trials_at_chunk_end", "attempted_cumulative",
    "final_eval", "optuna_version", "torch_version", "cuda_version",
]) | frozenset(HpoTrialStateFields.__required_keys__)
RECEIPT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "fhpo-cell-receipt-v1",
    "type": "object",
    "required": sorted(REFERENCE_FIELDS | STUDY_FIELDS),
    "properties": {
        "schema": {"const": "fhpo-cell-receipt-v1"},
        **{key: {"type": "string", "pattern": "^[0-9a-f]{64}$"}
           for key in ("study_db_sha256", "study_db_backup_sha256",
                       "search_space_sha256", "imputer_fit_scope_sha256")},
        **{key: {"type": "integer", "minimum": 0}
           for key in STUDY_FIELDS
           if key.startswith("n_trials") or key in (
               "imputer_fit_calls", "best_trial", "sampler_seed", "chunk_index",
               "trials_at_chunk_start", "trials_at_chunk_end", "attempted_cumulative")},
        **{key: {"type": "string", "minLength": 1}
           for key in ("study_name", "invocation_id", "optuna_version",
                       "torch_version", "cuda_version")},
        "chunks_total": {"type": ["integer", "null"], "minimum": 1},
        "best_value": {"type": "number"},
        "converged_early": {"type": "boolean"},
        "final_eval": {"type": "boolean"},
    },
}


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def manifest(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("fhpo-manifest")
    campaign = json.loads((LAUNCH / "campaign.json").read_text())
    campaign["campaign"] = CAMPAIGN_ID
    dump(root / "campaign.json", campaign)
    result = subprocess.run(
        [sys.executable, str(LAUNCH / "generate_manifest.py"),
         "--campaign", str(root / "campaign.json"),
         "--output", str(root / "manifest.json")],
        capture_output=True, text=True, timeout=30, cwd=ROOT,
    check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads((root / "manifest.json").read_text())


def test_manifest_exact_cell_ids_and_order(manifest: dict[str, Any]) -> None:
    assert [(cell["array_index"], cell["cell_id"]) for cell in manifest["cells"]] == [
        (index, planned[0]) for index, planned in enumerate(PLANNED_CELLS)
    ]


@pytest.mark.parametrize("index,planned", enumerate(PLANNED_CELLS),
                         ids=[row[0] for row in PLANNED_CELLS])
def test_each_cell_matches_real_producer_paths(
    manifest: dict[str, Any], tmp_path: Path, index: int, planned: tuple[str, ...],
) -> None:
    cell = manifest["cells"][index]
    assert tuple(cell[key] for key in ("cell_id", "dataset", "scenario", "model", "stage")) == planned
    assert cell["horizon"] == "h7"
    assert cell["seed"] == 42
    assert cell["preprocessing_profile"] == "A1_missing_robust"
    assert cell["evaluation_track"] == "all_period"
    assert cell["well_mode"] == "multi_well"
    output = tmp_path / "results" / f"cell-{index:02d}" / "chunk-01"

    def resolve(template: str) -> str:
        return template.replace("${ROOT}", str(tmp_path)).replace(
            "${RESULT_ROOT}", str(output)).replace("chunk-CC", "chunk-01")

    argv = shlex.split(resolve(cell["compute_command"]))
    # Read the real command's operands, not duplicate the generator's formulas.
    args = SimpleNamespace(**{
        flag[2:].replace("-", "_"): argv[argv.index(flag) + 1]
        for flag in ("--dataset", "--models", "--horizon", "--campaign-id",
                     "--preprocessing-profile", "--evaluation-track",
                     "--storage-dir", "--output-dir")
    })
    artifact = producer._result_path(
        Path(args.output_dir), args.dataset, args.campaign_id, args.models,
        args.horizon, args.preprocessing_profile, args.evaluation_track,
    )
    assert Path(resolve(cell["chunk_artifact_template"])) == artifact
    preflight = producer._result_path(
        Path(resolve(cell["preflight_output_path"])), args.dataset,
        args.campaign_id, args.models, args.horizon,
        args.preprocessing_profile, args.evaluation_track,
    )
    assert Path(resolve(cell["preflight_artifact_path"])) == preflight
    study = producer._campaign_study_name(
        args.dataset, args.models, args.horizon, campaign_id=args.campaign_id,
        preprocessing_profile=args.preprocessing_profile,
        evaluation_track=args.evaluation_track,
    )
    assert cell["study_name"] == study
    for storage, field in (
        (Path(args.storage_dir), "expected_study_db_path"),
        (tmp_path / "preflight/optuna", "preflight_study_db_path"),
    ):
        config = OmegaConf.create({"optuna": {}})
        producer._configure_optuna_storage(config, storage, study, resume=False, force=False)
        assert config.optuna.storage == "sqlite:///" + resolve(cell[field])


@pytest.fixture
def built_receipt(tmp_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Execute the cell script's unmodified receipt builder on real SQLite files."""
    run = tmp_path / "run"
    cell = manifest["cells"][0]
    study = cell["study_name"]
    db = tmp_path / "optuna" / (study + ".db")
    backup = tmp_path / "optuna/backups/cell-00.chunk-02.db"
    db.parent.mkdir()
    # All states are represented: attempted is 30, not the 28 terminal trials.
    states = ["COMPLETE"] * 24 + ["PRUNED"] * 3 + ["FAIL", "RUNNING", "WAITING"]
    with sqlite3.connect(db) as connection:
        connection.executescript(
            "CREATE TABLE studies (study_id INTEGER PRIMARY KEY, study_name TEXT);"
            "CREATE TABLE trials (trial_id INTEGER PRIMARY KEY, study_id INTEGER, state TEXT);"
            "CREATE TABLE trial_params (trial_id INTEGER, param_name TEXT, param_value REAL);"
        )
        connection.execute("INSERT INTO studies VALUES (1, ?)", (study,))
        for index, state in enumerate(states):
            connection.execute("INSERT INTO trials VALUES (?, 1, ?)", (index, state))
            connection.execute("INSERT INTO trial_params VALUES (?, 'lr', ?)", (index, index / 1000))
    hpo = {
        "invocation_id": "fixture-finalize", "n_trials": 30, "n_trials_total": 30,
        "n_trials_complete": 24, "n_trials_pruned": 3, "n_trials_failed": 1,
        "n_trials_running": 1, "n_trials_waiting": 1,
        "n_trials_existing_before_run": 30, "n_trials_started_this_run": 0,
        "n_trials_foreign_started_during_run": 0,
        **{f"n_trials_{state}_this_run": 0
           for state in ("complete", "pruned", "failed", "running", "waiting")},
        "n_trials_requested": 0, "converged_early": False,
        "imputer_fit_calls": 0, "imputer_fit_calls_cumulative": 72,
        "imputer_fit_scope_sha256": "b" * 64,
        # Deliberately opaque: copying this value must not require YAML or a
        # search_space payload, nor recompute a digest from host-side config.
        "search_space_sha256": "c" * 64, "best_trial": 3, "best_value": 0.125,
    }
    artifact = tmp_path / "result.json"
    dump(artifact, {"hpo": hpo, "claim_grade": True, "validation_status": "complete"})
    dump(run / "cell.json", cell)
    dump(run / "paths.json", {"study_db": str(db), "study_db_backup": str(backup), "study_name": study})
    dump(run / "check.json", {"artifact_path": str(artifact), "artifact_sha256": sha(artifact)})
    dump(run / "plan.json", {"trials_at_chunk_start": 30, "final_eval": True, "target": 30})
    dump(run / "versions.json", {"optuna": "4.5.0", "torch": "2.8.0", "cuda": "12.8"})
    dump(run / "campaign.snapshot.json", {"campaign": CAMPAIGN_ID, "science": {"n_trials": 30}})
    source = (LAUNCH / "slurm_hpo_cell.sh").read_text()
    match = re.search(r"<<'PY_RECEIPT'[^\n]*\n(.*?)\nPY_RECEIPT\n", source, re.DOTALL)
    assert match is not None
    env = dict(os.environ, FHPO_ROOT=str(tmp_path), FHPO_STAGE="s1", FHPO_CHUNK="2",
               FHPO_ATTEMPT="1", SLURM_ARRAY_TASK_ID="0", SLURM_JOB_ID="100",
               SLURM_ARRAY_JOB_ID="99", SLURMD_NODENAME="fixture-node")
    result = subprocess.run(
        [sys.executable, "-B", "-", str(run), str(tmp_path / "receipt.json"),
         "0", "completed", "", "1700000000", "1700000000", "true",
         "d" * 40, "e" * 40, "fixture-gpu"],
        input=match.group(1), env=env, capture_output=True, text=True, timeout=30,
    check=False,
    )
    assert result.returncode == 0, result.stderr
    return {"receipt": json.loads((run / "receipt.tmp").read_text()),
            "hpo": hpo, "db": db, "backup": backup}


def test_cell_script_receipt_satisfies_complete_v1_schema(built_receipt: dict[str, Any]) -> None:
    Draft202012Validator.check_schema(RECEIPT_SCHEMA)
    errors = list(Draft202012Validator(RECEIPT_SCHEMA).iter_errors(built_receipt["receipt"]))
    assert not errors, "\n".join(error.message for error in errors)


def test_receipt_copies_artifact_identity_and_all_trial_state_fields(built_receipt: dict[str, Any]) -> None:
    receipt, hpo = built_receipt["receipt"], built_receipt["hpo"]
    fields = HpoTrialStateFields.__required_keys__ | {
        "search_space_sha256", "n_trials_requested", "converged_early",
        "imputer_fit_calls", "imputer_fit_scope_sha256", "best_trial", "best_value",
    }
    assert {key: receipt.get(key) for key in fields} == {key: hpo[key] for key in fields}


def test_receipt_db_hashes_and_attempted_include_running_and_waiting(built_receipt: dict[str, Any]) -> None:
    row = built_receipt["receipt"]
    assert row["study_db_sha256"] == sha(built_receipt["db"])
    assert row["study_db_backup_sha256"] == sha(built_receipt["backup"])
    assert row["study_db_sha256"] == row["study_db_backup_sha256"]
    assert row["attempted_cumulative"] == row["trials_at_chunk_end"] == row["n_trials_total"] == 30
    assert sum(row["n_trials_" + state] for state in ("complete", "pruned", "failed", "running", "waiting")) == 30
    assert row["n_trials_distinct"] == 30
    assert row["n_trials_requested"] == 0
    assert row["final_eval"] is True
    assert (row["optuna_version"], row["torch_version"], row["cuda_version"]) == ("4.5.0", "2.8.0", "12.8")


@pytest.mark.parametrize("removed", sorted(STUDY_FIELDS))
def test_schema_rejects_each_missing_study_identity_field(removed: str) -> None:
    # Independent schema fixture, not a repaired copy of the builder's output.
    row: dict[str, Any] = {key: None for key in REFERENCE_FIELDS | STUDY_FIELDS}
    row["schema"] = "fhpo-cell-receipt-v1"
    for key, spec in RECEIPT_SCHEMA["properties"].items():
        if key == "schema" or key == "chunks_total":
            continue
        kind = spec.get("type")
        row[key] = ("a" * 64 if "pattern" in spec else "fixture") if kind == "string" else (
            False if kind == "boolean" else 0)
    validator = Draft202012Validator(RECEIPT_SCHEMA)
    validator.validate(row)
    del row[removed]
    errors = list(validator.iter_errors(row))
    assert len(errors) == 1
    assert errors[0].validator == "required"
    assert removed in errors[0].validator_value
    assert removed not in errors[0].instance
