"""Regression coverage for the fhpo campaign oracle, gates, and closure."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/forecasting_hpo_sd2_launch"
TOOLS = LAUNCH / "fhpo_tools.py"
REAL_CAMPAIGN = LAUNCH / "campaign.json"
REAL_MANIFEST = LAUNCH / "manifest.json"
EMPTY_DB = ROOT / "results/pre_fix/hpo/3w/optuna_deeponet_3w.db"

SPEC = importlib.util.spec_from_file_location("fhpo_tools", TOOLS)
assert SPEC is not None and SPEC.loader is not None
tools = importlib.util.module_from_spec(SPEC)
sys.modules["fhpo_tools"] = tools
SPEC.loader.exec_module(tools)

CAMPAIGN_ID = "fhpo-20260916T000000Z"
MODELS = ("lstm", "deeponet", "tcn", "patchtst")


def save_json(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    return path


def load_json(path: Path):
    return json.loads(path.read_text())


def _params_for(model: str, lr: float) -> dict:
    """One valid parameter vector per model inside the sanitized space."""
    base = {
        "lstm": {"hidden_size": 128, "num_layers": 1, "dropout": 0.1,
                 "lr": lr, "batch_size": 16, "scheduler": "cosine"},
        "patchtst": {"d_model": 128, "n_heads": 4, "n_layers": 2,
                     "lr": lr, "dropout": 0.05},
        "deeponet": {"rank": 64, "lr": lr, "dropout": 0.05,
                     "batch_size": 16, "scheduler": "cosine"},
        "tcn": {"n_channels": 64, "n_layers": 4, "kernel_size": 3,
                "dropout": 0.05, "lr": lr},
    }
    return dict(base[model])


def _search_space(model: str) -> dict:
    """The sanitized space shape the pinned producer emits."""
    spaces = {
        "lstm": {
            "batch_size": {"choices": [16, 32, 64, 128], "type": "categorical"},
            "dropout": {"high": 0.5, "low": 0.1, "type": "float"},
            "hidden_size": {"choices": [128, 256, 512], "type": "categorical"},
            "lr": {"high": 0.01, "log": True, "low": 1e-05, "type": "float"},
            "num_layers": {"high": 3, "low": 1, "type": "int"},
            "scheduler": {"choices": ["cosine", "onecycle"], "type": "categorical"},
        },
        "patchtst": {
            "d_model": {"choices": [128, 256, 512], "type": "categorical"},
            "dropout": {"high": 0.3, "low": 0.05, "type": "float"},
            "lr": {"high": 0.001, "log": True, "low": 5e-06, "type": "float"},
            "n_heads": {"choices": [4, 8, 16], "type": "categorical"},
            "n_layers": {"high": 6, "low": 2, "type": "int"},
        },
        "deeponet": {
            "batch_size": {"choices": [16, 32, 64, 128], "type": "categorical"},
            "dropout": {"high": 0.3, "low": 0.05, "type": "float"},
            "lr": {"high": 0.005, "log": True, "low": 1e-05, "type": "float"},
            "rank": {"choices": [64, 128, 256], "type": "categorical"},
            "scheduler": {"choices": ["cosine", "onecycle"], "type": "categorical"},
        },
        "tcn": {
            "dropout": {"high": 0.5, "low": 0.05, "type": "float"},
            "kernel_size": {"choices": [3, 5, 7], "type": "categorical"},
            "lr": {"high": 0.01, "log": True, "low": 0.0001, "type": "float"},
            "n_channels": {"choices": [64, 128, 256], "type": "categorical"},
            "n_layers": {"high": 8, "low": 4, "type": "int"},
        },
    }
    return copy.deepcopy(spaces[model])


def _trial(number: int, model: str, value: float, *, lr: float,
           state: str = "COMPLETE") -> dict:
    params = _params_for(model, lr)
    if state == "COMPLETE":
        from offshore_dl.evaluation.aggregation import aggregate_scalar_fold_metrics
        from offshore_dl.training.trial_metric_provenance import (
            build_cv_metric_provenance,
        )
        fold_values = [value - 0.01, value, value + 0.01]
        folds = [{"metrics": {"mae": v}} for v in fold_values]
        value = sum(fold_values) / len(fold_values)
    trial = {"number": number, "state": state, "value": value, "params": params}
    if state == "COMPLETE":
        trial.update({
            "cv_aggregate": dict(aggregate_scalar_fold_metrics(
                folds, metric_names=("mae",))),
            "cv_metric_names": ["mae"],
            "cv_metric_provenance": build_cv_metric_provenance(folds, "mae"),
            "planned_fold_count": 3,
            "observed_fold_count": 3,
            "aggregate_stage": "complete",
        })
    return trial


def make_artifact(
    model: str,
    dataset: str,
    *,
    n_complete: int = 30,
    n_pruned: int = 0,
    n_failed: int = 0,
    n_running: int = 0,
    n_waiting: int = 0,
    requested: int = 0,
    existing_before: int | None = None,
    imputer_calls: int = 0,
    imputer_cumulative: int = 90,
    converged_early: bool = False,
    foreign: int = 0,
    final_eval: bool = True,
    distinct: int | None = None,
    best_value: float | None = None,
    timing: dict | None = None,
) -> dict:
    """A producer-shaped canonical artifact for one cell."""
    total = n_complete + n_pruned + n_failed + n_running + n_waiting
    trials: list = []
    number = 0
    # Distinct parameter vectors across COMPLETE trials; repeats fill the rest.
    distinct = n_complete if distinct is None else distinct
    for i in range(n_complete):
        lr = 1e-5 * (2.0 ** (i % max(distinct, 1)))
        trials.append(_trial(number, model, 0.5 + 0.001 * i, lr=lr))
        number += 1
    for _ in range(n_pruned):
        trials.append({"number": number, "state": "PRUNED", "value": None,
                       "params": _params_for(model, 1e-5)})
        number += 1
    for _ in range(n_failed):
        trials.append({"number": number, "state": "FAIL", "value": None,
                       "params": _params_for(model, 1e-5)})
        number += 1
    for _ in range(n_running):
        trials.append({"number": number, "state": "RUNNING", "value": None,
                       "params": _params_for(model, 1e-5)})
        number += 1
    for _ in range(n_waiting):
        trials.append({"number": number, "state": "WAITING", "value": None,
                       "params": _params_for(model, 1e-5)})
        number += 1
    best = trials[0] if n_complete else None
    space = _search_space(model)
    if existing_before is None:
        existing_before = total if requested == 0 else 0
    started_this_run = total - existing_before - foreign
    artifact = {
        "artifact_kind": "hpo_model_result",
        "hpo_schema_version": 2,
        "trial_metric_schema_version": 1,
        "validation_status": "complete",
        "claim_grade": True,
        "campaign_id": CAMPAIGN_ID,
        "campaign": {"campaign_id": CAMPAIGN_ID,
                     "preprocessing_profile": "A1_missing_robust",
                     "evaluation_track": "all_period"},
        "final_eval": final_eval,
        "selection_metric": "mae",
        "hpo": {
            # The fixture retains its established invocation identity conversion.
            "invocation_id": "inv-%s" % model,  # noqa: UP031
            "best_trial": best["number"] if best else 0,
            "best_params": dict(best["params"]) if best else {},
            "best_value": best["value"] if best_value is None else best_value,
            "n_trials": total,
            "n_trials_total": total,
            "n_trials_complete": n_complete,
            "n_trials_pruned": n_pruned,
            "n_trials_failed": n_failed,
            "n_trials_running": n_running,
            "n_trials_waiting": n_waiting,
            "n_trials_existing_before_run": existing_before,
            "n_trials_started_this_run": started_this_run,
            "n_trials_foreign_started_during_run": foreign,
            "n_trials_complete_this_run": n_complete,
            "n_trials_pruned_this_run": n_pruned,
            "n_trials_failed_this_run": n_failed,
            "n_trials_running_this_run": n_running,
            "n_trials_waiting_this_run": n_waiting,
            "n_trials_requested": requested,
            "converged_early": converged_early,
            "trials": trials,
            "search_space": space,
            "search_space_sha256": tools._canonical_sha256(space),
            "imputer_fit_calls": imputer_calls,
            "imputer_fit_calls_cumulative": imputer_cumulative,
            "imputer_fit_scope_sha256": "a" * 64,
        },
        "test_metrics": {"mae": 0.5, "rmse": 0.7, "r2": 0.8,
                         "r2_prod": 0.75, "mase": 0.9},
        "cv_aggregate": _final_cv_aggregate(),
        "split_metadata": {"n_train": 1000, "n_test": 100, "n_cv_folds": 3,
                           "n_trial_folds": 3, "input_window": 90,
                           "horizon": 7},
        "timing": timing or {"setup_s": 10.0, "dataset_build_s": 20.0,
                             "trial_fit_s": [100.0, 110.0],
                             "final_eval_s": 300.0, "total_s": 500.0},
        "baseline_kwargs": {},
        "best_kwargs": {},
    }
    return artifact


def _final_cv_aggregate() -> dict:
    from offshore_dl.evaluation.aggregation import aggregate_scalar_fold_metrics
    folds = [{"metrics": {"mae": v}} for v in (0.49, 0.50, 0.51)]
    return dict(aggregate_scalar_fold_metrics(folds, metric_names=("mae",)))


def make_study_db(path: Path, study_name: str, *, n_complete: int,
                  n_pruned: int = 0, n_failed: int = 0,
                  n_running: int = 0) -> Path:
    """A real Optuna SQLite DB whose trial rows match the artifact counts."""
    optuna = pytest.importorskip("optuna")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    study = optuna.create_study(
        storage="sqlite:///" + str(path), study_name=study_name,
        load_if_exists=True,
    )
    for i in range(n_complete):
        study.add_trial(optuna.trial.create_trial(value=0.5 + 0.001 * i))
    for _ in range(n_pruned):
        study.add_trial(
            optuna.trial.create_trial(state=optuna.trial.TrialState.PRUNED))
    for _ in range(n_failed):
        study.add_trial(
            optuna.trial.create_trial(state=optuna.trial.TrialState.FAIL))
    for _ in range(n_running):
        study.ask()
    return path


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """A bound-campaign evidence root with the real manifest and campaign."""
    evid = tmp_path / "evid"
    evid.mkdir()
    campaign = load_json(REAL_CAMPAIGN)
    campaign["campaign"] = CAMPAIGN_ID
    campaign["remote"]["root"] = (
        "/scratch/hubdigital_coppe/samarone.lima/" + CAMPAIGN_ID
    )
    manifest = load_json(REAL_MANIFEST)
    manifest["campaign"] = CAMPAIGN_ID
    manifest_path = save_json(evid / "manifest.json", manifest)
    campaign["manifest"]["sha256"] = tools.sha256_file(manifest_path)
    save_json(evid / "campaign.json", campaign)
    return evid


def _cell(bundle_path: Path, index: int) -> dict:
    return load_json(bundle_path / "manifest.json")["cells"][index]


def _resolve(bundle_path: Path, template: str) -> Path:
    text = template.replace("${ROOT}", str(bundle_path))
    return Path(text.replace("<campaign-id>", CAMPAIGN_ID))


def place_cell(bundle_path: Path, index: int, artifact: dict | None = None,
               *, n_complete: int = 30, n_pruned: int = 0, n_failed: int = 0,
               n_running: int = 0, db: bool = True) -> Path:
    """Write a canonical artifact and matching study DB for one cell."""
    cell = _cell(bundle_path, index)
    if artifact is None:
        artifact = make_artifact(
            cell["model"], cell["dataset"], n_complete=n_complete,
            n_pruned=n_pruned, n_failed=n_failed, n_running=n_running)
    path = _resolve(bundle_path, cell["canonical_artifact_path"])
    save_json(path, artifact)
    if db:
        study = cell["study_name"].replace("<campaign-id>", CAMPAIGN_ID)
        make_study_db(
            _resolve(bundle_path, cell["expected_study_db_path"]), study,
            n_complete=n_complete, n_pruned=n_pruned, n_failed=n_failed,
            n_running=n_running)
    return path


def place_all(bundle_path: Path, **kwargs) -> None:
    for index in range(8):
        place_cell(bundle_path, index, **kwargs)


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOLS), *args],
        capture_output=True, text=True, timeout=120,
    check=False,
    )


def verdict(bundle_path: Path, index: int, *, preflight: bool = False) -> dict:
    # Both legacy branches retain percent integer coercion and receipt padding.
    name = "receipts/preflight/cell-%02d.validated.json" % index if preflight \
        else "receipts/cell-%02d.validated.json" % index  # noqa: UP031
    return load_json(bundle_path / name)


@pytest.mark.parametrize("index,expected", [
    (0, "EVID_INPUTS_MISSING FIELD_TYPE manifest.cells[0].array_index expected integer"),
    (7, "EVID_INPUTS_MISSING FIELD_TYPE manifest.cells[7].array_index expected integer"),
])
def test_manifest_cell_context_refusal_preserves_order_and_effects(
    bundle: Path, index: int, expected: str,
) -> None:
    manifest = load_json(bundle / "manifest.json")
    manifest["cells"][index]["array_index"] = True
    del manifest["cells"][index]["cell_id"]
    manifest_path = save_json(bundle / "manifest.json", manifest)
    campaign = load_json(bundle / "campaign.json")
    campaign["manifest"]["sha256"] = tools.sha256_file(manifest_path)
    save_json(bundle / "campaign.json", campaign)
    before = {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}

    with pytest.raises(tools.ToolError) as raised:
        tools.load_bundle(bundle)
    assert raised.value.code == tools.EXIT_INPUTS
    assert raised.value.message == expected
    assert isinstance(raised.value.__cause__, tools.ToolError)
    assert raised.value.__cause__.code == tools.EXIT_EVIDENCE
    result = run_cli("validate", "--evid", str(bundle))
    assert result.returncode == tools.EXIT_INPUTS
    assert result.stdout == ""
    assert result.stderr == f"fhpo: {expected}\n"
    assert {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("mismatch", ["cells", "gate-hours"])
def test_bundle_size_and_gate_refusal_preserves_message_and_effects(
    bundle: Path, mismatch: str,
) -> None:
    campaign = load_json(bundle / "campaign.json")
    if mismatch == "cells":
        manifest = load_json(bundle / "manifest.json")
        manifest["cells"].pop()
        manifest_path = save_json(bundle / "manifest.json", manifest)
        campaign["manifest"]["sha256"] = tools.sha256_file(manifest_path)
    else:
        campaign["budget"]["gate_hours"] = 169.5
    save_json(bundle / "campaign.json", campaign)
    before = {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}
    expected = "EVID_INPUTS_MISSING expected 8 cells and gate_hours=170.0"

    with pytest.raises(tools.ToolError) as raised:
        tools.load_bundle(bundle)
    assert raised.value.code == tools.EXIT_INPUTS
    assert raised.value.message == expected
    assert isinstance(raised.value.__cause__, tools.ToolError)
    assert raised.value.__cause__.code == tools.EXIT_INPUTS
    result = run_cli("validate", "--evid", str(bundle))
    assert result.returncode == tools.EXIT_INPUTS
    assert result.stdout == ""
    assert result.stderr == f"fhpo: {expected}\n"
    assert {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()} == before


# --------------------------------------------------------------------- accept


def test_validate_accepts_all_eight_cells(bundle: Path) -> None:
    place_all(bundle)
    assert run_cli("validate", "--evid", str(bundle)).returncode == 0
    for index in range(8):
        result = verdict(bundle, index)
        assert result["status"] == "validated", result["reason"]


def test_validate_accepts_stale_running_trial(bundle: Path) -> None:
    # 29 COMPLETE + 1 stale RUNNING: the three-term sum (29) would wrongly
    # reject; attempted := n_trials_total (30) accepts.
    place_cell(bundle, 0, n_complete=29, n_running=1)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "0").returncode == 0
    result = verdict(bundle, 0)
    assert result["status"] == "validated", result["reason"]
    assert result["details"]["n_trials_total"] == 30


def test_validate_accepts_finalize_artifact(bundle: Path) -> None:
    # The canonical deliverable: n_trials_requested=0, imputer_fit_calls=0,
    # cumulative>0, existing_before==total==30, final_eval true.
    artifact = make_artifact("lstm", "volve", requested=0, existing_before=30,
                           imputer_calls=0, imputer_cumulative=270)
    place_cell(bundle, 0, artifact)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "0").returncode == 0
    assert verdict(bundle, 0)["status"] == "validated"


def test_validate_accepts_science_requested_30(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve", requested=30, existing_before=0,
                           imputer_calls=90, imputer_cumulative=90)
    place_cell(bundle, 0, artifact)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "0").returncode == 0
    assert verdict(bundle, 0)["status"] == "validated"


# --------------------------------------------------------------------- reject


def _reject_reason(bundle: Path, index: int, artifact: dict,
                   *, db: bool = True) -> str:
    place_cell(bundle, index, artifact, db=db)
    # Preserve the fixture's numeric CLI coercion and original return-code assertion.
    assert run_cli("validate", "--evid", str(bundle), "--cell",
                   "%02d" % index).returncode == 0  # noqa: UP031
    result = verdict(bundle, index)
    assert result["status"] != "validated"
    return result["reason"]


def test_reject_error_payload(bundle: Path) -> None:
    payload = {"artifact_kind": "hpo_error", "validation_status": "invalid",
               "claim_grade": False,
               "error": {"code": "producer_failure", "field": "artifact",
                         "detail": "boom", "exception_type": "RuntimeError"}}
    reason = _reject_reason(bundle, 0, payload)
    assert "error_payload" in reason


def test_reject_final_eval_false(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve", final_eval=False)
    artifact["validation_status"] = "incomplete"
    artifact["claim_grade"] = False
    artifact["test_metrics"] = {}
    artifact["cv_aggregate"] = {}
    reason = _reject_reason(bundle, 0, artifact)
    assert "final_eval" in reason or "validation_status" in reason


def test_reject_stale_best_params_loss_type(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve")
    artifact["hpo"]["best_params"]["loss_type"] = "focal"
    reason = _reject_reason(bundle, 0, artifact)
    assert "stale_search_space" in reason


def test_reject_stale_best_params_focal_gamma(bundle: Path) -> None:
    artifact = make_artifact("deeponet", "volve")
    artifact["hpo"]["best_params"]["focal_gamma"] = 2.0
    reason = _reject_reason(bundle, 1, artifact)
    assert "stale_search_space" in reason


def test_reject_n_trials_total_not_30(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve", n_complete=29)
    reason = _reject_reason(bundle, 0, artifact)
    assert "n_trials_total" in reason


def test_reject_preflight_artifact_as_science(bundle: Path) -> None:
    # A 2-trial pre-flight artifact with final_eval true is shaped like a
    # claim artifact; n_trials_total == 30 is the discriminating check.
    artifact = make_artifact("lstm", "volve", n_complete=2, requested=2,
                             existing_before=0, imputer_calls=6,
                             imputer_cumulative=6)
    reason = _reject_reason(bundle, 0, artifact)
    assert "n_trials_total" in reason


def test_reject_converged_early(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve", converged_early=True)
    reason = _reject_reason(bundle, 0, artifact)
    assert "converged_early" in reason


def test_reject_missing_imputer_cumulative(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve")
    del artifact["hpo"]["imputer_fit_calls_cumulative"]
    reason = _reject_reason(bundle, 0, artifact)
    assert "imputer_fit_calls_cumulative" in reason


def test_reject_zero_imputer_cumulative(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve", imputer_cumulative=0)
    reason = _reject_reason(bundle, 0, artifact)
    assert "imputer_fit_calls_cumulative" in reason


def test_reject_foreign_trials(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve", foreign=2, existing_before=28)
    reason = _reject_reason(bundle, 0, artifact)
    assert "foreign_trials" in reason


def test_reject_diverged_failed(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve", n_complete=29, n_failed=1)
    reason = _reject_reason(bundle, 0, artifact)
    assert "n_trials_diverged" in reason


def test_reject_diverged_pruned(bundle: Path) -> None:
    # diverged := failed + pruned; a pruned trial is diverged even though the
    # plan text's looser n_trials_failed <= 5 would have tolerated it.
    artifact = make_artifact("lstm", "volve", n_complete=29, n_pruned=1)
    reason = _reject_reason(bundle, 0, artifact)
    assert "n_trials_diverged" in reason


def test_reject_low_distinct(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve", distinct=18)
    reason = _reject_reason(bundle, 0, artifact)
    assert "n_trials_distinct" in reason


def test_reject_nonfinite_best_value(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve")
    artifact["hpo"]["best_value"] = float("nan")
    cell = _cell(bundle, 0)
    path = _resolve(bundle, cell["canonical_artifact_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, allow_nan=True))
    make_study_db(
        _resolve(bundle, cell["expected_study_db_path"]),
        cell["study_name"].replace("<campaign-id>", CAMPAIGN_ID),
        n_complete=30)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "0").returncode == 0
    result = verdict(bundle, 0)
    assert result["status"] != "validated"
    assert "best_value" in result["reason"] or "unusable" in result["reason"]


def test_reject_missing_study_db(bundle: Path) -> None:
    place_cell(bundle, 0, db=False)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "0").returncode == 0
    result = verdict(bundle, 0)
    assert result["status"] != "validated"
    assert "study_db_missing" in result["reason"]


def test_reject_empty_study_db(bundle: Path) -> None:
    # The real 0-byte historical DB: sqlite opens it, integrity_check passes,
    # but it holds no studies table, so it must be rejected, not treated absent.
    assert EMPTY_DB.is_file() and EMPTY_DB.stat().st_size == 0
    cell = _cell(bundle, 0)
    db_path = _resolve(bundle, cell["expected_study_db_path"])
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_bytes(EMPTY_DB.read_bytes())
    place_cell(bundle, 0, db=False)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "0").returncode == 0
    result = verdict(bundle, 0)
    assert result["status"] != "validated"
    assert "study_db" in result["reason"]


def test_reject_wrong_study_name(bundle: Path) -> None:
    cell = _cell(bundle, 0)
    db_path = _resolve(bundle, cell["expected_study_db_path"])
    make_study_db(db_path, "some_other_study", n_complete=30)
    place_cell(bundle, 0, db=False)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "0").returncode == 0
    result = verdict(bundle, 0)
    assert result["status"] != "validated"
    assert "study_db_name_mismatch" in result["reason"]


def test_reject_forbidden_scheduler(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve")
    artifact["hpo"]["best_params"]["scheduler"] = "reduce_on_plateau"
    artifact["hpo"]["trials"][0]["params"]["scheduler"] = "reduce_on_plateau"
    reason = _reject_reason(bundle, 0, artifact)
    assert "scheduler" in reason or "stale" in reason or "choices" in reason


def test_reject_search_space_sha_mismatch(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve")
    artifact["hpo"]["search_space"]["dropout"]["high"] = 0.9
    artifact["hpo"]["search_space_sha256"] = tools._canonical_sha256(
        artifact["hpo"]["search_space"])
    reason = _reject_reason(bundle, 0, artifact)
    assert "search_space_sha256" in reason


def test_reject_split_metadata(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve")
    artifact["split_metadata"]["input_window"] = 30
    reason = _reject_reason(bundle, 0, artifact)
    assert "split_metadata" in reason


def test_reject_requested_chunk_value(bundle: Path) -> None:
    # An intermediate-chunk-shaped request (12) is neither the science target
    # nor the finalize form.
    artifact = make_artifact("lstm", "volve", requested=12, existing_before=18)
    reason = _reject_reason(bundle, 0, artifact)
    assert "n_trials_requested" in reason


# ------------------------------------------------------------- multi-chunk


def test_validate_multi_chunk_finalize(bundle: Path) -> None:
    """Three chunk artifacts plus a finalize: the canonical deliverable is the
    finalize artifact and must pass validation."""
    _cell(bundle, 0)
    chunks = [(12, 0), (12, 12), (6, 24)]
    for chunk_no, (requested, existing) in enumerate(chunks, start=1):
        chunk_artifact = make_artifact(
            "lstm", "volve", n_complete=existing + requested,
            requested=requested, existing_before=existing,
            imputer_calls=requested * 3,
            imputer_cumulative=(existing + requested) * 3,
            final_eval=False)
        chunk_artifact["validation_status"] = "incomplete"
        chunk_artifact["claim_grade"] = False
        chunk_artifact["test_metrics"] = {}
        chunk_artifact["cv_aggregate"] = {}
        # Keep the legacy campaign-path diagnostic fixture's conversion protocol.
        suffix = ("volve/%s/A1_missing_robust/all_period/lstm_h7.json"  # noqa: UP031
                  % CAMPAIGN_ID)
        # The fixture preserves historical chunk-path integer coercion and padding.
        save_json(bundle / "results" / "cell-00" / ("chunk-%02d" % chunk_no)  # noqa: UP031
                  / suffix, chunk_artifact)
    finalize = make_artifact("lstm", "volve", requested=0, existing_before=30,
                             imputer_calls=0, imputer_cumulative=270)
    place_cell(bundle, 0, finalize)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "0").returncode == 0
    assert verdict(bundle, 0)["status"] == "validated"


# ------------------------------------------------------------------ preflight


def test_validate_preflight_mode(bundle: Path) -> None:
    # The pre-flight target is campaign.json preflight.n_trials (3), so the
    # canonical pre-flight artifact is the finalize form over 3 attempted
    # trials: requested=0, existing_before==total==3.
    cell = _cell(bundle, 0)
    artifact = make_artifact("lstm", "volve", n_complete=3, requested=0,
                             existing_before=3, imputer_calls=0,
                             imputer_cumulative=9)
    save_json(_resolve(bundle, cell["preflight_artifact_path"]), artifact)
    study = cell["study_name"].replace("<campaign-id>", CAMPAIGN_ID)
    make_study_db(_resolve(bundle, cell["preflight_study_db_path"]), study,
                  n_complete=3)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "0",
                   "--preflight").returncode == 0
    assert verdict(bundle, 0, preflight=True)["status"] == "validated"


def test_validate_preflight_target_is_campaign_sourced(bundle: Path) -> None:
    # D7: the pre-flight target comes from campaign.json preflight.n_trials,
    # not a hardcoded 2. A 3-trial finalize artifact validates; editing the
    # campaign to 4 makes the same artifact reject on the trial count.
    cell = _cell(bundle, 0)
    artifact = make_artifact("lstm", "volve", n_complete=3, requested=0,
                             existing_before=3, imputer_calls=0,
                             imputer_cumulative=9)
    save_json(_resolve(bundle, cell["preflight_artifact_path"]), artifact)
    study = cell["study_name"].replace("<campaign-id>", CAMPAIGN_ID)
    make_study_db(_resolve(bundle, cell["preflight_study_db_path"]), study,
                  n_complete=3)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "0",
                   "--preflight").returncode == 0
    result = verdict(bundle, 0, preflight=True)
    assert result["status"] == "validated", result["reason"]
    assert result["details"]["n_trials_target"] == 3
    campaign = load_json(bundle / "campaign.json")
    campaign["preflight"]["n_trials"] = 4
    save_json(bundle / "campaign.json", campaign)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "0",
                   "--preflight").returncode == 0
    result = verdict(bundle, 0, preflight=True)
    assert result["status"] != "validated"
    assert "n_trials_total:3!=4" in result["reason"]


# ------------------------------------------------------- D6 evaluated floor


def test_reject_finalize_over_stale_running(bundle: Path) -> None:
    # D6: 24 COMPLETE + 6 stale RUNNING satisfies attempted := n_trials_total
    # (30) and even the distinct-vector bar (25), but must NOT validate - the
    # evaluated floor (25) is unmet. The cell planner blocks the same study.
    artifact = make_artifact("lstm", "volve", n_complete=24, n_running=6,
                             requested=0, existing_before=30, distinct=25)
    for trial in artifact["hpo"]["trials"][24:]:
        trial["params"]["lr"] = 0.002 + trial["number"] * 0.00001
    place_cell(bundle, 0, artifact, n_complete=24, n_running=6)
    result = run_cli("validate", "--evid", str(bundle), "--cell", "0")
    assert result.returncode == 0, result.stderr
    report = verdict(bundle, 0)
    assert report["status"] == "failed_execution"
    assert report["reason"] == "evaluated_trials:24<25"
    assert report["details"]["n_trials_evaluated"] == 24


def test_reject_finalize_with_zero_complete(bundle: Path) -> None:
    # 30 PRUNED + 0 COMPLETE: evaluated meets the floor but best_trial needs
    # at least one genuinely COMPLETE trial.
    artifact = make_artifact("lstm", "volve", n_complete=0, n_pruned=30,
                             requested=0, existing_before=30,
                             best_value=0.5)
    artifact["hpo"]["best_params"] = _params_for("lstm", 1e-5)
    place_cell(bundle, 0, artifact, n_complete=0, n_pruned=30)
    result = run_cli("validate", "--evid", str(bundle), "--cell", "0")
    assert result.returncode == 0, result.stderr
    report = verdict(bundle, 0)
    assert report["status"] == "failed_execution"
    assert report["reason"] == "complete_trials:0<1"


def test_validate_preflight_finalize_requires_two_evaluated(bundle: Path) -> None:
    # The R8 defect case: a pre-flight study with 1 COMPLETE + 2 stale RUNNING
    # reaches attempted=3 but must not validate a finalize over one trial.
    cell = _cell(bundle, 0)
    artifact = make_artifact("lstm", "volve", n_complete=1, n_running=2,
                             requested=0, existing_before=3, imputer_calls=0,
                             imputer_cumulative=9)
    save_json(_resolve(bundle, cell["preflight_artifact_path"]), artifact)
    study = cell["study_name"].replace("<campaign-id>", CAMPAIGN_ID)
    make_study_db(_resolve(bundle, cell["preflight_study_db_path"]), study,
                  n_complete=1, n_running=2)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "0",
                   "--preflight").returncode == 0
    result = verdict(bundle, 0, preflight=True)
    assert result["status"] == "failed_execution"
    assert result["reason"] == "evaluated_trials:1<2"


# ------------------------------------------------------- D9 derived ceiling


def test_failed_indices_sees_beyond_the_old_chunk_12(bundle: Path) -> None:
    # D9: the derived science ceiling is 39, so a chunk-20 receipt is inside
    # the scan range; under MAX_CHUNK=12 the command refused the query.
    save_json(bundle / "receipts" / "cell-00.chunk-20.attempt-1.json",
              {"disposition": "chunk_exhausted"})
    result = run_cli("failed-indices", "--evid", str(bundle), "--stage", "s1",
                     "--chunk", "20")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["resubmit"] == [0]


# ------------------------------------------------------------------------ go


def _staging_receipt(bundle_path: Path) -> None:
    save_json(bundle_path / "staging-receipt.json", {
        "schema": "fhpo-staging-v1", "optuna_dir_writable": True,
        "commit": load_json(bundle_path / "campaign.json")["compute_source"]["commit"],
        "sif_sha256": tools.SIF_SHA256, "root": str(bundle_path),
        "utc": "2026-09-16T00:00:00Z"})


def _set_halt_on_exceed(bundle_path: Path, value) -> None:
    """Rewrite the fixture campaign's budget.halt_on_exceed (None deletes it)."""
    campaign = load_json(bundle_path / "campaign.json")
    if value is None:
        campaign["budget"].pop("halt_on_exceed", None)
    else:
        campaign["budget"]["halt_on_exceed"] = value
    save_json(bundle_path / "campaign.json", campaign)


def _preflight_validated(bundle_path: Path) -> None:
    # The stage-1 gate requires a validated pre-flight for every cell the
    # pre-flight stage covers; s0 covers cells 1-3 (cell 0 is not
    # preflighted, cells 4-7 are excluded).
    for index in (1, 2, 3):
        save_json(
            bundle_path / "receipts" / "preflight"
            # Preserve the established validated receipt filename conversion.
            / ("cell-%02d.validated.json" % index),  # noqa: UP031
            {"schema": tools.VALIDATED_SCHEMA, "status": "validated"})


def _preflight_artifacts(bundle_path: Path, fit_s: float) -> None:
    # The pre-flight target is campaign.json preflight.n_trials (3): the
    # canonical artifact is the finalize form over 3 attempted trials.
    for index in (1, 2, 3):
        cell = _cell(bundle_path, index)
        artifact = make_artifact(
            cell["model"], cell["dataset"], n_complete=3, requested=0,
            existing_before=3, imputer_calls=0, imputer_cumulative=9,
            timing={"setup_s": 10.0, "dataset_build_s": 20.0,
                    "trial_fit_s": [fit_s, fit_s], "final_eval_s": 300.0,
                    "total_s": 600.0})
        save_json(_resolve(bundle_path, cell["preflight_artifact_path"]),
                  artifact)


def test_go_stage1_budget_ok(bundle: Path) -> None:
    _staging_receipt(bundle)
    _preflight_validated(bundle)
    _preflight_artifacts(bundle, fit_s=100.0)
    result = run_cli("go", "--evid", str(bundle), "--stage", "1")
    assert result.returncode == 0, result.stderr
    gate = load_json(bundle / "GO-stage-1.json")
    assert gate["decision"] == "GO" and gate["reason"] == "BUDGET_OK"
    assert gate["gate_hours"] == 170


def test_go_stage1_budget_exceeded(bundle: Path) -> None:
    _staging_receipt(bundle)
    _preflight_validated(bundle)
    _set_halt_on_exceed(bundle, True)
    # 8 cells x (p90 fit 9000s x 30 trials x 3 folds) >> 170 h.
    _preflight_artifacts(bundle, fit_s=9000.0)
    result = run_cli("go", "--evid", str(bundle), "--stage", "1")
    assert result.returncode == 4
    gate = load_json(bundle / "NO_GO-stage-1.json")
    assert gate["decision"] == "NO_GO" and gate["reason"] == "BUDGET_EXCEEDED"
    assert gate["overrun"] is None
    assert gate["projected_hours_p90"] + gate["consumed_hours"] \
        + gate["retry_reserve_hours"] > 170


def test_go_stage1_budget_overrun_authorized(bundle: Path) -> None:
    """halt_on_exceed=false (the bound campaign's value) records an authorized
    overrun as GO instead of halting."""
    _staging_receipt(bundle)
    _preflight_validated(bundle)
    _preflight_artifacts(bundle, fit_s=9000.0)
    result = run_cli("go", "--evid", str(bundle), "--stage", "1")
    assert result.returncode == 0, result.stderr
    gate = load_json(bundle / "GO-stage-1.json")
    assert gate["decision"] == "GO" and gate["reason"] == "BUDGET_OVERRUN_AUTHORIZED"
    overrun = gate["overrun"]
    assert overrun["gate_hours"] == 170
    assert overrun["projected_hours_p90"] == gate["projected_hours_p90"]
    assert overrun["total_hours_with_reserve"] > 170
    assert "2026-09-16" in overrun["authorization"]
    assert "2026-09-16" in overrun["statement"]
    # Keep the existing numeric rounding/conversion oracle for the budget statement.
    assert "%.3f" % overrun["projected_hours_p90"] in overrun["statement"]  # noqa: UP031
    assert "170" in overrun["statement"]
    assert "OVERRUN" in result.stdout
    assert not (bundle / "NO_GO-stage-1.json").exists()


def test_go_stage1_budget_overrun_absent_flag_halts(bundle: Path) -> None:
    """Without halt_on_exceed the gate keeps the old halt behavior."""
    _staging_receipt(bundle)
    _preflight_validated(bundle)
    _set_halt_on_exceed(bundle, None)
    _preflight_artifacts(bundle, fit_s=9000.0)
    result = run_cli("go", "--evid", str(bundle), "--stage", "1")
    assert result.returncode == 4
    gate = load_json(bundle / "NO_GO-stage-1.json")
    assert gate["decision"] == "NO_GO" and gate["reason"] == "BUDGET_EXCEEDED"
    assert gate["overrun"] is None


def test_go_stage1_halt_on_exceed_must_be_boolean(bundle: Path) -> None:
    _set_halt_on_exceed(bundle, "false")
    result = run_cli("go", "--evid", str(bundle), "--stage", "1")
    assert result.returncode == tools.EXIT_INPUTS
    assert "campaign.budget.halt_on_exceed" in result.stderr


def test_go_stage1_preflight_not_validated(bundle: Path) -> None:
    _staging_receipt(bundle)
    _preflight_artifacts(bundle, fit_s=100.0)
    result = run_cli("go", "--evid", str(bundle), "--stage", "1")
    assert result.returncode == 4
    gate = load_json(bundle / "NO_GO-stage-1.json")
    assert gate["reason"] == "PREFLIGHT_NOT_VALIDATED"


def test_go_stage1_preflight_scope_is_s0_cells(bundle: Path) -> None:
    # The pre-flight requirement covers exactly s0's cells (1-3): a validated
    # marker for cell 0 is not required, and one for an excluded cell is
    # irrelevant. Missing cell 3 still blocks the gate.
    _staging_receipt(bundle)
    _preflight_validated(bundle)
    _preflight_artifacts(bundle, fit_s=100.0)
    (bundle / "receipts" / "preflight" / "cell-03.validated.json").unlink()
    result = run_cli("go", "--evid", str(bundle), "--stage", "1")
    assert result.returncode == 4
    gate = load_json(bundle / "NO_GO-stage-1.json")
    assert gate["reason"] == "PREFLIGHT_NOT_VALIDATED"
    assert gate["pending_cells"] == [3]


def test_go_stage1_excluded_cells_and_refusals_not_projected(bundle: Path) -> None:
    # Cells 4-7 are excluded and cell 0 is a declared expected refusal: none
    # of them can produce timing evidence, so the projection must not demand
    # it. With cells 1-3 measured, the gate reaches the budget decision.
    _staging_receipt(bundle)
    _preflight_validated(bundle)
    _preflight_artifacts(bundle, fit_s=100.0)
    result = run_cli("go", "--evid", str(bundle), "--stage", "1")
    assert result.returncode == 0, result.stderr
    gate = load_json(bundle / "GO-stage-1.json")
    assert gate["decision"] == "GO" and gate["reason"] == "BUDGET_OK"
    assert sorted(gate["per_cell"]) == ["01", "02", "03"]
    assert gate["science_scope_cells"] == [0, 1, 2, 3]
    assert gate["expected_refusals"] == [0]


def test_go_stage1_expected_refusal_still_needs_preflight_scope(bundle: Path) -> None:
    # Cell 0 is exempt from the projection but not from the stage array: a
    # missing cell-1 preflight still blocks the gate even though cell 0 has
    # no timing evidence at all.
    _staging_receipt(bundle)
    _preflight_artifacts(bundle, fit_s=100.0)
    for index in (2, 3):
        save_json(
            bundle / "receipts" / "preflight"
            # This receipt fixture retains the same percent filename coercion.
            / ("cell-%02d.validated.json" % index),  # noqa: UP031
            {"schema": tools.VALIDATED_SCHEMA, "status": "validated"})
    result = run_cli("go", "--evid", str(bundle), "--stage", "1")
    assert result.returncode == 4
    gate = load_json(bundle / "NO_GO-stage-1.json")
    assert gate["reason"] == "PREFLIGHT_NOT_VALIDATED"
    assert gate["pending_cells"] == [1]


def test_go_unknown_stage_refuses(bundle: Path) -> None:
    # The volve-only campaign has no s2/s3: the gate refuses them instead of
    # emitting a meaningless verdict.
    _staging_receipt(bundle)
    result = run_cli("go", "--evid", str(bundle), "--stage", "2")
    assert result.returncode == 2
    assert "UNKNOWN_STAGE" in result.stderr
    assert not (bundle / "GO-stage-2.json").exists()
    assert not (bundle / "NO_GO-stage-2.json").exists()


def test_go_stage0_staging_verified(bundle: Path) -> None:
    _staging_receipt(bundle)
    result = run_cli("go", "--evid", str(bundle), "--stage", "0")
    assert result.returncode == 0, result.stderr
    gate = load_json(bundle / "GO-stage-0.json")
    assert gate["reason"] == "STAGING_VERIFIED"


def test_go_stage0_no_staging(bundle: Path) -> None:
    result = run_cli("go", "--evid", str(bundle), "--stage", "0")
    assert result.returncode == 4
    assert load_json(bundle / "NO_GO-stage-0.json")["reason"] == "STAGING_NOT_VERIFIED"


def test_go_supersedes_stale_go(bundle: Path) -> None:
    _staging_receipt(bundle)
    _preflight_validated(bundle)
    _set_halt_on_exceed(bundle, True)
    _preflight_artifacts(bundle, fit_s=100.0)
    assert run_cli("go", "--evid", str(bundle), "--stage", "1").returncode == 0
    _preflight_artifacts(bundle, fit_s=9000.0)
    assert run_cli("go", "--evid", str(bundle), "--stage", "1").returncode == 4
    assert not (bundle / "GO-stage-1.json").exists()
    assert (bundle / "superseded-GO-stage-1.json").exists()
    assert (bundle / "NO_GO-stage-1.json").exists()


# ---------------------------------------------------------------------- close


def test_close_not_closed_unvalidated(bundle: Path) -> None:
    place_all(bundle)
    assert run_cli("validate", "--evid", str(bundle)).returncode == 0
    # Reject one cell by mutating its artifact.
    cell = _cell(bundle, 7)
    artifact = make_artifact("patchtst", "ganymede", n_complete=29)
    save_json(_resolve(bundle, cell["canonical_artifact_path"]), artifact)
    assert run_cli("validate", "--evid", str(bundle), "--cell", "7").returncode == 0
    assert run_cli("close", "--evid", str(bundle)).returncode == 0
    result = load_json(bundle / "classification.json")
    assert result["classification"] == "NOT_CLOSED"
    assert result["validated"] == 7 and result["missing_cells"] == [7]


def test_close_closed(bundle: Path) -> None:
    place_all(bundle)
    assert run_cli("validate", "--evid", str(bundle)).returncode == 0
    assert run_cli("close", "--evid", str(bundle)).returncode == 0
    result = load_json(bundle / "classification.json")
    assert result["classification"] == "CLOSED"
    assert result["validated"] == 8 and result["missing_cells"] == []


def test_close_stop_reason_persists(bundle: Path) -> None:
    place_all(bundle)
    assert run_cli("close", "--evid", str(bundle), "--stop-reason",
                   "BUDGET_EXCEEDED", "--stopping-todo", "22").returncode == 0
    first = load_json(bundle / "classification.json")
    assert first["classification"] == "NOT_CLOSED"
    assert first["stop_reason"] == "BUDGET_EXCEEDED"
    # A later close without a stop must not erase the recorded stop.
    assert run_cli("close", "--evid", str(bundle)).returncode == 0
    second = load_json(bundle / "classification.json")
    assert second["stop_reason"] == "BUDGET_EXCEEDED"
    assert second["classification"] == "NOT_CLOSED"
    assert (bundle / "closure-blockers.json").exists()


def test_close_resolve_stop(bundle: Path) -> None:
    place_all(bundle)
    assert run_cli("validate", "--evid", str(bundle)).returncode == 0
    assert run_cli("close", "--evid", str(bundle), "--stop-reason",
                   "GATE_NO_GO", "--stopping-todo", "24").returncode == 0
    assert run_cli("close", "--evid", str(bundle),
                   "--resolve-stop").returncode == 0
    result = load_json(bundle / "classification.json")
    assert result["classification"] == "CLOSED"
    resolution = load_json(bundle / "closure-resolution.json")
    assert resolution["prior_stop_reason"] == "GATE_NO_GO"


# ----------------------------------------------------------------- accounting


def test_accounting_and_consumed(bundle: Path) -> None:
    sacct = "\n".join(
        # Preserve the accounting fixture's original integer field conversions.
        "100%d|600001_%d|fhpo-x-s1-chunk-01|COMPLETED|0:0|%d|2026-09-16T00:00:00|"  # noqa: UP031
        "2026-09-16T01:00:00|node|1G|cpu=8,gres/gpu=1" % (i, i, 3600)
        for i in range(4))
    (bundle / "accounting").mkdir()
    (bundle / "accounting" / "s1-chunk-01.sacct.txt").write_text(sacct)
    assert run_cli("accounting", "--evid", str(bundle), "--stage", "s1",
                   "--chunk", "1").returncode == 0
    rows = load_json(bundle / "accounting" / "s1-chunk-01.json")
    assert len(rows) == 4
    consumed, _hashes = tools.consumed_hours(tools.load_bundle(bundle))
    assert math.isclose(consumed, 4.0)


def test_failed_indices(bundle: Path) -> None:
    receipts = bundle / "receipts"
    save_json(receipts / "cell-00.chunk-01.attempt-1.json",
              {"disposition": "killed_walltime"})
    save_json(receipts / "cell-01.chunk-01.attempt-1.json",
              {"disposition": "chunk_exhausted"})
    save_json(receipts / "cell-02.chunk-01.attempt-1.json",
              {"disposition": "artifact_ready"})
    result = run_cli("failed-indices", "--evid", str(bundle), "--stage", "s1",
                     "--chunk", "1")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["retry"] == [0]
    assert report["resubmit"] == [1]
    assert report["terminal"] == [2]
    assert report["missing"] == [3]


# ------------------------------------------------------------- real artifacts


def test_oracle_rejects_historical_prefix_artifact(bundle: Path) -> None:
    """The pre-fix volve artifact records n_trials: 3 and a stale best_params
    shape; the oracle must reject it for a trial-count reason."""
    historical = ROOT / "results/pre_fix/hpo/volve/lstm_h7.json"
    assert historical.is_file()
    result = run_cli("validate", "--evid", str(bundle), "--cell", "0",
                     "--artifact", str(historical))
    assert result.returncode == 0
    result_verdict = verdict(bundle, 0)
    assert result_verdict["status"] != "validated"
    assert result_verdict["reason"] is not None


# ----------------------------------------------------- follow-up remediation


@pytest.mark.parametrize(
    "n_complete,n_pruned,n_failed,n_running,accepted",
    [(24, 5, 0, 1, True), (29, 1, 0, 0, True),
     (25, 0, 5, 0, True), (29, 0, 1, 0, True), (24, 0, 6, 0, False)],
)
def test_validate_campaign_trial_states(
    bundle: Path, n_complete: int, n_pruned: int, n_failed: int,
    n_running: int, accepted: bool,
) -> None:
    artifact = make_artifact("lstm", "volve", n_complete=n_complete,
                             n_pruned=n_pruned, n_failed=n_failed,
                             n_running=n_running)
    # Pruned/running/failed attempts also sample parameter vectors. Preserve
    # the separate >=25-distinct-configurations check for the 24C cases.
    for trial in artifact["hpo"]["trials"][n_complete:]:
        trial["params"]["lr"] = 0.002 + trial["number"] * 0.00001
    place_cell(bundle, 0, artifact, n_complete=n_complete, n_pruned=n_pruned,
               n_failed=n_failed, n_running=n_running)
    result = run_cli("validate", "--evid", str(bundle), "--cell", "0")
    assert result.returncode == 0, result.stderr
    report = verdict(bundle, 0)
    assert report["status"] == ("validated" if accepted else "failed_execution"), report
    assert report["details"]["n_trials_target"] == 30
    assert report["details"]["n_trials_failed"] == n_failed
    assert report["details"]["n_trials_pruned"] == n_pruned
    if accepted:
        assert report["reason"] is None
        assert report["details"]["n_trials_distinct"] >= 25
    else:
        assert report["reason"] == "failed_trials:n_trials_failed:6>5"


def test_validate_pruning_without_optional_db(bundle: Path) -> None:
    artifact = make_artifact("lstm", "volve", n_complete=29, n_pruned=1)
    path = save_json(bundle / "standalone.json", artifact)
    result = run_cli("validate", "--evid", str(bundle), "--cell", "0",
                     "--artifact", str(path))
    assert result.returncode == 0, result.stderr
    assert verdict(bundle, 0)["status"] == "validated"


@pytest.mark.parametrize("artifact_target", [None, 7])
def test_validate_target_authority_is_campaign(bundle: Path, artifact_target) -> None:
    artifact = make_artifact("lstm", "volve")
    assert "n_trials_target" not in artifact["hpo"]
    if artifact_target is not None:
        artifact["hpo"]["n_trials_target"] = artifact_target
    place_cell(bundle, 0, artifact)
    result = run_cli("validate", "--evid", str(bundle), "--cell", "0")
    assert result.returncode == 0, result.stderr
    report = verdict(bundle, 0)
    assert report["status"] == "validated", report
    assert report["details"]["n_trials_target"] == load_json(
        bundle / "campaign.json")["science"]["n_trials"] == 30
    assert report["details"]["n_trials_requested"] == 0


@pytest.mark.parametrize("campaign_target", [None, 29])
def test_validate_requires_campaign_target(bundle: Path, campaign_target) -> None:
    artifact = make_artifact("lstm", "volve")
    artifact["hpo"]["n_trials_target"] = 30
    place_cell(bundle, 0, artifact)
    campaign = load_json(bundle / "campaign.json")
    if campaign_target is None:
        del campaign["science"]["n_trials"]
    else:
        campaign["science"]["n_trials"] = campaign_target
    save_json(bundle / "campaign.json", campaign)
    result = run_cli("validate", "--evid", str(bundle), "--cell", "0")
    assert result.returncode == tools.EXIT_INPUTS
    assert "campaign.science.n_trials" in result.stderr
    assert not (bundle / "receipts/cell-00.validated.json").exists()


def test_close_pre_campaign_stop_only(tmp_path: Path) -> None:
    evid = tmp_path / "tier-a"
    save_json(evid / "fixture-state.json", {
        "stop_reason": "REPAIR_FAILED", "stopping_todo": 3,
    })
    result = run_cli("close", "--evid", str(evid), "--stop-reason",
                     "REPAIR_FAILED", "--stopping-todo", "3")
    assert result.returncode == 0, result.stderr
    stop = load_json(evid / "pre-campaign/STOP.json")
    assert stop["tier"] == "A" and stop["campaign"] is None
    assert stop["stop_code"] == stop["stop_reason"] == "REPAIR_FAILED"
    assert stop["stopping_todo"] == 3
    assert stop["produced"] == ["fixture-state.json", "pre-campaign/STOP.json"]
    assert {"campaign.json", "classification.json", "matrix.csv"} <= set(
        stop["not_produced"])
    assert stop["campaign_bundle_created"] is False
    assert sorted(str(p.relative_to(evid)) for p in evid.rglob("*") if p.is_file()) == [
        "fixture-state.json", "pre-campaign/STOP.json"]


@pytest.mark.parametrize("flags", [
    [], ["--stop-reason", "REPAIR_FAILED"], ["--stopping-todo", "3"],
    ["--stop-reason", "REPAIR_FAILED", "--stopping-todo", "3", "--resolve-stop"],
])
def test_close_pre_campaign_requires_explicit_stop(tmp_path: Path, flags) -> None:
    result = run_cli("close", "--evid", str(tmp_path), *flags)
    assert result.returncode == tools.EXIT_EVIDENCE
    assert not list(tmp_path.iterdir())


def test_close_malformed_campaign_is_not_tier_a(tmp_path: Path) -> None:
    save_json(tmp_path / "campaign.json", {})
    result = run_cli("close", "--evid", str(tmp_path), "--stop-reason",
                     "REPAIR_FAILED", "--stopping-todo", "3")
    assert result.returncode == tools.EXIT_INPUTS
    assert not (tmp_path / "pre-campaign/STOP.json").exists()


def test_close_budget_stop_after_validated_preflight_zero_science(bundle: Path) -> None:
    _preflight_artifacts(bundle, fit_s=9000.0)
    # s0 covers cells 1-3: only they can produce validated pre-flights.
    for index in (1, 2, 3):
        cell = _cell(bundle, index)
        make_study_db(_resolve(bundle, cell["preflight_study_db_path"]),
                      cell["study_name"].replace("<campaign-id>", CAMPAIGN_ID),
                      n_complete=3)
    preflight = run_cli("validate", "--evid", str(bundle), "--preflight")
    assert preflight.returncode == 0, preflight.stderr
    for index in (1, 2, 3):
        assert verdict(bundle, index, preflight=True)["status"] == "validated"
        assert not _resolve(bundle, _cell(bundle, index)["canonical_artifact_path"]).exists()
    science = run_cli("validate", "--evid", str(bundle))
    assert science.returncode == 0, science.stderr
    result = run_cli("close", "--evid", str(bundle), "--stop-reason",
                     "BUDGET_EXCEEDED", "--stopping-todo", "22")
    assert result.returncode == 0, result.stderr
    classification = load_json(bundle / "classification.json")
    assert classification["classification"] == "NOT_CLOSED"
    assert classification["stop_reason"] == "BUDGET_EXCEEDED"
    assert classification["stopping_todo"] == 22
    assert classification["validated"] == 0
    assert classification["missing_cells"] == list(range(8))
    assert not (bundle / "pre-campaign/STOP.json").exists()
