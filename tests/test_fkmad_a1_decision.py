from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict

import pytest

from offshore_dl.analysis.fkmad_a1_decision import decide, load_a0_status
from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, is_json_object
from tests.fkmad_canonical_fixtures import (
    A0_AUC_MEAN,
    A0_F1_MEAN,
    A0_F1_MEDIAN,
    A0_F1_STD,
    A0_PROMOTION_FLOOR,
    canonical_hpo_result,
    valid_auc_pr_metric,
    write_a0_status,
)

ROOT = Path(__file__).resolve().parents[1]


class HpoPayload(TypedDict):
    artifact_kind: str
    hpo_schema_version: int
    trial_metric_schema_version: int
    validation_status: str
    claim_grade: bool
    hpo: dict[str, Any]
    selection_metric: str
    test_metrics: dict[str, Any]
    cv_aggregate: dict[str, Any]
    split_metadata: JsonObject


class DecisionPayload(TypedDict, total=False):
    mode: str
    decision: str
    failed_thresholds: list[str]
    claim_boundary: dict[str, Any]
    thresholds: dict[str, Any]
    checks: dict[str, Any]


def _write_json(
    path: Path,
    payload: HpoPayload | JsonObject,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False))
    return path


def _confusion(normal_as_hydrate: int) -> list[JsonValue]:
    matrix: list[JsonValue] = []
    for label in range(10):
        row: list[JsonValue] = [0 for _ in range(10)]
        row[label] = 10
        matrix.append(row)
    normal_row = matrix[0]
    assert isinstance(normal_row, list)
    normal_row[8] = normal_as_hydrate
    return matrix


def _canonical_hpo_payload(
    *,
    f1: float,
    auc: float = 0.956,
    nh: int = 390,
) -> JsonObject:
    test_metrics: JsonObject = {
        "f1_macro": f1,
        **valid_auc_pr_metric(auc),
        "confusion_matrix": _confusion(nh),
        "class_labels": [label for label in range(10)],
    }
    return canonical_hpo_result(
        "f1_macro",
        trial_values=(0.960, 0.964),
        final_cv_values=(0.939, 0.965),
        best_params={"d_model": 256, "input_norm_mode": "gated"},
        test_metrics=test_metrics,
        n_train=80,
        n_test=20,
    )


def _hpo_payload(*, f1: float, auc: float = 0.956, nh: int = 390) -> HpoPayload:
    payload = _canonical_hpo_payload(f1=f1, auc=auc, nh=nh)
    hpo = payload["hpo"]
    test_metrics = payload["test_metrics"]
    cv_aggregate = payload["cv_aggregate"]
    split_metadata = payload["split_metadata"]
    assert is_json_object(hpo)
    assert is_json_object(test_metrics)
    assert is_json_object(cv_aggregate)
    assert is_json_object(split_metadata)
    return {
        "artifact_kind": "hpo_model_result",
        "hpo_schema_version": 2,
        "trial_metric_schema_version": 1,
        "validation_status": "complete",
        "claim_grade": True,
        "hpo": hpo,
        "selection_metric": "f1_macro",
        "test_metrics": test_metrics,
        "cv_aggregate": cv_aggregate,
        "split_metadata": split_metadata,
    }


def _legacy_hpo_payload(
    *,
    f1: float,
    auc: float = 0.956,
    nh: int = 390,
) -> JsonObject:
    payload = _canonical_hpo_payload(f1=f1, auc=auc, nh=nh)
    for field in (
        "artifact_kind",
        "hpo_schema_version",
        "trial_metric_schema_version",
        "validation_status",
        "claim_grade",
        "selection_metric",
        "split_metadata",
    ):
        _ = payload.pop(field, None)
    hpo_value = payload["hpo"]
    assert is_json_object(hpo_value)
    _ = hpo_value.pop("trials", None)
    hpo_value["n_trials"] = 30
    return payload


def run_cli(tmp_path: Path, *, mode: str, source: Path) -> DecisionPayload:
    output = tmp_path / "decision.json"
    a0_status = write_a0_status(tmp_path / "a0-status.json")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "offshore_dl.analysis.fkmad_a1_decision",
            "--mode",
            mode,
            "--source-result",
            str(source),
            "--a0-final-status",
            str(a0_status),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        env={"PYTHONPATH": "src"},
        check=True,
    )
    return json.loads(output.read_text())
def test_parses_canonical_a0_metric_families(tmp_path: Path) -> None:
    status = load_a0_status(write_a0_status(tmp_path / "a0-status.json"))

    assert status.f1_mean == pytest.approx(A0_F1_MEAN)
    assert status.f1_std == pytest.approx(A0_F1_STD)
    assert status.f1_median == pytest.approx(A0_F1_MEDIAN)
    assert status.auc_pr_mean == pytest.approx(A0_AUC_MEAN)
    assert status.normal_hydrate_mean == pytest.approx(415.2)
    assert status.normal_hydrate_median == pytest.approx(397.0)
    assert status.baseline_test_f1_macro == pytest.approx(0.9522824665859513)
    assert status.a1_min_mean_f1_macro == pytest.approx(A0_PROMOTION_FLOOR)


@pytest.mark.parametrize(
    ("payload", "log_text"),
    [
        (_hpo_payload(f1=0.955), None),
        (_hpo_payload(f1=0.970), "validator failed\nTraceback"),
    ],
)
def test_smoke_rejection_writes_reject_after_smoke(
    tmp_path: Path,
    payload: HpoPayload,
    log_text: str | None,
) -> None:
    source = _write_json(tmp_path / "smoke.json", payload)
    validator_log = None
    if log_text is not None:
        validator_log = tmp_path / "validator.log"
        validator_log.write_text(log_text)

    result = decide(
        mode="smoke-rejection",
        source_result=source,
        a0_final_status=write_a0_status(tmp_path / "a0-status.json"),
        validator_log=validator_log,
    )

    assert result["decision"] == "reject_after_smoke"
    assert result["mode"] == "smoke-rejection"
    assert result["claim_boundary"]["readme_dissertation_claims"] == "blocked"
    assert any(
        reason in result["failed_thresholds"]
        for reason in ["smoke_f1_below_a0_mean", "validator_failure_log_present"]
    )


def test_hpo_qualification_qualifies_without_promoting(tmp_path: Path) -> None:
    source = _write_json(
        tmp_path / "hpo.json", _hpo_payload(f1=0.962, auc=0.956, nh=390)
    )

    result = run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "qualify_for_confirmation"
    assert result["decision"] != "promote_candidate"
    assert result["failed_thresholds"] == []


def test_hpo_qualification_rejects_legacy_metrics_before_thresholds(
    tmp_path: Path,
) -> None:
    source = _write_json(
        tmp_path / "legacy-hpo.json",
        _legacy_hpo_payload(f1=0.962, auc=0.956, nh=390),
    )

    result = decide(
        mode="hpo-qualification",
        source_result=source,
        a0_final_status=write_a0_status(tmp_path / "a0-status.json"),
    )
    failed = result.get("failed_thresholds")

    assert result.get("decision") == "reject_after_hpo"
    assert isinstance(failed, list)
    assert "invalid_claim_grade_hpo:invalid_type:artifact_kind" in failed


def test_hpo_qualification_rejects_borderline_f1_with_failed_threshold_reason(
    tmp_path: Path,
) -> None:
    source = _write_json(
        tmp_path / "hpo.json", _hpo_payload(f1=0.9600, auc=0.956, nh=390)
    )

    result = run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "reject_after_hpo"
    assert "f1_macro_below_a1_confirmation_floor" in result["failed_thresholds"]
    assert result["thresholds"]["a1_min_mean_f1_macro"] == pytest.approx(
        A0_PROMOTION_FLOOR
    )


def test_hpo_qualification_rejects_when_normal_hydrate_evidence_is_absent(
    tmp_path: Path,
) -> None:
    payload = _hpo_payload(f1=0.9600, auc=0.956, nh=390)
    test_metrics = payload["test_metrics"]
    assert is_json_object(test_metrics)
    del test_metrics["confusion_matrix"]
    del test_metrics["class_labels"]
    source = _write_json(tmp_path / "hpo.json", payload)

    result = run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "reject_after_hpo"
    assert "missing_required_normal_hydrate_errors" in result["failed_thresholds"]


def test_hpo_qualification_rejects_a1_candidate_missing_input_norm_mode(
    tmp_path: Path,
) -> None:
    payload = _hpo_payload(f1=0.962, auc=0.956, nh=390)
    hpo = payload["hpo"]
    assert is_json_object(hpo)
    best_params = hpo["best_params"]
    assert is_json_object(best_params)
    del best_params["input_norm_mode"]
    trials = hpo["trials"]
    assert isinstance(trials, list)
    trial = trials[0]
    assert is_json_object(trial)
    trial_params = trial["params"]
    assert is_json_object(trial_params)
    del trial_params["input_norm_mode"]
    source = _write_json(tmp_path / "hpo.json", payload)

    result = run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "reject_after_hpo"
    assert "missing_a1_candidate_param" in result["failed_thresholds"]
