from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict

import pytest

from offshore_dl.analysis.fkmad_a3_decision import decide
from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, is_json_object
from tests.fkmad_canonical_fixtures import (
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


def _write_json(
    path: Path,
    payload: HpoPayload | JsonObject,
) -> Path:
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
    f1_weighted: float = 0.967,
    normal_as_hydrate: int = 390,
) -> JsonObject:
    test_metrics: JsonObject = {
        "accuracy": 0.965,
        **valid_auc_pr_metric(auc),
        "class_labels": [label for label in range(10)],
        "confusion_matrix": _confusion(normal_as_hydrate),
        "edr": 0.96,
        "f1_macro": f1,
        "f1_weighted": f1_weighted,
    }
    return canonical_hpo_result(
        "f1_macro",
        trial_values=(0.960, 0.964),
        final_cv_values=(0.933, 0.957),
        best_params={
            "branch_mode": "single",
            "d_model": 256,
            "input_norm_mode": "gated",
        },
        test_metrics=test_metrics,
        n_train=80,
        n_test=20,
    )


def _hpo_payload(
    *,
    f1: float,
    auc: float = 0.956,
    f1_weighted: float = 0.967,
    normal_as_hydrate: int = 390,
) -> HpoPayload:
    payload = _canonical_hpo_payload(
        f1=f1,
        auc=auc,
        f1_weighted=f1_weighted,
        normal_as_hydrate=normal_as_hydrate,
    )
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
    f1_weighted: float = 0.967,
    normal_as_hydrate: int = 390,
) -> JsonObject:
    payload = _canonical_hpo_payload(
        f1=f1,
        auc=auc,
        f1_weighted=f1_weighted,
        normal_as_hydrate=normal_as_hydrate,
    )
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
    hpo = payload["hpo"]
    assert is_json_object(hpo)
    _ = hpo.pop("trials", None)
    hpo["n_trials"] = 30
    return payload


def run_cli(tmp_path: Path, *, mode: str, source: Path) -> dict[str, Any]:
    output = tmp_path / f"{mode}.json"
    a0_status = write_a0_status(tmp_path / "a0-status.json")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "offshore_dl.analysis.fkmad_a3_decision",
            "--mode",
            mode,
            "--source-result",
            str(source),
            "--a0-final-status",
            str(a0_status),
            "--output",
            str(output),
            "--write-report",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": "src"},
        check=True,
    )
    report = output.with_suffix(".md")
    assert report.exists()
    return json.loads(output.read_text())
def test_a2_smoke_result_rejects_after_smoke_against_a0(tmp_path: Path) -> None:
    source = _write_json(
        tmp_path / "a2-smoke.json",
        _hpo_payload(
            f1=0.82,
            auc=0.83,
            f1_weighted=0.8130707253961023,
            normal_as_hydrate=396,
        ),
    )
    result = decide(
        mode="smoke-rejection",
        source_result=source,
        a0_final_status=write_a0_status(tmp_path / "a0-status.json"),
    )

    assert result["decision"] == "reject_after_smoke"
    assert "smoke_f1_below_a0_confirmatory_mean" in result["failed_thresholds"]
    assert "smoke_auc_pr_below_a0_confirmatory_mean" in result["failed_thresholds"]
    assert result["metrics"]["f1_weighted"] == pytest.approx(0.8130707253961023)
    assert result["normal_hydrate_errors"]["bidirectional_errors"] == 396


def test_smoke_disaster_rejects_without_full_hpo_qualification(tmp_path: Path) -> None:
    source = _write_json(tmp_path / "smoke.json", _hpo_payload(f1=0.82, auc=0.83))

    result = run_cli(tmp_path, mode="smoke-rejection", source=source)

    assert result["decision"] == "reject_after_smoke"
    assert "smoke_f1_below_full_hpo_floor" in result["failed_thresholds"]
    assert "smoke_auc_pr_below_full_hpo_floor" in result["failed_thresholds"]
    assert result["full_hpo_submitted"] is False


def test_smoke_missing_auc_reports_missing_evidence(tmp_path: Path) -> None:
    payload = _hpo_payload(f1=0.955)
    del payload["test_metrics"]["auc_pr"]
    source = _write_json(tmp_path / "smoke.json", payload)

    result = run_cli(tmp_path, mode="smoke-rejection", source=source)

    assert result["decision"] == "reject_after_smoke"
    assert "missing_required_auc_pr" in result["failed_thresholds"]


def test_smoke_can_qualify_for_full_hpo_without_promoting(tmp_path: Path) -> None:
    source = _write_json(tmp_path / "smoke.json", _hpo_payload(f1=0.955, auc=0.955))

    result = run_cli(tmp_path, mode="smoke-rejection", source=source)

    assert result["decision"] == "qualify_for_full_hpo"
    assert result["decision"] != "promote_candidate"
    assert result["failed_thresholds"] == []


def test_full_hpo_qualifies_for_confirmation_against_a0(tmp_path: Path) -> None:
    source = _write_json(tmp_path / "hpo.json", _hpo_payload(f1=0.962, auc=0.956))

    result = run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "qualify_for_confirmation"
    assert result["failed_thresholds"] == []
    assert result["thresholds"]["a0_promotion_floor_f1_macro"] == pytest.approx(
        A0_PROMOTION_FLOOR
    )


def test_full_hpo_rejects_legacy_metrics_before_thresholds(tmp_path: Path) -> None:
    source = _write_json(
        tmp_path / "legacy-hpo.json",
        _legacy_hpo_payload(f1=0.962, auc=0.956),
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


def test_missing_auc_and_normal_hydrate_evidence_blocks_promotion(
    tmp_path: Path,
) -> None:
    payload = _hpo_payload(f1=0.962)
    del payload["test_metrics"]["auc_pr"]
    del payload["test_metrics"]["confusion_matrix"]
    source = _write_json(tmp_path / "hpo.json", payload)

    result = run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "reject_after_hpo"
    assert "missing_required_auc_pr" in result["failed_thresholds"]
    assert "missing_required_normal_hydrate_errors" in result["failed_thresholds"]
