from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict

import pytest

from offshore_dl.analysis.fkmad_a3_decision import decide

ROOT = Path(__file__).resolve().parents[1]
A0_STATUS = ROOT / "reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.json"
A2_RESULT = (
    ROOT
    / "results/hpo/3w/fkmad-a2-dual-branch-smoke-strict-20260620T160127Z"
    / "a2_dual_branch_raw_plus_preprocessed/fkmad.json"
)


class HpoPayload(TypedDict):
    hpo: dict[str, Any]
    test_metrics: dict[str, Any]
    cv_aggregate: dict[str, Any]


class ConfirmatoryPayload(TypedDict):
    gate: dict[str, Any]
    aggregate: dict[str, Any]
    normal_hydrate_errors: dict[str, Any]
    seeds: list[dict[str, Any]]
    source_hpo: dict[str, Any]


def _write_json(path: Path, payload: HpoPayload | ConfirmatoryPayload) -> Path:
    path.write_text(json.dumps(payload))
    return path


def _confusion(normal_as_hydrate: int) -> list[list[int]]:
    matrix = [[0 for _ in range(10)] for _ in range(10)]
    for label in range(10):
        matrix[label][label] = 10
    matrix[0][8] = normal_as_hydrate
    return matrix


def _hpo_payload(
    *,
    f1: float,
    auc: float = 0.956,
) -> HpoPayload:
    return {
        "hpo": {
            "best_params": {
                "branch_mode": "single",
                "d_model": 256,
                "input_norm_mode": "gated",
            },
            "n_trials": 30,
        },
        "test_metrics": {
            "accuracy": 0.965,
            "auc_pr": auc,
            "class_labels": list(range(10)),
            "confusion_matrix": _confusion(390),
            "edr": 0.96,
            "f1_macro": f1,
            "f1_weighted": 0.967,
        },
        "cv_aggregate": {
            "auc_pr_mean": auc,
            "f1_macro_mean": 0.945,
            "f1_macro_std": 0.012,
            "f1_weighted_mean": 0.966,
            "f1_weighted_std": 0.01,
        },
    }


def _confirm_payload(f1_values: list[float]) -> ConfirmatoryPayload:
    mean_f1 = sum(f1_values) / len(f1_values)
    median_f1 = sorted(f1_values)[len(f1_values) // 2]
    return {
        "gate": {"decision": "promote_candidate", "passes_gate": True},
        "aggregate": {
            "accuracy": {"mean": 0.966, "std": 0.001},
            "auc_pr": {"mean": 0.956, "std": 0.001},
            "f1_macro": {
                "count": len(f1_values),
                "mean": mean_f1,
                "median": median_f1,
                "std": 0.0002,
            },
            "f1_weighted": {"mean": 0.968, "std": 0.001},
        },
        "normal_hydrate_errors": {"mean": 390.0, "median": 390.0},
        "source_hpo": {"best_params": {"branch_mode": "single"}},
        "seeds": [
            {"seed": seed, "test_metrics": {"f1_macro": f1}}
            for seed, f1 in zip([41, 42, 73, 104, 137], f1_values, strict=True)
        ],
    }


def _run_cli(tmp_path: Path, *, mode: str, source: Path) -> dict[str, Any]:
    output = tmp_path / f"{mode}.json"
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
            str(A0_STATUS),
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


def test_a2_smoke_result_rejects_after_smoke_against_a0() -> None:
    result = decide(
        mode="smoke-rejection",
        source_result=A2_RESULT,
        a0_final_status=A0_STATUS,
    )

    assert result["decision"] == "reject_after_smoke"
    assert "smoke_f1_below_a0_confirmatory_mean" in result["failed_thresholds"]
    assert "smoke_auc_pr_below_a0_confirmatory_mean" in result["failed_thresholds"]
    assert result["metrics"]["f1_weighted"] == pytest.approx(0.8130707253961023)
    assert result["normal_hydrate_errors"]["bidirectional_errors"] == 396


def test_smoke_disaster_rejects_without_full_hpo_qualification(tmp_path: Path) -> None:
    source = _write_json(tmp_path / "smoke.json", _hpo_payload(f1=0.82, auc=0.83))

    result = _run_cli(tmp_path, mode="smoke-rejection", source=source)

    assert result["decision"] == "reject_after_smoke"
    assert "smoke_f1_below_full_hpo_floor" in result["failed_thresholds"]
    assert "smoke_auc_pr_below_full_hpo_floor" in result["failed_thresholds"]
    assert result["full_hpo_submitted"] is False


def test_smoke_missing_auc_reports_missing_evidence(tmp_path: Path) -> None:
    payload = _hpo_payload(f1=0.955)
    del payload["test_metrics"]["auc_pr"]
    source = _write_json(tmp_path / "smoke.json", payload)

    result = _run_cli(tmp_path, mode="smoke-rejection", source=source)

    assert result["decision"] == "reject_after_smoke"
    assert "missing_required_auc_pr" in result["failed_thresholds"]


def test_smoke_can_qualify_for_full_hpo_without_promoting(tmp_path: Path) -> None:
    source = _write_json(tmp_path / "smoke.json", _hpo_payload(f1=0.955, auc=0.955))

    result = _run_cli(tmp_path, mode="smoke-rejection", source=source)

    assert result["decision"] == "qualify_for_full_hpo"
    assert result["decision"] != "promote_candidate"
    assert result["failed_thresholds"] == []


def test_full_hpo_qualifies_for_confirmation_against_a0(tmp_path: Path) -> None:
    source = _write_json(tmp_path / "hpo.json", _hpo_payload(f1=0.962, auc=0.956))

    result = _run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "qualify_for_confirmation"
    assert result["failed_thresholds"] == []
    assert result["thresholds"]["a0_promotion_floor_f1_macro"] == pytest.approx(
        0.9613640813168095
    )


def test_confirmation_promotes_only_after_five_seed_evidence(tmp_path: Path) -> None:
    source = _write_json(
        tmp_path / "confirm.json",
        _confirm_payload([0.9620, 0.9621, 0.9619, 0.9622, 0.9623]),
    )

    result = _run_cli(tmp_path, mode="confirmatory-promotion", source=source)

    assert result["decision"] == "promote_candidate"
    assert result["checks"]["seed_count"] == 5
    assert result["checks"]["seeds_above_a0_mean"] == 5
    assert result["metrics"]["accuracy"] == pytest.approx(0.966)
    assert result["metrics"]["auc_pr"] == pytest.approx(0.956)
    assert result["metrics"]["f1_macro"] == pytest.approx(0.9621)
    assert result["metrics"]["f1_weighted"] == pytest.approx(0.968)
    assert result["cv_aggregate"]["accuracy_mean"] == pytest.approx(0.966)
    assert result["cv_aggregate"]["accuracy_std"] == pytest.approx(0.001)
    assert result["cv_aggregate"]["auc_pr_mean"] == pytest.approx(0.956)
    assert result["cv_aggregate"]["auc_pr_std"] == pytest.approx(0.001)
    assert result["cv_aggregate"]["f1_macro_mean"] == pytest.approx(0.9621)
    assert result["cv_aggregate"]["f1_macro_std"] == pytest.approx(0.0002)
    assert result["cv_aggregate"]["f1_weighted_mean"] == pytest.approx(0.968)
    assert result["cv_aggregate"]["f1_weighted_std"] == pytest.approx(0.001)
    report = (tmp_path / "confirmatory-promotion.json").with_suffix(".md")
    report_text = report.read_text()
    assert '"f1_macro": 0.9621' in report_text
    assert '"f1_macro_mean": 0.9621' in report_text


def test_confirmation_seed_below_a0_floor_blocks_promotion(tmp_path: Path) -> None:
    source = _write_json(
        tmp_path / "confirm.json",
        _confirm_payload([0.9640, 0.9641, 0.9642, 0.9643, 0.9540]),
    )

    result = _run_cli(tmp_path, mode="confirmatory-promotion", source=source)

    assert result["decision"] == "unstable_candidate"
    assert "seed_below_a0_mean_minus_0_005" in result["failed_thresholds"]


def test_missing_auc_and_normal_hydrate_evidence_blocks_promotion(
    tmp_path: Path,
) -> None:
    payload = _hpo_payload(f1=0.962)
    del payload["test_metrics"]["auc_pr"]
    del payload["test_metrics"]["confusion_matrix"]
    source = _write_json(tmp_path / "hpo.json", payload)

    result = _run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "reject_after_hpo"
    assert "missing_required_auc_pr" in result["failed_thresholds"]
    assert "missing_required_normal_hydrate_errors" in result["failed_thresholds"]
