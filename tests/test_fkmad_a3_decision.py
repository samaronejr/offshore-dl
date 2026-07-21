from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict

import pytest

from offshore_dl.analysis.fkmad_a3_decision import decide
from tests.fkmad_canonical_fixtures import (
    A0_PROMOTION_FLOOR,
    canonical_cv,
    write_a0_status,
)

ROOT = Path(__file__).resolve().parents[1]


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
    path.write_text(json.dumps(payload, allow_nan=False))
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
    f1_weighted: float = 0.967,
    normal_as_hydrate: int = 390,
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
            "confusion_matrix": _confusion(normal_as_hydrate),
            "edr": 0.96,
            "f1_macro": f1,
            "f1_weighted": f1_weighted,
        },
        "cv_aggregate": canonical_cv(
            {
                "auc_pr": (auc, auc),
                "f1_macro": (0.933, 0.957),
                "f1_weighted": (0.956, 0.976),
            }
        ),
    }


def _confirm_payload(f1_values: list[float]) -> ConfirmatoryPayload:
    count = len(f1_values)
    return {
        "gate": {"decision": "promote_candidate", "passes_gate": True},
        "aggregate": canonical_cv(
            {
                "accuracy": [0.966] * count,
                "auc_pr": [0.956] * count,
                "f1_macro": f1_values,
                "f1_weighted": [0.968] * count,
            }
        ),
        "normal_hydrate_errors": {"mean": 390.0, "median": 390.0},
        "source_hpo": {"best_params": {"branch_mode": "single"}},
        "seeds": [
            {"seed": seed, "test_metrics": {"f1_macro": f1}}
            for seed, f1 in zip([41, 42, 73, 104, 137], f1_values, strict=True)
        ],
    }


def _run_cli(tmp_path: Path, *, mode: str, source: Path) -> dict[str, Any]:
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
        A0_PROMOTION_FLOOR
    )


def test_confirmation_promotes_only_after_five_seed_evidence(tmp_path: Path) -> None:
    f1_values = [0.9620, 0.9621, 0.9619, 0.9622, 0.9623]
    expected = canonical_cv(
        {
            "accuracy": [0.966] * 5,
            "auc_pr": [0.956] * 5,
            "f1_macro": f1_values,
            "f1_weighted": [0.968] * 5,
        }
    )
    source = _write_json(
        tmp_path / "confirm.json",
        _confirm_payload(f1_values),
    )

    result = _run_cli(tmp_path, mode="confirmatory-promotion", source=source)

    assert result["decision"] == "promote_candidate"
    assert result["checks"]["seed_count"] == 5
    assert result["checks"]["seeds_above_a0_mean"] == 5
    for name in ("accuracy", "auc_pr", "f1_macro", "f1_weighted"):
        assert result["metrics"][name] is None
        assert result["metrics"][f"{name}_unavailable_reason"] == "missing_metric"
    assert result["cv_aggregate_reason"] is None
    assert result["cv_aggregate"]["accuracy_mean"] == pytest.approx(0.966)
    assert result["cv_aggregate"]["accuracy_std"] == expected["accuracy_std"]
    assert result["cv_aggregate"]["auc_pr_mean"] == pytest.approx(0.956)
    assert result["cv_aggregate"]["auc_pr_std"] == expected["auc_pr_std"]
    assert result["cv_aggregate"]["f1_macro_mean"] == pytest.approx(0.9621)
    assert result["cv_aggregate"]["f1_macro_std"] == pytest.approx(
        expected["f1_macro_std"]
    )
    assert result["cv_aggregate"]["f1_weighted_mean"] == pytest.approx(0.968)
    assert result["cv_aggregate"]["f1_weighted_std"] == expected["f1_weighted_std"]
    assert json.dumps(result, allow_nan=False)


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
