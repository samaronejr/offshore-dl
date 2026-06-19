from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict

import pytest

ROOT = Path(__file__).resolve().parents[1]
A0_STATUS = ROOT / "reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.json"


class HpoPayload(TypedDict):
    hpo: dict[str, Any]
    test_metrics: dict[str, Any]
    cv_aggregate: dict[str, Any]


class ConfirmatoryPayload(TypedDict):
    gate: dict[str, Any]
    baseline: dict[str, Any]
    aggregate: dict[str, Any]
    normal_hydrate_errors: dict[str, Any]
    source_hpo: dict[str, Any]
    seeds: list[dict[str, Any]]


def _write_json(path: Path, payload: HpoPayload | ConfirmatoryPayload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def _confusion(normal_as_hydrate: int) -> list[list[int]]:
    matrix = [[0 for _ in range(10)] for _ in range(10)]
    for label in range(10):
        matrix[label][label] = 10
    matrix[0][8] = normal_as_hydrate
    return matrix


def _hpo_payload(*, f1: float, auc: float = 0.956, nh: int = 390) -> HpoPayload:
    return {
        "hpo": {
            "best_params": {"d_model": 256, "input_norm_mode": "gated"},
            "n_trials": 30,
        },
        "test_metrics": {
            "f1_macro": f1,
            "auc_pr": auc,
            "confusion_matrix": _confusion(nh),
            "class_labels": list(range(10)),
        },
        "cv_aggregate": {
            "f1_macro_mean": 0.952,
            "f1_macro_std": 0.013,
            "f1_macro_valid_count": 5,
        },
    }


def _confirm_payload(*, f1_values: list[float]) -> ConfirmatoryPayload:
    mean_f1 = sum(f1_values) / len(f1_values)
    median_f1 = sorted(f1_values)[len(f1_values) // 2]
    return {
        "gate": {
            "decision": "promote_candidate",
            "passes_gate": True,
            "reason": "multi_seed_gate_passed",
        },
        "baseline": {"test_f1_macro": 0.9522824665859513},
        "aggregate": {
            "f1_macro": {"mean": mean_f1, "median": median_f1, "count": len(f1_values)},
            "auc_pr": {"mean": 0.956, "count": len(f1_values)},
        },
        "normal_hydrate_errors": {"mean": 390.0, "median": 390.0},
        "source_hpo": {"best_params": {"d_model": 256, "input_norm_mode": "gated"}},
        "seeds": [
            {
                "seed": seed,
                "hpo": {"best_params": {"d_model": 256, "input_norm_mode": "gated"}},
                "test_metrics": {"f1_macro": f1},
                "normal_hydrate_errors": {"bidirectional_errors": 390},
            }
            for seed, f1 in zip([41, 42, 73, 104, 137], f1_values, strict=True)
        ],
    }


def _run_cli(tmp_path: Path, *, mode: str, source: Path) -> dict[str, Any]:
    output = tmp_path / "decision.json"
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
            str(A0_STATUS),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        env={"PYTHONPATH": "src"},
        check=True,
    )
    return json.loads(output.read_text())


@pytest.mark.parametrize(
    ("cv_patch", "expected_reason"),
    [
        (
            {"f1_macro_mean": 0.900, "f1_macro_std": 0.013},
            "cv_f1_macro_mean_below_a1_source_floor",
        ),
        (
            {"f1_macro_mean": 0.952, "f1_macro_std": 0.100},
            "cv_f1_macro_std_above_a1_stability_ceiling",
        ),
        ({"f1_macro_std": 0.013}, "missing_required_cv_f1_macro_mean"),
        ({"f1_macro_mean": 0.952}, "missing_required_cv_f1_macro_std"),
    ],
)
def test_hpo_qualification_rejects_bad_or_missing_cv_thresholds(
    tmp_path: Path,
    cv_patch: dict[str, float],
    expected_reason: str,
) -> None:
    payload = _hpo_payload(f1=0.962, auc=0.956, nh=390)
    payload["cv_aggregate"] = cv_patch
    source = _write_json(tmp_path / "hpo.json", payload)

    result = _run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "reject_after_hpo"
    assert expected_reason in result["failed_thresholds"]
    assert result["observed"]["cv_f1_macro_mean"] == cv_patch.get("f1_macro_mean")
    assert result["observed"]["cv_f1_macro_std"] == cv_patch.get("f1_macro_std")


def test_confirmatory_promotion_requires_a1_metadata_before_promoting(
    tmp_path: Path,
) -> None:
    payload = _confirm_payload(f1_values=[0.9620, 0.9621, 0.9619, 0.9622, 0.9623])
    del payload["source_hpo"]
    for row in payload["seeds"]:
        del row["hpo"]
    source = _write_json(tmp_path / "confirm.json", payload)

    result = _run_cli(tmp_path, mode="confirmatory-promotion", source=source)

    assert result["decision"] == "unstable_candidate"
    assert result["decision"] != "promote_candidate"
    assert (
        "missing_source_hpo.best_params.input_norm_mode" in result["failed_thresholds"]
    )
    assert "missing_seed_hpo.best_params.input_norm_mode" in result["failed_thresholds"]
