from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict

import pytest

from offshore_dl.evaluation.aggregation import CvAggregate
from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, is_json_object
from tests.fkmad_canonical_fixtures import (
    canonical_cv,
    canonical_hpo_result,
    valid_auc_pr_metric,
    valid_auc_pr_series,
    write_a0_status,
)

ROOT = Path(__file__).resolve().parents[1]


class ConfirmatoryPayload(TypedDict):
    gate: dict[str, Any]
    baseline: dict[str, Any]
    aggregate: dict[str, Any]
    normal_hydrate_errors: dict[str, Any]
    source_hpo: dict[str, Any]
    seeds: list[dict[str, Any]]


def _write_json(path: Path, payload: JsonObject | ConfirmatoryPayload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False))
    return path


def _confusion(normal_as_hydrate: int) -> JsonValue:
    matrix: list[list[JsonValue]] = [
        [0 for _ in range(10)] for _ in range(10)
    ]
    for label in range(10):
        matrix[label][label] = 10
    matrix[0][8] = normal_as_hydrate
    payload: list[JsonValue] = []
    payload.extend(matrix)
    return payload


def _hpo_payload(*, f1: float, auc: float = 0.956, nh: int = 390) -> JsonObject:
    test_metrics: JsonObject = {
        "f1_macro": f1,
        **valid_auc_pr_metric(auc),
    }
    test_metrics["confusion_matrix"] = _confusion(nh)
    test_metrics["class_labels"] = list(range(10))
    return canonical_hpo_result(
        "f1_macro",
        trial_values=(0.952,) * 5,
        final_cv_values=(0.952,) * 5,
        best_params={"d_model": 256, "input_norm_mode": "gated"},
        test_metrics=test_metrics,
        n_train=800,
        n_test=200,
    )


def _confirm_payload(*, f1_values: list[float]) -> ConfirmatoryPayload:
    return {
        "gate": {
            "decision": "promote_candidate",
            "passes_gate": True,
            "reason": "multi_seed_gate_passed",
        },
        "baseline": {"test_f1_macro": 0.9522824665859513},
        "aggregate": canonical_cv(
            {"f1_macro": f1_values},
            auc_pr_fixtures=valid_auc_pr_series([0.956] * len(f1_values)),
        ),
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


@pytest.mark.parametrize(
    ("cv_patch", "expected_reason"),
    [
        (
            canonical_cv({"f1_macro": (0.887, 0.913)}),
            "cv_f1_macro_mean_below_a1_source_floor",
        ),
        (
            canonical_cv({"f1_macro": (0.852, 1.052)}),
            "cv_f1_macro_std_above_a1_stability_ceiling",
        ),
        (
            {
                key: value
                for key, value in canonical_cv({"f1_macro": (0.939, 0.965)}).items()
                if key != "f1_macro_mean"
            },
            "invalid_claim_grade_hpo:missing_sibling_fields:cv_aggregate.f1_macro",
        ),
        (
            {
                key: value
                for key, value in canonical_cv({"f1_macro": (0.939, 0.965)}).items()
                if key != "f1_macro_std"
            },
            "invalid_claim_grade_hpo:missing_sibling_fields:cv_aggregate.f1_macro",
        ),
    ],
)
def test_hpo_qualification_rejects_bad_or_missing_cv_thresholds(
    tmp_path: Path,
    cv_patch: CvAggregate,
    expected_reason: str,
) -> None:
    payload = _hpo_payload(f1=0.962, auc=0.956, nh=390)
    payload["cv_aggregate"] = cv_patch
    split_metadata = payload["split_metadata"]
    assert isinstance(split_metadata, dict)
    fold_count = cv_patch["f1_macro_expected_count"]
    assert isinstance(fold_count, int)
    split_metadata["n_cv_folds"] = fold_count
    source = _write_json(tmp_path / "hpo.json", payload)

    result = _run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "reject_after_hpo"
    assert expected_reason in result["failed_thresholds"]
    if expected_reason.startswith("invalid_claim_grade_hpo"):
        assert result["observed"] == {}
    elif expected_reason.startswith("missing_required"):
        assert result["observed"]["cv_f1_macro_mean"] is None
        assert result["observed"]["cv_f1_macro_std"] is None
    else:
        raw_observed: JsonValue = result.get("observed")
        assert is_json_object(raw_observed)
        observed_mean = raw_observed.get("cv_f1_macro_mean")
        observed_std = raw_observed.get("cv_f1_macro_std")
        expected_mean = cv_patch["f1_macro_mean"]
        expected_std = cv_patch["f1_macro_std"]
        assert isinstance(observed_mean, float)
        assert isinstance(observed_std, float)
        assert isinstance(expected_mean, float)
        assert isinstance(expected_std, float)
        assert math.isclose(observed_mean, expected_mean)
        assert math.isclose(observed_std, expected_std)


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
