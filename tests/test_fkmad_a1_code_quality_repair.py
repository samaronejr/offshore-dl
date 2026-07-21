from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict

import pytest

from offshore_dl.evaluation.aggregation import CvAggregate
from offshore_dl.evaluation.scalar_metric import JsonValue, is_json_object
from tests.fkmad_canonical_fixtures import canonical_cv, write_a0_status

ROOT = Path(__file__).resolve().parents[1]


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
    path.write_text(json.dumps(payload, allow_nan=False))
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
        "cv_aggregate": canonical_cv({"f1_macro": [0.952] * 5}),
    }


def _confirm_payload(*, f1_values: list[float]) -> ConfirmatoryPayload:
    return {
        "gate": {
            "decision": "promote_candidate",
            "passes_gate": True,
            "reason": "multi_seed_gate_passed",
        },
        "baseline": {"test_f1_macro": 0.9522824665859513},
        "aggregate": canonical_cv(
            {"f1_macro": f1_values, "auc_pr": [0.956] * len(f1_values)}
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
            "missing_required_cv_f1_macro_mean",
        ),
        (
            {
                key: value
                for key, value in canonical_cv({"f1_macro": (0.939, 0.965)}).items()
                if key != "f1_macro_std"
            },
            "missing_required_cv_f1_macro_std",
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
    source = _write_json(tmp_path / "hpo.json", payload)

    result = _run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "reject_after_hpo"
    assert expected_reason in result["failed_thresholds"]
    if expected_reason.startswith("missing_required"):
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
