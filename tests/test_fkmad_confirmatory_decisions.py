from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_metric_json_object,
)
from tests.fkmad_canonical_fixtures import canonical_cv, valid_auc_pr_series
from tests.test_fkmad_a1_decision import run_cli as run_a1_cli
from tests.test_fkmad_a3_decision import run_cli as run_a3_cli


def _require_object(value: JsonValue) -> JsonObject:
    assert is_json_object(value)
    return value


def _require_array(value: JsonValue) -> list[JsonValue]:
    assert isinstance(value, list)
    return value


def _require_number(value: JsonValue) -> float:
    assert not isinstance(value, bool)
    assert isinstance(value, (int, float))
    return float(value)


def _run_a1_decision(tmp_path: Path, source: Path) -> JsonObject:
    result = run_a1_cli(tmp_path, mode="confirmatory-promotion", source=source)
    return parse_metric_json_object(json.dumps(result, allow_nan=False))


def _run_a3_decision(tmp_path: Path, source: Path) -> JsonObject:
    result = run_a3_cli(tmp_path, mode="confirmatory-promotion", source=source)
    return parse_metric_json_object(json.dumps(result, allow_nan=False))


def _write_confirm_json(
    path: Path,
    payload: JsonObject,
) -> Path:
    _ = path.write_text(json.dumps(payload, allow_nan=False))
    return path


def _a1_confirm_payload(
    *,
    f1_values: list[float],
    auc_mean: float = 0.956,
    nh_mean: float = 390.0,
) -> JsonObject:
    return {
        "gate": {
            "decision": "promote_candidate",
            "passes_gate": True,
            "reason": "multi_seed_gate_passed",
        },
        "baseline": {"test_f1_macro": 0.9522824665859513},
        "aggregate": canonical_cv(
            {"f1_macro": f1_values},
            auc_pr_fixtures=valid_auc_pr_series([auc_mean] * len(f1_values)),
        ),
        "normal_hydrate_errors": {"mean": nh_mean, "median": nh_mean},
        "source_hpo": {"best_params": {"d_model": 256, "input_norm_mode": "gated"}},
        "seeds": [
            {
                "seed": seed,
                "hpo": {"best_params": {"d_model": 256, "input_norm_mode": "gated"}},
                "test_metrics": {"f1_macro": f1},
                "normal_hydrate_errors": {"bidirectional_errors": int(nh_mean)},
            }
            for seed, f1 in zip([41, 42, 73, 104, 137], f1_values, strict=True)
        ],
    }


def _a3_confirm_payload(f1_values: list[float]) -> JsonObject:
    count = len(f1_values)
    return {
        "gate": {"decision": "promote_candidate", "passes_gate": True},
        "aggregate": canonical_cv(
            {
                "accuracy": [0.966] * count,
                "f1_macro": f1_values,
                "f1_weighted": [0.968] * count,
            },
            auc_pr_fixtures=valid_auc_pr_series([0.956] * count),
        ),
        "normal_hydrate_errors": {"mean": 390.0, "median": 390.0},
        "source_hpo": {"best_params": {"branch_mode": "single"}},
        "seeds": [
            {"seed": seed, "test_metrics": {"f1_macro": f1}}
            for seed, f1 in zip([41, 42, 73, 104, 137], f1_values, strict=True)
        ],
    }


def test_a1_confirmatory_promotion_passes_five_seed_gates(tmp_path: Path) -> None:
    source = _write_confirm_json(
        tmp_path / "confirm.json",
        _a1_confirm_payload(f1_values=[0.9620, 0.9621, 0.9619, 0.9622, 0.9623]),
    )

    result = _run_a1_decision(tmp_path, source)

    checks = _require_object(result.get("checks"))
    assert result.get("decision") == "promote_candidate"
    assert checks["seeds_above_a0_mean"] == 5
    assert checks["preferred_normal_hydrate_target"] == 407


def test_a1_confirmatory_existing_gate_failure_remains_unstable(
    tmp_path: Path,
) -> None:
    payload = _a1_confirm_payload(
        f1_values=[0.9622, 0.9622, 0.9622, 0.9622, 0.9622]
    )
    payload["gate"] = {
        "decision": "unstable_candidate",
        "passes_gate": False,
        "reason": "multi_seed_gate_failed_or_insufficient_seeds",
    }
    seeds = _require_array(payload["seeds"])
    final_seed = _require_object(seeds[-1])
    final_seed["status"] = "invalid"
    final_seed["reasons"] = ["hpo.best_params_mismatch"]
    source = _write_confirm_json(tmp_path / "confirm.json", payload)

    result = _run_a1_decision(tmp_path, source)

    failed_thresholds = _require_array(result.get("failed_thresholds"))
    assert result.get("decision") == "unstable_candidate"
    assert "existing_confirmatory_gate_failed" in failed_thresholds
    assert "invalid_confirmatory_seed_present" in failed_thresholds


def test_a1_confirmatory_rejects_metrics_below_a0(tmp_path: Path) -> None:
    source = _write_confirm_json(
        tmp_path / "confirm.json",
        _a1_confirm_payload(f1_values=[0.9580, 0.9585, 0.9590, 0.9591, 0.9592]),
    )

    result = _run_a1_decision(tmp_path, source)

    failed_thresholds = _require_array(result.get("failed_thresholds"))
    assert result.get("decision") == "reject_candidate"
    assert "mean_and_median_below_a0_confirmatory" in failed_thresholds


@pytest.mark.parametrize("missing_key", ["auc_pr", "normal_hydrate_errors"])
def test_a1_confirmatory_missing_required_evidence_is_unstable(
    tmp_path: Path,
    missing_key: str,
) -> None:
    payload = _a1_confirm_payload(
        f1_values=[0.9620, 0.9621, 0.9619, 0.9622, 0.9623]
    )
    if missing_key == "auc_pr":
        aggregate = _require_object(payload["aggregate"])
        for key in [key for key in aggregate if key.startswith("auc_pr_")]:
            _ = aggregate.pop(key)
    else:
        _ = payload.pop("normal_hydrate_errors")
        for row in _require_array(payload["seeds"]):
            _ = _require_object(row).pop("normal_hydrate_errors")
    source = _write_confirm_json(tmp_path / "confirm.json", payload)

    result = _run_a1_decision(tmp_path, source)

    failed_thresholds = _require_array(result.get("failed_thresholds"))
    assert result.get("decision") == "unstable_candidate"
    assert f"missing_required_{missing_key}" in failed_thresholds


def test_a3_confirmation_promotes_only_after_five_seed_evidence(
    tmp_path: Path,
) -> None:
    f1_values = [0.9620, 0.9621, 0.9619, 0.9622, 0.9623]
    expected = canonical_cv(
        {
            "accuracy": [0.966] * 5,
            "f1_macro": f1_values,
            "f1_weighted": [0.968] * 5,
        },
        auc_pr_fixtures=valid_auc_pr_series([0.956] * 5),
    )
    source = _write_confirm_json(tmp_path / "confirm.json", _a3_confirm_payload(f1_values))

    result = _run_a3_decision(tmp_path, source)

    checks = _require_object(result["checks"])
    metrics = _require_object(result["metrics"])
    cv_aggregate = _require_object(result["cv_aggregate"])
    assert result["decision"] == "promote_candidate"
    assert checks["seed_count"] == 5
    assert checks["seeds_above_a0_mean"] == 5
    for name in ("accuracy", "auc_pr", "f1_macro", "f1_weighted"):
        assert metrics[name] is None
        assert metrics[f"{name}_unavailable_reason"] == "missing_metric"
    assert result["cv_aggregate_reason"] is None
    assert math.isclose(
        _require_number(cv_aggregate["accuracy_mean"]), 0.966, abs_tol=1e-12
    )
    assert cv_aggregate["accuracy_std"] == expected["accuracy_std"]
    assert math.isclose(
        _require_number(cv_aggregate["auc_pr_mean"]), 0.956, abs_tol=1e-12
    )
    assert cv_aggregate["auc_pr_std"] == expected["auc_pr_std"]
    assert math.isclose(
        _require_number(cv_aggregate["f1_macro_mean"]), 0.9621, abs_tol=1e-12
    )
    assert math.isclose(
        _require_number(cv_aggregate["f1_macro_std"]),
        _require_number(expected["f1_macro_std"]),
        abs_tol=1e-12,
    )
    assert math.isclose(
        _require_number(cv_aggregate["f1_weighted_mean"]), 0.968, abs_tol=1e-12
    )
    assert cv_aggregate["f1_weighted_std"] == expected["f1_weighted_std"]
    assert json.dumps(result, allow_nan=False)


def test_a3_confirmation_seed_below_a0_floor_blocks_promotion(
    tmp_path: Path,
) -> None:
    source = _write_confirm_json(
        tmp_path / "confirm.json",
        _a3_confirm_payload([0.9640, 0.9641, 0.9642, 0.9643, 0.9540]),
    )

    result = _run_a3_decision(tmp_path, source)

    failed_thresholds = _require_array(result["failed_thresholds"])
    assert result["decision"] == "unstable_candidate"
    assert "seed_below_a0_mean_minus_0_005" in failed_thresholds
