from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, NotRequired, TypedDict

import pytest

from offshore_dl.analysis.fkmad_a1_decision import decide, load_a0_status
from offshore_dl.evaluation.scalar_metric import JsonValue
from tests.fkmad_canonical_fixtures import (
    A0_AUC_MEAN,
    A0_F1_MEAN,
    A0_F1_MEDIAN,
    A0_F1_STD,
    A0_PROMOTION_FLOOR,
    canonical_cv,
    write_a0_status,
)

ROOT = Path(__file__).resolve().parents[1]


class HpoPayload(TypedDict):
    hpo: dict[str, Any]
    test_metrics: dict[str, Any]
    cv_aggregate: dict[str, Any]


class SourceHpo(TypedDict):
    best_params: dict[str, JsonValue]


class ConfirmatoryPayload(TypedDict):
    gate: dict[str, Any]
    baseline: dict[str, Any]
    aggregate: dict[str, Any]
    normal_hydrate_errors: dict[str, Any]
    source_hpo: NotRequired[SourceHpo]
    seeds: list[dict[str, Any]]


class DecisionPayload(TypedDict, total=False):
    mode: str
    decision: str
    failed_thresholds: list[str]
    claim_boundary: dict[str, Any]
    checks: dict[str, Any]
    thresholds: dict[str, Any]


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
        "cv_aggregate": canonical_cv({"f1_macro": (0.939, 0.965)}),
    }


def _confirm_payload(
    *,
    f1_values: list[float],
    auc_mean: float = 0.956,
    nh_mean: float = 390.0,
) -> ConfirmatoryPayload:
    return {
        "gate": {
            "decision": "promote_candidate",
            "passes_gate": True,
            "reason": "multi_seed_gate_passed",
        },
        "baseline": {"test_f1_macro": 0.9522824665859513},
        "aggregate": canonical_cv(
            {
                "f1_macro": f1_values,
                "auc_pr": [auc_mean] * len(f1_values),
            }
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


def _run_cli(tmp_path: Path, *, mode: str, source: Path) -> DecisionPayload:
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
    payload: dict,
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

    result = _run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "qualify_for_confirmation"
    assert result["decision"] != "promote_candidate"
    assert result["failed_thresholds"] == []


def test_hpo_qualification_rejects_borderline_f1_with_failed_threshold_reason(
    tmp_path: Path,
) -> None:
    source = _write_json(
        tmp_path / "hpo.json", _hpo_payload(f1=0.9600, auc=0.956, nh=390)
    )

    result = _run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "reject_after_hpo"
    assert "f1_macro_below_a1_confirmation_floor" in result["failed_thresholds"]
    assert result["thresholds"]["a1_min_mean_f1_macro"] == pytest.approx(
        A0_PROMOTION_FLOOR
    )


def test_hpo_qualification_rejects_when_normal_hydrate_evidence_is_absent(
    tmp_path: Path,
) -> None:
    payload = _hpo_payload(f1=0.9600, auc=0.956, nh=390)
    del payload["test_metrics"]["confusion_matrix"]
    del payload["test_metrics"]["class_labels"]
    source = _write_json(tmp_path / "hpo.json", payload)

    result = _run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "reject_after_hpo"
    assert "missing_required_normal_hydrate_errors" in result["failed_thresholds"]


def test_hpo_qualification_rejects_a1_candidate_missing_input_norm_mode(
    tmp_path: Path,
) -> None:
    payload = _hpo_payload(f1=0.962, auc=0.956, nh=390)
    del payload["hpo"]["best_params"]["input_norm_mode"]
    source = _write_json(tmp_path / "hpo.json", payload)

    result = _run_cli(tmp_path, mode="hpo-qualification", source=source)

    assert result["decision"] == "reject_after_hpo"
    assert "missing_a1_candidate_param" in result["failed_thresholds"]


def test_confirmatory_promotion_promotes_when_five_seeds_clear_a1_a0_auc_and_nh_gates(
    tmp_path: Path,
) -> None:
    source = _write_json(
        tmp_path / "confirm.json",
        _confirm_payload(f1_values=[0.9620, 0.9621, 0.9619, 0.9622, 0.9623]),
    )

    result = _run_cli(tmp_path, mode="confirmatory-promotion", source=source)

    assert result["decision"] == "promote_candidate"
    assert result["checks"]["seeds_above_a0_mean"] == 5
    assert result["checks"]["preferred_normal_hydrate_target"] == 407


def test_confirmatory_promotion_is_unstable_when_existing_gate_fails_despite_strong_metrics(
    tmp_path: Path,
) -> None:
    payload = _confirm_payload(f1_values=[0.9622, 0.9622, 0.9622, 0.9622, 0.9622])
    payload["gate"] = {
        "decision": "unstable_candidate",
        "passes_gate": False,
        "reason": "multi_seed_gate_failed_or_insufficient_seeds",
    }
    payload["seeds"][-1]["status"] = "invalid"
    payload["seeds"][-1]["reasons"] = ["hpo.best_params_mismatch"]
    source = _write_json(tmp_path / "confirm.json", payload)

    result = _run_cli(tmp_path, mode="confirmatory-promotion", source=source)

    assert result["decision"] == "unstable_candidate"
    assert result["decision"] != "promote_candidate"
    assert "existing_confirmatory_gate_failed" in result["failed_thresholds"]
    assert "invalid_confirmatory_seed_present" in result["failed_thresholds"]


def test_confirmatory_promotion_rejects_when_mean_and_median_trail_a0(
    tmp_path: Path,
) -> None:
    source = _write_json(
        tmp_path / "confirm.json",
        _confirm_payload(f1_values=[0.9580, 0.9585, 0.9590, 0.9591, 0.9592]),
    )

    result = _run_cli(tmp_path, mode="confirmatory-promotion", source=source)

    assert result["decision"] == "reject_candidate"
    assert "mean_and_median_below_a0_confirmatory" in result["failed_thresholds"]


@pytest.mark.parametrize("missing_key", ["auc_pr", "normal_hydrate_errors"])
def test_confirmatory_promotion_is_unstable_when_required_auc_or_nh_evidence_is_absent(
    tmp_path: Path,
    missing_key: str,
) -> None:
    payload = _confirm_payload(f1_values=[0.9620, 0.9621, 0.9619, 0.9622, 0.9623])
    if missing_key == "auc_pr":
        for key in [key for key in payload["aggregate"] if key.startswith("auc_pr_")]:
            del payload["aggregate"][key]
    else:
        del payload["normal_hydrate_errors"]
        for row in payload["seeds"]:
            del row["normal_hydrate_errors"]
    source = _write_json(tmp_path / "confirm.json", payload)

    result = _run_cli(tmp_path, mode="confirmatory-promotion", source=source)

    assert result["decision"] == "unstable_candidate"
    assert f"missing_required_{missing_key}" in result["failed_thresholds"]
