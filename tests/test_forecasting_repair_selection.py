from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from offshore_dl.analysis.forecasting_repair_selection import (
    evaluate_selection,
    write_selection,
)
from offshore_dl.evaluation.scalar_metric import JsonValue
from tests.forecasting_repair_selection_support import (
    MODELS,
    PROFILES,
    SCENARIOS,
    document,
    mutate,
    node,
    sd_tree,
    spec,
    tree,
)


def _run(tmp_path: Path) -> dict[str, JsonValue]:
    local, sd = tmp_path / "local", tmp_path / "sd"
    tree(local)
    sd_tree(sd)
    return evaluate_selection(local, spec(tmp_path), sd_root=sd, preliminary=False)


def test_clean_promote_is_hashable_and_s3_is_atomic(tmp_path: Path) -> None:
    result = _run(tmp_path)
    required = {
        "schema", "schema_version", "profile_map", "models", "evaluation_track",
        "thresholds", "input_identity", "integrity", "candidates", "decision",
        "selected_label", "selected_profile", "hold_reasons", "decision_hash",
    }
    assert required <= result.keys()
    assert result["decision"] == "PROMOTE"
    assert result["selected_label"] == "F2"
    assert node(result, "integrity")["atomic_s3_representative_well"] is True
    digest = result["decision_hash"]
    comparable = dict(result)
    del comparable["decision_hash"]
    encoded = json.dumps(comparable, sort_keys=True, separators=(",", ":")).encode()
    assert digest == hashlib.sha256(encoded).hexdigest()


@pytest.mark.parametrize(
    ("mutation", "expected_reason"),
    (
        ("threshold", "no_candidate_met_criteria_baseline_retained"),
        ("dataset_regression", "no_candidate_met_criteria_baseline_retained"),
        ("model_disagreement", "no_candidate_met_criteria_baseline_retained"),
        ("split_drift", "split_drift_present"),
        ("denominator", "f0_quantile_denominator_degenerate"),
    ),
)
def test_local_gate_failures_hold(
    tmp_path: Path,
    mutation: str,
    expected_reason: str,
) -> None:
    local = tmp_path / "local"
    tree(local)
    audit_spec = spec(tmp_path, median_min=0.30 if mutation == "threshold" else 0.10)
    if mutation == "dataset_regression":
        for scenario in ("S4", "S5"):
            mutate(local, "F2", scenario, "lstm", "metric:mae", 1.2)
    elif mutation == "model_disagreement":
        for scenario, *_rest in SCENARIOS:
            mutate(local, "F2", scenario, "patchtst", "metric:mase", 1.1)
    elif mutation == "split_drift":
        mutate(local, "F2", "S3", "lstm", "split_fingerprint", "drifted")
    elif mutation == "denominator":
        for scenario, *_rest in SCENARIOS:
            for model in MODELS:
                mutate(local, "F0", scenario, model, "metric:mase", 1e-13)
    sd = tmp_path / "sd"
    sd_tree(sd)
    result = evaluate_selection(local, audit_spec, sd_root=sd, preliminary=False)
    assert result["decision"] in {"KEEP_F0", "HOLD"}
    reasons = result["hold_reasons"]
    assert isinstance(reasons, list) and expected_reason in reasons
    if mutation == "split_drift":
        assert node(result, "integrity")["split_drift_absent"] is False
    if expected_reason == "no_candidate_met_criteria_baseline_retained":
        assert result["selected_profile"] == "A0_current_baseline"
        assert result["selected_label"] == "F0"
        assert result["status"] == "FORECASTING_PROFILE_HOLD"
        assert result["evidence_complete_not_blocked"] is True
        volve = node(node(result, "dataset_specific"), "volve")
        assert volve["small_sample_caveat"] == "P90 is not meaningful: fewer than 3 scenarios."


def test_cross_venue_disagreement_has_distinct_status(tmp_path: Path) -> None:
    local, sd = tmp_path / "local", tmp_path / "sd"
    tree(local)
    sd_tree(sd, disagree=True)
    result = evaluate_selection(local, spec(tmp_path), sd_root=sd, preliminary=False)
    assert result["decision"] == "HOLD"
    assert result["status"] == "FORECASTING_PROFILE_HOLD_CROSS_VENUE_DISAGREEMENT"
    assert result["hold_reasons"] == ["cross_venue_disagreement"]


@pytest.mark.parametrize("sd_state", ["absent", "empty", "artifacts_without_receipts"])
def test_final_without_valid_sd_can_never_promote(
    tmp_path: Path,
    sd_state: str,
) -> None:
    local = tmp_path / "local"
    tree(local)
    sd_root: Path | None = None
    if sd_state == "empty":
        sd_root = tmp_path / "empty-sd"
        sd_root.mkdir()
    elif sd_state == "artifacts_without_receipts":
        sd_root = tmp_path / "sd-without-receipts"
        sd_tree(sd_root, receipts=False)
    result = evaluate_selection(local, spec(tmp_path), sd_root=sd_root, preliminary=False)
    assert result["decision"] == "HOLD"
    assert result["hold_reasons"] == ["cross_venue_confirmation_unavailable"]


def test_preliminary_cli_emits_f2_without_final_fields(tmp_path: Path) -> None:
    local = tmp_path / "local"
    tree(local)
    output, markdown = tmp_path / "preliminary.json", tmp_path / "preliminary.md"
    completed = subprocess.run(
        [
            sys.executable, "scripts/forecasting_repair_selection.py",
            "--screening-root", str(local), "--spec", str(spec(tmp_path)),
            "--out-json", str(output), "--out-md", str(markdown), "--no-sd",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    result = document(output)
    assert result["mode"] == "preliminary_local_only"
    assert result["preliminary"] is True
    assert result["preliminary_candidate"] == "F2"
    assert not ({"decision", "status", "selected_label", "selected_profile"} & result.keys())


def test_leakage_failure_degrades_preliminary_to_none(tmp_path: Path) -> None:
    local = tmp_path / "local"
    tree(local)
    mutate(local, "F2", "S1", "lstm", "transform_fit_indices", [0, 10])
    result = evaluate_selection(local, spec(tmp_path), sd_root=None, preliminary=True)
    assert result["preliminary_candidate"] == "none"
    assert node(result, "integrity")["leakage_gate_passed"] is False


def test_malformed_input_fails_closed_without_nonfinite_output(tmp_path: Path) -> None:
    local = tmp_path / "local"
    tree(local)
    _ = (local / "broken.json").write_text('{"dataset": NaN}', encoding="utf-8")
    result = evaluate_selection(local, spec(tmp_path), sd_root=None, preliminary=True)
    assert result["preliminary_candidate"] == "none"
    assert result["hold_reasons"] == ["evidence_incomplete"]
    assert "NaN" not in json.dumps(result, allow_nan=False)


def test_noncanonical_five_scenario_tree_is_incomplete(tmp_path: Path) -> None:
    local = tmp_path / "local"
    tree(local)
    for profile in PROFILES:
        for model in MODELS:
            path = local / profile / "S3" / f"{model}.json"
            payload = document(path)
            payload["well"], payload["selected_wells"] = "49/22-Z02Z", ["49/22-Z02Z"]
            _ = path.write_text(json.dumps(payload), encoding="utf-8")
    result = evaluate_selection(local, spec(tmp_path), sd_root=None, preliminary=True)
    assert result["preliminary_candidate"] == "none"
    assert node(result, "integrity")["evidence_complete"] is False


def test_outputs_are_byte_identical_across_resumed_runs(tmp_path: Path) -> None:
    local, sd = tmp_path / "local", tmp_path / "sd"
    tree(local)
    sd_tree(sd)
    out_json, out_md = tmp_path / "decision.json", tmp_path / "decision.md"
    first = write_selection(local, spec(tmp_path), out_json, out_md, sd_root=sd, preliminary=False)
    first_bytes = out_json.read_bytes(), out_md.read_bytes()
    second = write_selection(local, spec(tmp_path), out_json, out_md, sd_root=sd, preliminary=False)
    assert first == second
    assert first_bytes == (out_json.read_bytes(), out_md.read_bytes())
    assert not list(tmp_path.rglob("*.tmp"))


def test_tie_break_prefers_lower_pooled_median_then_fixed_order(tmp_path: Path) -> None:
    local = tmp_path / "local"
    tree(local)
    for scenario, *_rest in SCENARIOS:
        for model in MODELS:
            mutate(local, "F1", scenario, model, "metric:mase", 0.75)
    result = evaluate_selection(local, spec(tmp_path), sd_root=None, preliminary=True)
    assert result["preliminary_candidate"] == "F1"
