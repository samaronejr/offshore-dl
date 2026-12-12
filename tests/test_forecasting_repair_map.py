from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Protocol, runtime_checkable

import pytest

from src.offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    parse_json_value,
)

DATASETS = {"ganymede", "volve", "spe_berg", "inner_mongolia"}
REQUIRED_FIELDS = {
    "raw_cadence",
    "resampling_policy",
    "target_identity",
    "target_unit",
    "target_preservation",
    "target_imputation_policy",
    "bounded_causal_fill",
    "leading_gap_policy",
    "missing_indicators",
    "absent_indicators",
    "input_median_imputation",
    "input_imputer_fit_scope",
    "shutdown_definition",
    "productive_nonproductive_filtering",
    "ema_features",
    "rate_of_change_features",
    "log_features",
    "autoregressive_target_features",
    "fourier_calendar_features",
    "global_per_well_scaling",
    "input_window",
    "horizons",
    "mase_seasonal_period",
    "cv_gap",
    "well_selection_policy",
}
PROOF_NODES = (
    "tests/test_forecasting_profile_integration.py::test_forecasting_profile_fit_uses_only_supplied_train_indices",
    "tests/test_forecasting_transforms.py::test_robust_clip_scaler_fits_train_only_and_does_not_update_on_eval",
    "tests/test_forecasting_transforms.py::test_final_retrain_fits_forecasting_transform_on_full_pool_with_raw_targets",
    "tests/test_production.py::TestForecastingCampaignCLISmoke::test_run_experiment_campaign_cli_writes_nested_result[ganymede-ganymede_h7_multi_well.json]",
    "tests/test_production.py::TestForecastingCampaignCLISmoke::test_run_experiment_campaign_cli_writes_nested_result[volve-volve_h7_multi_well.json]",
    "tests/test_production.py::TestVolveProductionFilters::test_campaign_cli_sets_nested_output_root",
)


@runtime_checkable
class _MapModule(Protocol):
    def build_preprocessing_map(
        self, repo_root: Path, a1_receipt: Path
    ) -> JsonObject: ...

    def validate_preprocessing_map(self, payload: JsonObject) -> None: ...

    def write_preprocessing_map(
        self,
        repo_root: Path,
        a1_receipt: Path,
        out_json: Path,
        out_md: Path,
    ) -> JsonObject: ...


def _module() -> _MapModule:
    module = importlib.import_module(
        "offshore_dl.analysis.forecasting_repair_map"
    )
    assert isinstance(module, _MapModule)
    return module


def _object(value: JsonValue) -> JsonObject:
    assert isinstance(value, dict)
    return value


def _raw_receipt(path: Path, payload: JsonObject) -> Path:
    _ = path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _receipt(path: Path) -> Path:
    return _raw_receipt(
        path,
        {
            "command": "pytest exact A1 proof nodes",
            "exit_code": 0,
            "nodes": [
                {"node_id": node, "status": "passed"}
                for node in PROOF_NODES
            ],
        },
    )


def test_map_has_exact_four_by_twenty_five_machine_evidenced_fields(
    tmp_path: Path,
) -> None:
    # Given: the repository configs and an executed A1 proof receipt.
    module = _module()
    receipt = _receipt(tmp_path / "a1.json")

    # When: the current preprocessing map is built.
    payload = module.build_preprocessing_map(Path.cwd(), receipt)

    # Then: every governed dataset has exactly the required evidenced fields.
    datasets = _object(payload["datasets"])
    assert set(datasets) == DATASETS
    for raw_dataset in datasets.values():
        fields = _object(_object(raw_dataset)["fields"])
        assert set(fields) == REQUIRED_FIELDS
        assert len(fields) == 25
        for raw_field in fields.values():
            field = _object(raw_field)
            assert field["value"]
            evidence = field["evidence"]
            assert isinstance(evidence, str)
            assert evidence.startswith(("config:", "code:"))


def test_validator_names_removed_required_field(tmp_path: Path) -> None:
    # Given: a complete map with one required field removed.
    module = _module()
    payload = module.build_preprocessing_map(
        Path.cwd(), _receipt(tmp_path / "a1.json")
    )
    datasets = _object(payload["datasets"])
    ganymede = _object(datasets["ganymede"])
    fields = _object(ganymede["fields"])
    del fields["raw_cadence"]

    # When / Then: strict validation rejects it and names the missing field.
    with pytest.raises(ValueError, match="raw_cadence"):
        module.validate_preprocessing_map(payload)


def test_map_records_executed_a1_proof_and_nonpromotable_history(
    tmp_path: Path,
) -> None:
    # Given: all plan-named A1 proof nodes passed.
    module = _module()
    receipt = _receipt(tmp_path / "a1.json")

    # When: the map is built from that receipt.
    payload = module.build_preprocessing_map(Path.cwd(), receipt)

    # Then: the receipt and historical boundary remain exact machine fields.
    proof = _object(payload["a1_train_only_proof"])
    assert proof["executed"] is True
    assert proof["exit_code"] == 0
    raw_nodes = proof["nodes"]
    assert isinstance(raw_nodes, list)
    nodes = tuple(_object(node) for node in raw_nodes)
    assert tuple(node["node_id"] for node in nodes) == PROOF_NODES
    statuses = tuple(node["status"] for node in nodes)
    assert statuses == ("passed",) * len(PROOF_NODES)
    history = _object(payload["historical_a0_a1"])
    assert history["status"] == "non_promotable_prior_evidence"
    assert history["scope"] == "LSTM/h7/multi_well/ganymede+volve"
    assert history["reuse_conclusion"] is False


@pytest.mark.parametrize(
    ("receipt", "error_fragment"),
    (
        pytest.param({"command": "pytest", "exit_code": 0}, "nodes", id="missing-nodes"),
        pytest.param({"command": "pytest", "exit_code": 0, "nodes": ["bad"]}, r"nodes\[0\]", id="malformed-node"),
        pytest.param({"command": "pytest", "exit_code": 0, "nodes": [{"status": "passed"}]}, "node_id", id="missing-node-id"),
        pytest.param({"command": "pytest", "exit_code": 0, "nodes": [{"node_id": PROOF_NODES[0], "status": "failed"}]}, "status", id="failed-node"),
    ),
)
def test_a1_proof_receipt_fails_closed_with_specific_member(
    tmp_path: Path,
    receipt: JsonObject,
    error_fragment: str,
) -> None:
    # Given: malformed or failed external proof evidence.
    module = _module()
    receipt_path = _raw_receipt(tmp_path / "a1.json", receipt)

    # When / Then: the boundary rejects it and identifies the bad member.
    with pytest.raises(ValueError, match=error_fragment):
        _ = module.build_preprocessing_map(Path.cwd(), receipt_path)


def test_cli_rejects_invalid_dataset_without_outputs(tmp_path: Path) -> None:
    # Given: an unsupported dataset token at the CLI boundary.
    out_json, out_md = tmp_path / "map.json", tmp_path / "map.md"
    command = (
        sys.executable,
        "scripts/forecasting_repair_map.py",
        "--repo-root",
        ".",
        "--a1-receipt",
        str(_receipt(tmp_path / "a1.json")),
        "--out-json",
        str(out_json),
        "--out-md",
        str(out_md),
        "--datasets",
        "ganymede",
        "invalid",
    )

    # When: the user requests a non-governed dataset.
    result = subprocess.run(
        command,
        cwd=Path.cwd(),
        env={**os.environ, "PYTHONPATH": "src"},
        check=False,
        capture_output=True,
        text=True,
    )

    # Then: selection fails before either report is created.
    assert result.returncode == 2
    assert "invalid_dataset_selection" in result.stderr
    assert "invalid" in result.stderr
    assert not out_json.exists()
    assert not out_md.exists()


def test_cli_maps_all_datasets_when_dataset_option_is_omitted(
    tmp_path: Path,
) -> None:
    # Given: the real CLI inputs and no explicit dataset override.
    receipt = _receipt(tmp_path / "a1.json")
    out_json, out_md = tmp_path / "map.json", tmp_path / "map.md"
    command = (
        sys.executable,
        "scripts/forecasting_repair_map.py",
        "--repo-root",
        ".",
        "--a1-receipt",
        str(receipt),
        "--out-json",
        str(out_json),
        "--out-md",
        str(out_md),
    )

    # When: a user invokes the CLI through its real process surface.
    result = subprocess.run(
        command,
        cwd=Path.cwd(),
        env={**os.environ, "PYTHONPATH": "src"},
        check=False,
        capture_output=True,
        text=True,
    )

    # Then: the default is the complete four-dataset map.
    assert result.returncode == 0, result.stderr
    payload = parse_json_value(out_json.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    datasets = payload.get("datasets")
    assert isinstance(datasets, dict)
    assert set(datasets) == DATASETS
    assert out_md.is_file()


def test_canonical_outputs_are_deterministic(tmp_path: Path) -> None:
    # Given: one immutable proof receipt and two output pairs.
    module = _module()
    receipt = _receipt(tmp_path / "a1.json")
    first_json, first_md = tmp_path / "first.json", tmp_path / "first.md"
    second_json, second_md = tmp_path / "second.json", tmp_path / "second.md"

    # When: the same map is emitted twice.
    _ = module.write_preprocessing_map(Path.cwd(), receipt, first_json, first_md)
    _ = module.write_preprocessing_map(Path.cwd(), receipt, second_json, second_md)

    # Then: both machine and human artifacts are byte-identical.
    assert first_json.read_bytes() == second_json.read_bytes()
    assert first_md.read_bytes() == second_md.read_bytes()
