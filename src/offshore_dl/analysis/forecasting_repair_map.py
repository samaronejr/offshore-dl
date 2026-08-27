from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Final, Protocol

import yaml
from typing_extensions import override

from ..data.preprocessing_schema import validate_preprocessing_config
from ..evaluation.scalar_metric import JsonObject, JsonValue, parse_json_value
from ..utils.config import load_merged_config

DATASETS: Final = ("ganymede", "volve", "spe_berg", "inner_mongolia")
REQUIRED_FIELDS: Final = (
    "raw_cadence", "resampling_policy", "target_identity", "target_unit",
    "target_preservation", "target_imputation_policy", "bounded_causal_fill",
    "leading_gap_policy", "missing_indicators", "absent_indicators",
    "input_median_imputation", "input_imputer_fit_scope", "shutdown_definition",
    "productive_nonproductive_filtering", "ema_features", "rate_of_change_features",
    "log_features", "autoregressive_target_features", "fourier_calendar_features",
    "global_per_well_scaling", "input_window", "horizons",
    "mase_seasonal_period", "cv_gap", "well_selection_policy",
)
A1_PROOF_NODES: Final = (
    "tests/test_forecasting_profile_integration.py::test_forecasting_profile_fit_uses_only_supplied_train_indices",
    "tests/test_forecasting_transforms.py::test_robust_clip_scaler_fits_train_only_and_does_not_update_on_eval",
    "tests/test_forecasting_transforms.py::test_final_retrain_fits_forecasting_transform_on_full_pool_with_raw_targets",
    "tests/test_production.py::TestForecastingCampaignCLISmoke::test_run_experiment_campaign_cli_writes_nested_result[ganymede-ganymede_h7_multi_well.json]",
    "tests/test_production.py::TestForecastingCampaignCLISmoke::test_run_experiment_campaign_cli_writes_nested_result[volve-volve_h7_multi_well.json]",
    "tests/test_production.py::TestVolveProductionFilters::test_campaign_cli_sets_nested_output_root",
)
PREPROCESS_LINES: Final = {
    "ganymede": "src/offshore_dl/data/preprocess_ganymede.py:92-150",
    "volve": "src/offshore_dl/data/preprocess_volve.py:158-258",
    "spe_berg": "src/offshore_dl/data/preprocess_spe_berg.py:179-278",
    "inner_mongolia": "src/offshore_dl/data/preprocess_inner_mongolia.py:177-256",
}
FILTER_LINES: Final = {
    "ganymede": "src/offshore_dl/data/datasets.py:1237 | src/offshore_dl/data/datasets.py:1333-1361",
    "spe_berg": "src/offshore_dl/data/datasets.py:1478 | src/offshore_dl/data/datasets.py:1571-1599",
    "volve": "src/offshore_dl/data/datasets.py:1726 | src/offshore_dl/data/datasets.py:1819-1847",
    "inner_mongolia": "src/offshore_dl/data/datasets.py:1974 | src/offshore_dl/data/datasets.py:2069-2097",
}
AUTOREGRESSIVE_LINES: Final = {
    "ganymede": "src/offshore_dl/data/datasets.py:1342-1347 | src/offshore_dl/data/datasets.py:1386-1387",
    "spe_berg": "src/offshore_dl/data/datasets.py:1580-1585 | src/offshore_dl/data/datasets.py:1628-1629",
    "volve": "src/offshore_dl/data/datasets.py:1828-1833 | src/offshore_dl/data/datasets.py:1876-1877",
    "inner_mongolia": "src/offshore_dl/data/datasets.py:2078-2083 | src/offshore_dl/data/datasets.py:2121-2122",
}


class _YamlLoader(Protocol):
    def __call__(self, document: str, /) -> JsonValue: ...


_yaml_loader: _YamlLoader = yaml.safe_load


class PreprocessingMapError(ValueError):
    detail: str

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    @override
    def __str__(self) -> str:
        return self.detail


def _object(value: JsonValue | None, field: str) -> JsonObject:
    if not isinstance(value, dict):
        raise PreprocessingMapError(f"{field}: expected object")
    return value


def _at(node: JsonObject, path: str) -> JsonValue:
    value: JsonValue = node
    walked: list[str] = []
    for part in path.split("."):
        walked.append(part)
        value = _object(value, ".".join(walked)).get(part)
        if value is None:
            raise PreprocessingMapError(f"{'.'.join(walked)}: missing config field")
    return value


def _display(value: JsonValue) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _config_field(config_path: Path, data: JsonObject, key: str) -> JsonObject:
    value = _at(data, key)
    return {
        "value": _display(value),
        "evidence": f"config:{config_path.as_posix()}#data.{key}={_display(value)}",
    }


def _code_field(value: str, evidence: str) -> JsonObject:
    return {"value": value, "evidence": f"code:{evidence}"}


def _dataset_fields(repo_root: Path, dataset: str) -> JsonObject:
    relative = Path("configs/data") / f"{dataset}.yaml"
    config_path = repo_root / relative
    if not config_path.is_file():
        raise PreprocessingMapError(f"missing config: {config_path}")
    cfg = load_merged_config(repo_root / "configs/base.yaml", config_path)
    _ = validate_preprocessing_config(cfg)
    document = _object(_yaml_loader(config_path.read_text(encoding="utf-8")), dataset)
    data = _object(document.get("data"), f"{dataset}.data")

    def config(key: str) -> JsonObject:
        return _config_field(relative, data, key)
    fields: JsonObject = {
        "raw_cadence": config("preprocessing_contract.cadence"),
        "resampling_policy": config("preprocessing_contract.cadence.resampling"),
        "target_identity": config("preprocessing_contract.target.identity"),
        "target_unit": config("preprocessing_contract.target.unit"),
        "target_preservation": _code_field(
            "raw target snapshot restored after feature transforms; preserve=true",
            "src/offshore_dl/data/forecasting_target_scale.py:226-249 | "
            + f"config:{relative.as_posix()}#data.preprocessing_contract.raw_target_policy.preserve=true",
        ),
        "target_imputation_policy": config("preprocessing_contract.raw_target_policy"),
        "bounded_causal_fill": config("preprocessing_contract.bounded_causal_fill"),
        "leading_gap_policy": config("preprocessing_contract.bounded_causal_fill.leading_gap_policy"),
        "missing_indicators": config("preprocessing_contract.missingness_profile.emit_missing_indicator"),
        "absent_indicators": config("preprocessing_contract.missingness_profile.emit_absent_indicator"),
        "input_median_imputation": config("preprocessing_contract.train_input_imputation.strategy"),
        "input_imputer_fit_scope": _code_field(
            "training_split_only",
            "src/offshore_dl/data/datasets.py:174-213 | "
            + f"config:{relative.as_posix()}#data.preprocessing_contract.train_input_imputation.fit_scope=\"training_split_only\"",
        ),
        "shutdown_definition": config("preprocessing_contract.shutdown"),
        "productive_nonproductive_filtering": _code_field(
            "filter_shutdowns defaults false; nonfinite target windows are excluded; when enabled, all-threshold target windows are removed",
            FILTER_LINES[dataset],
        ),
        "ema_features": config("preprocessing_contract.causal_features.ema"),
        "rate_of_change_features": config("preprocessing_contract.causal_features.rate_of_change"),
        "log_features": _code_field(
            "legacy in-place policy plus separately declared log1p feature; raw target is restored",
            f"{PREPROCESS_LINES[dataset]} | src/offshore_dl/data/forecasting_target_scale.py:226-249 | "
            + f"config:{relative.as_posix()}#data.preprocessing_contract.separate_log1p_feature={_display(_at(data, 'preprocessing_contract.separate_log1p_feature'))}",
        ),
        "autoregressive_target_features": _code_field(
            "no explicit autoregressive lag/rolling bank is configured or wired; the retained raw target base channel contributes only observed history inside each input window",
            f"{AUTOREGRESSIVE_LINES[dataset]} | src/offshore_dl/data/forecasting_transforms.py:254-318 | "
            + f"config:{relative.as_posix()}#data.preprocessing_contract.causal_features={_display(_at(data, 'preprocessing_contract.causal_features'))}",
        ),
        "fourier_calendar_features": _code_field(
            "none wired in production preprocessing; Fourier generation exists only in the unused causal feature-bank helper",
            f"{PREPROCESS_LINES[dataset]} | src/offshore_dl/data/forecasting_transforms.py:254-318",
        ),
        "global_per_well_scaling": _code_field(
            "A0 global train-only z-score; A1 global train-only robust clip/scale; neither is per-well",
            "src/offshore_dl/training/experiment.py:302-351 | src/offshore_dl/data/forecasting_transforms.py:198-251",
        ),
        "input_window": config("forecasting.input_window"),
        "horizons": config("forecasting.horizons"),
        "mase_seasonal_period": config("forecasting.mase_seasonal_period"),
        "cv_gap": _code_field(
            f"policy={_display(_at(data, 'cv_gap_policy'))}; configured_cv_gap={_display(data.get('cv_gap'))}; forecast_gap={_display(_at(data, 'forecasting.gap'))}",
            f"config:{relative.as_posix()}#data.cv_gap_policy={_display(_at(data, 'cv_gap_policy'))} | "
            + f"config:{relative.as_posix()}#data.cv_gap={_display(data.get('cv_gap'))} | "
            + f"config:{relative.as_posix()}#data.forecasting.gap={_display(_at(data, 'forecasting.gap'))}",
        ),
        "well_selection_policy": config("preprocessing_contract.well_policy"),
    }
    return fields


def _proof(receipt_path: Path) -> JsonObject:
    if not receipt_path.is_file():
        raise PreprocessingMapError(f"missing A1 proof receipt: {receipt_path}")
    raw = parse_json_value(receipt_path.read_text(encoding="utf-8"))
    receipt = _object(raw, "a1_receipt")
    nodes = receipt.get("nodes")
    if not isinstance(nodes, list):
        raise PreprocessingMapError("a1_receipt.nodes: expected list")
    observed: list[str] = []
    for index, item in enumerate(nodes):
        node = _object(item, f"a1_receipt.nodes[{index}]")
        node_id, status = node.get("node_id"), node.get("status")
        if not isinstance(node_id, str):
            raise PreprocessingMapError(f"a1_receipt.nodes[{index}].node_id: expected text")
        if not isinstance(status, str):
            raise PreprocessingMapError(f"a1_receipt.nodes[{index}].status: expected text")
        if status != "passed":
            raise PreprocessingMapError(f"a1_receipt.nodes[{index}].status: expected passed, got {status!r}")
        observed.append(node_id)
    if tuple(observed) != A1_PROOF_NODES or receipt.get("exit_code") != 0:
        raise PreprocessingMapError("A1 proof receipt does not contain the exact passed node set")
    return {"executed": True, **receipt}


def build_preprocessing_map(repo_root: Path, a1_receipt: Path) -> JsonObject:
    datasets: JsonObject = {}
    for dataset in DATASETS:
        fields = _dataset_fields(repo_root, dataset)
        digest = hashlib.sha256(_display(fields).encode()).hexdigest()
        datasets[dataset] = {"fields": fields, "fields_sha256": digest}
    payload: JsonObject = {
        "schema": "offshore_dl.forecasting_preprocessing_map",
        "schema_version": 1,
        "datasets": datasets,
        "a0_a1_behavior": {
            "A0_current_baseline": "global train-fitted z-score; raw physical target",
            "A1_missing_robust": "global train-only IQR clip 6 plus robust scale; raw physical target",
        },
        "a1_train_only_proof": _proof(a1_receipt),
        "historical_a0_a1": {
            "status": "non_promotable_prior_evidence",
            "scope": "LSTM/h7/multi_well/ganymede+volve",
            "reuse_conclusion": False,
            "evidence": "reports/forecast_mase_repair_smoke_20260610T144402Z/a0_vs_a1_decision.md:1-25 | reports/README.md:80-87",
        },
        "discrepancies": ["Volve and SPE BERG module prose still describes back-fill/in-place target log, but active config/code uses bounded causal fill and a separate log1p feature.", "The causal lag/Fourier feature-bank helper exists but has no production forecasting caller."],
    }
    validate_preprocessing_map(payload)
    payload["map_sha256"] = hashlib.sha256(_display(payload).encode()).hexdigest()
    return payload


def validate_preprocessing_map(payload: JsonObject) -> None:
    datasets = _object(payload.get("datasets"), "datasets")
    if set(datasets) != set(DATASETS):
        raise PreprocessingMapError(f"datasets: expected exactly {list(DATASETS)}")
    for dataset, raw in datasets.items():
        fields = _object(_object(raw, dataset).get("fields"), f"{dataset}.fields")
        missing, extra = set(REQUIRED_FIELDS) - set(fields), set(fields) - set(REQUIRED_FIELDS)
        if missing or extra:
            raise PreprocessingMapError(f"{dataset}.fields: missing={sorted(missing)} extra={sorted(extra)}")
        for name, item in fields.items():
            field = _object(item, f"{dataset}.{name}")
            if not isinstance(field.get("value"), str) or not field.get("value"):
                raise PreprocessingMapError(f"{dataset}.{name}.value: expected non-empty text")
            evidence = field.get("evidence")
            if not isinstance(evidence, str) or not evidence.startswith(("config:", "code:")):
                raise PreprocessingMapError(f"{dataset}.{name}.evidence: expected machine-readable citation")


def write_preprocessing_map(repo_root: Path, a1_receipt: Path, out_json: Path, out_md: Path) -> JsonObject:
    payload = build_preprocessing_map(repo_root, a1_receipt)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    _ = out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    datasets = _object(payload["datasets"], "datasets")
    lines = ["# Current forecasting preprocessing map", "", "Diagnostic inventory only; no preprocessing behavior was changed.", ""]
    for dataset in DATASETS:
        entry = _object(datasets[dataset], dataset)
        lines.extend((f"## {dataset}", "", f"Field-map SHA256: `{entry['fields_sha256']}`", "", "| Field | Current value | Evidence |", "| --- | --- | --- |"))
        fields = _object(entry["fields"], f"{dataset}.fields")
        for name in REQUIRED_FIELDS:
            field = _object(fields[name], f"{dataset}.{name}")
            value = str(field["value"]).replace("|", "\\|")
            evidence = str(field["evidence"]).replace("|", "\\|")
            lines.append(f"| `{name}` | `{value}` | `{evidence}` |")
        lines.append("")
    history = _object(payload["historical_a0_a1"], "historical_a0_a1")
    proof = _object(payload["a1_train_only_proof"], "a1_train_only_proof")
    lines.extend(("## A1 train-only proof", "", f"Executed: `{proof['executed']}`; exit code: `{proof['exit_code']}`.", "", "| Executed node ID | Status |", "| --- | --- |"))
    proof_nodes = proof.get("nodes")
    if not isinstance(proof_nodes, list):
        raise PreprocessingMapError("a1_train_only_proof.nodes: expected list")
    for item in proof_nodes:
        node = _object(item, "a1_train_only_proof.nodes")
        lines.append(f"| `{node['node_id']}` | `{node['status']}` |")
    lines.extend(("", "## Historical A0/A1 boundary", "", f"Status: `{history['status']}`; scope: `{history['scope']}`; reuse conclusion: `{history['reuse_conclusion']}`.", "", "## Recorded discrepancies", ""))
    discrepancies = payload.get("discrepancies")
    if not isinstance(discrepancies, list):
        raise PreprocessingMapError("discrepancies: expected list")
    lines.extend(f"- {item}" for item in discrepancies)
    lines.append("")
    _ = out_md.write_text("\n".join(lines), encoding="utf-8")
    return payload
