from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.preprocessing_schema import validate_preprocessing_config
from offshore_dl.utils.config import load_merged_config
from tests.forecasting_fixture_files import (
    DatasetName,
    ManifestInspection,
    inspect_manifest,
    inspect_parquet,
    write_synthetic_input,
)

DATASETS: Final[tuple[DatasetName, ...]] = (
    "ganymede",
    "spe_berg",
    "volve",
    "inner_mongolia",
)
MODULE_NAMES: Final[Mapping[DatasetName, str]] = {
    "ganymede": "offshore_dl.data.preprocess_ganymede",
    "spe_berg": "offshore_dl.data.preprocess_spe_berg",
    "volve": "offshore_dl.data.preprocess_volve",
    "inner_mongolia": "offshore_dl.data.preprocess_inner_mongolia",
}
SELECTED_WELLS: Final[Mapping[DatasetName, str]] = {
    "ganymede": "49/22-Z01Z",
    "spe_berg": "well_1",
    "volve": "NO_15_9-F-1_C",
    "inner_mongolia": "54-16X",
}
SOURCE_A: Final = "a" * 40
SOURCE_B: Final = "b" * 40
INPUT_PATHS: Final[Mapping[DatasetName, str]] = {
    "ganymede": "ganymede.csv",
    "spe_berg": "dataset_1_well_1.xlsx",
    "volve": "Volve production data.xlsx/Volve production data.xlsx",
    "inner_mongolia": "54-16X.xlsx",
}
TRANSFORM_FIELDS: Final = tuple(sorted((
    "cadence", "shutdown", "raw_target_policy", "bounded_causal_fill",
    "causal_features", "legacy_in_place_log", "separate_log1p_feature",
    "train_input_imputation", "missingness_profile", "ordered_feature_policy",
    "excluded_fields", "dropped_fields", "minimum_rows_per_well",
)))
_MANIFEST_HASH_PATTERN: Final = re.compile(rb',"manifest_hash":"([0-9a-f]{64})"')


def config(configs_dir: Path, dataset: DatasetName, parent: Path) -> DictConfig:
    cfg = load_merged_config(
        configs_dir / "base.yaml",
        configs_dir / "data" / f"{dataset}.yaml",
    )
    raw_path = parent / "raw" / "ganymede.csv" if dataset == "ganymede" else parent / "raw"
    OmegaConf.update(cfg, "data.paths.raw", str(raw_path))
    OmegaConf.update(cfg, "data.paths.processed", str(parent / "processed"))
    return cfg


def _write_input(
    dataset: DatasetName,
    parent: Path,
    suffix: bytes,
) -> bytes:
    return write_synthetic_input(dataset, parent / "raw" / INPUT_PATHS[dataset], suffix)


def invoke_preprocessor(
    dataset: DatasetName,
    cfg: DictConfig,
) -> Mapping[str, object]:
    match dataset:
        case "ganymede":
            from offshore_dl.data.preprocess_ganymede import preprocess_ganymede

            return preprocess_ganymede(cfg)
        case "spe_berg":
            from offshore_dl.data.preprocess_spe_berg import preprocess_spe_berg

            return preprocess_spe_berg(cfg)
        case "volve":
            from offshore_dl.data.preprocess_volve import preprocess_volve

            return preprocess_volve(cfg)
        case "inner_mongolia":
            from offshore_dl.data.preprocess_inner_mongolia import (
                preprocess_inner_mongolia,
            )

            return preprocess_inner_mongolia(cfg)


def output_path(parent: Path, dataset: DatasetName) -> Path:
    safe_well = SELECTED_WELLS[dataset].replace("/", "_")
    return parent / "processed" / f"{safe_well}.parquet"


def run_synthetic(
    configs_dir: Path,
    parent: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
    *,
    source_commit: str = SOURCE_A,
    input_suffix: bytes = b"",
    max_gap: int = 7,
) -> tuple[bytes, bytes]:
    cfg = config(configs_dir, dataset, parent)
    well = SELECTED_WELLS[dataset]
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy",
        {
            "allowed_modes": ["multi_well", "per_well"],
            "mode": "multi_well",
            "eligible_wells": [well],
            "selected_wells": [well],
            "excluded_wells": [],
        },
    )
    OmegaConf.update(cfg, "data.preprocessing_contract.minimum_rows_per_well", 1)
    OmegaConf.update(cfg, "data.preprocessing_contract.bounded_causal_fill.max_gap", max_gap)
    input_bytes = _write_input(dataset, parent, input_suffix)
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", source_commit)
    result = invoke_preprocessor(dataset, cfg)
    manifest_path = parent / "processed" / "preprocessing_manifest.json"
    assert manifest_path.exists()
    manifest_bytes = manifest_path.read_bytes()
    reported_hash = result["manifest_hash"]
    assert isinstance(reported_hash, str)
    assert reported_hash == manifest_hash(manifest_bytes)
    return manifest_bytes, input_bytes


def manifest_hash(data: bytes) -> str:
    match = _MANIFEST_HASH_PATTERN.search(data)
    if match is None:
        raise ValueError("manifest hash field is absent or malformed")
    digest = match.group(1).decode()
    canonical_payload = data[: match.start()] + data[match.end() :]
    assert hashlib.sha256(canonical_payload).hexdigest() == digest
    return digest


def assert_manifest_matches_output(
    data: bytes,
    input_bytes: bytes,
    configs_dir: Path,
    parent: Path,
    dataset: DatasetName,
) -> ManifestInspection:
    value = inspect_manifest(data)
    contract = validate_preprocessing_config(config(configs_dir, dataset, parent))
    policy = contract.forecasting_policy
    assert policy is not None
    assert value.manifest_schema == contract.manifest_schema
    assert value.manifest_schema_version == contract.manifest_schema_version
    assert value.dataset_name == dataset
    assert value.source_commit == SOURCE_A
    assert value.selected_wells == (SELECTED_WELLS[dataset],)
    assert value.mode == "multi_well"
    assert value.preprocessing_schema_version == contract.preprocessing_schema_version
    assert value.preprocessing_profile == contract.preprocessing_profile
    assert value.preprocessing_profile_version == contract.preprocessing_profile_version
    assert value.target_identity == contract.target.identity
    assert value.target_column == contract.target.column
    assert value.target_unit == contract.target.unit
    assert len(value.config_hash) == len(value.config_contract_hash) == 64
    assert value.row_count == 3
    assert value.target_observation_count == 2
    assert value.target_unobserved_count == 1
    assert value.input_count == 1
    assert value.input_identity == policy.input_logical_identity_template.format(well=SELECTED_WELLS[dataset])
    assert value.input_sha256 == hashlib.sha256(input_bytes).hexdigest()
    assert value.input_byte_count == len(input_bytes)
    emitted_rows, emitted_columns = inspect_parquet(output_path(parent, dataset))
    assert value.output_count == 1
    assert value.output_identity == SELECTED_WELLS[dataset]
    assert value.output_columns == emitted_columns
    assert value.output_row_count == emitted_rows == 3
    assert value.output_target_observation_count == 2
    assert value.output_target_unobserved_count == 1
    schema_identity = (
        '[{"feature_schema_hash":"'
        + value.output_feature_schema_hash
        + '","logical_identity":"'
        + value.output_identity
        + '"}]'
    )
    expected_schema_hash = hashlib.sha256(schema_identity.encode()).hexdigest()
    assert value.ordered_feature_schema_hash == expected_schema_hash
    assert value.ema_adjust is False
    assert value.fill_causal is True
    assert value.separate_log_enabled is policy.separate_log1p_enabled
    assert value.transform_fields == TRANSFORM_FIELDS
    decoded = data.decode()
    assert str(parent.parent) not in decoded and all(token not in decoded for token in ("timestamp", "process_id", "created_at"))
    assert "NaN" not in decoded and "Infinity" not in decoded
    return value
