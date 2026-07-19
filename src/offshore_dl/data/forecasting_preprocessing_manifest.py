from __future__ import annotations

import hashlib
import os
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Never, Protocol, runtime_checkable

from omegaconf import DictConfig

from offshore_dl.data.feature_schema import FeatureSchemaSpec, build_feature_schema
from offshore_dl.data.forecasting_preprocessing_policy import (
    ForecastingPreprocessingPolicy,
    JsonObject,
    JsonValue,
    TRANSFORM_FIELDS,
)
from offshore_dl.data.preprocessing_schema import (
    PreprocessingContract,
    PreprocessingContractError,
    PreprocessingManifest,
    digest_canonical_payload,
    validate_preprocessing_config,
)

SOURCE_COMMIT_ENV: Final = "OFFSHORE_DL_SOURCE_COMMIT"
MANIFEST_FILENAME: Final = "preprocessing_manifest.json"


@runtime_checkable
class _TargetFrame(Protocol):
    def __getitem__(self, column: str) -> object: ...


@runtime_checkable
class _CountableTarget(Protocol):
    def count(self) -> int: ...


@runtime_checkable
class _StringColumnNames(Protocol):
    def __iter__(self) -> Iterator[str]: ...


@dataclass(frozen=True, slots=True)
class ForecastingPreprocessingRun:
    contract: PreprocessingContract
    policy: ForecastingPreprocessingPolicy
    source_commit: str
    config_hash: str
    transform_parameters: JsonObject


@dataclass(frozen=True, slots=True)
class InputArtifact:
    logical_identity: str
    sha256: str
    byte_count: int


@dataclass(frozen=True, slots=True)
class OutputSummarySpec:
    logical_identity: str
    ordered_columns: tuple[str, ...]
    row_count: int
    target_observation_count: int


@dataclass(frozen=True, slots=True)
class OutputSummary:
    logical_identity: str
    ordered_columns: tuple[str, ...]
    feature_schema_hash: str
    row_count: int
    target_observation_count: int
    target_unobserved_count: int


@dataclass(frozen=True, slots=True)
class ManifestArtifacts:
    inputs: tuple[InputArtifact, ...]
    outputs: tuple[OutputSummary, ...]


def _fail(code: str, field: str, detail: str) -> Never:
    raise PreprocessingContractError(code, field, detail)


def _logical_identity(value: str, field: str) -> str:
    if not value or value.strip() != value:
        _fail("invalid_text", field, "expected non-empty canonical text")
    if value.startswith("/") or "\\" in value or ".." in value.split("/"):
        _fail("host_path", field, "expected a host-independent logical identity")
    return value


def _source_commit() -> str:
    value = os.environ.get(SOURCE_COMMIT_ENV)
    if value is None:
        repository = Path(__file__).resolve().parents[3]
        try:
            completed = subprocess.run(
                ["git", "-C", str(repository), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise PreprocessingContractError(
                "source_commit",
                SOURCE_COMMIT_ENV,
                "set an explicit source commit when Git identity is unavailable",
            ) from error
        value = completed.stdout.strip()
    if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value) is None:
        _fail("source_commit", SOURCE_COMMIT_ENV, "expected a lowercase Git object ID")
    return value


def prepare_forecasting_preprocessing_run(
    config: DictConfig,
) -> ForecastingPreprocessingRun:
    contract = validate_preprocessing_config(config)
    policy = contract.forecasting_policy
    if policy is None:
        _fail("task", "data.task", "expected forecasting preprocessing policy")
    transform_parameters = {
        field: contract.preprocessing_node[field] for field in TRANSFORM_FIELDS
    }
    return ForecastingPreprocessingRun(
        contract,
        policy,
        _source_commit(),
        digest_canonical_payload({"dataset_name": contract.dataset_name, "preprocessing_contract_hash": contract.contract_hash}),
        transform_parameters,
    )


def digest_input_file(logical_identity: str, path: Path) -> InputArtifact:
    identity = _logical_identity(logical_identity, "inputs.logical_identity")
    content = path.read_bytes()
    return InputArtifact(identity, hashlib.sha256(content).hexdigest(), len(content))


def count_observed_targets(frame: object, target_column: str) -> int:
    if not isinstance(frame, _TargetFrame):
        _fail("target_count", "outputs.target", "expected an indexed frame")
    value = frame[target_column]
    if not isinstance(value, _CountableTarget):
        _fail("target_count", "outputs.target", "expected a countable target series")
    return int(value.count())


def ordered_output_columns(value: object) -> tuple[str, ...]:
    if not isinstance(value, _StringColumnNames):
        _fail("output_schema", "outputs.ordered_columns", "expected iterable columns")
    columns = tuple(value)
    if any(type(column) is not str for column in columns):
        _fail("output_schema", "outputs.ordered_columns", "expected string columns")
    return columns


def summarize_preprocessing_output(
    run: ForecastingPreprocessingRun,
    spec: OutputSummarySpec,
) -> OutputSummary:
    identity = _logical_identity(spec.logical_identity, "outputs.logical_identity")
    columns = spec.ordered_columns
    if not columns or len(set(columns)) != len(columns):
        _fail("output_schema", "outputs.ordered_columns", "expected unique columns")
    if spec.row_count < 1:
        _fail("row_count", "outputs.row_count", "expected at least one output row")
    if not 0 <= spec.target_observation_count <= spec.row_count:
        _fail("target_count", "outputs.target_observation_count", "expected count within output rows")
    schema = build_feature_schema(
        FeatureSchemaSpec(
            base_feature_names=columns,
            missing_indicator_features=(),
            absent_indicator_features=(),
            target_identity=run.contract.target.identity,
            target_unit=run.contract.target.unit,
            preprocessing_schema_version=run.contract.preprocessing_schema_version,
            preprocessing_profile=run.contract.preprocessing_profile,
            preprocessing_profile_version=run.contract.preprocessing_profile_version,
            missingness_profile=run.contract.missingness_profile.name,
            missingness_profile_version=run.contract.missingness_profile.version,
            imputation_policy=run.contract.imputation_policy,
            model_input_shape=(len(columns),),
        )
    )
    return OutputSummary(
        identity,
        columns,
        schema.feature_schema_hash,
        spec.row_count,
        spec.target_observation_count,
        spec.row_count - spec.target_observation_count,
    )


def build_forecasting_preprocessing_manifest(
    run: ForecastingPreprocessingRun,
    artifacts: ManifestArtifacts,
) -> PreprocessingManifest:
    if not artifacts.inputs or not artifacts.outputs:
        _fail("empty_artifacts", "artifacts", "expected inputs and outputs")
    input_ids = tuple(item.logical_identity for item in artifacts.inputs)
    output_ids = tuple(item.logical_identity for item in artifacts.outputs)
    if len(set(input_ids)) != len(input_ids) or len(set(output_ids)) != len(output_ids):
        _fail("duplicate_identity", "artifacts", "logical identities must be unique")
    if set(output_ids) != set(run.policy.selected_wells):
        _fail("output_wells", "outputs", "outputs must match selected wells exactly")
    inputs: list[JsonValue] = [
        {
            "logical_identity": item.logical_identity,
            "sha256": item.sha256,
            "byte_count": item.byte_count,
        }
        for item in artifacts.inputs
    ]
    outputs: list[JsonValue] = [
        {
            "logical_identity": item.logical_identity,
            "ordered_columns": list(item.ordered_columns),
            "feature_schema_hash": item.feature_schema_hash,
            "row_count": item.row_count,
            "target_observation_count": item.target_observation_count,
            "target_unobserved_count": item.target_unobserved_count,
        }
        for item in artifacts.outputs
    ]
    schema_identity: list[JsonValue] = [
        {
            "logical_identity": item.logical_identity,
            "feature_schema_hash": item.feature_schema_hash,
        }
        for item in artifacts.outputs
    ]
    payload: JsonObject = {
        "manifest_schema": run.contract.manifest_schema,
        "manifest_schema_version": run.contract.manifest_schema_version,
        "dataset_name": run.contract.dataset_name,
        "preprocessing_schema_version": run.contract.preprocessing_schema_version,
        "preprocessing_profile": run.contract.preprocessing_profile,
        "preprocessing_profile_version": run.contract.preprocessing_profile_version,
        "target_identity": run.contract.target.identity,
        "target_column": run.contract.target.column,
        "target_unit": run.contract.target.unit,
        "source_commit": run.source_commit,
        "config_hash": run.config_hash,
        "config_contract_hash": run.contract.contract_hash,
        "inputs": inputs,
        "output_schema": outputs,
        "ordered_feature_schema_hash": digest_canonical_payload(schema_identity),
        "mode": run.policy.mode,
        "selected_wells": list(run.policy.selected_wells),
        "transform_parameters": run.transform_parameters,
        "row_count": sum(item.row_count for item in artifacts.outputs),
        "target_observation_count": sum(
            item.target_observation_count for item in artifacts.outputs
        ),
        "target_unobserved_count": sum(
            item.target_unobserved_count for item in artifacts.outputs
        ),
    }
    return PreprocessingManifest(payload, digest_canonical_payload(payload))


def write_forecasting_preprocessing_manifest(
    output_directory: Path,
    manifest: PreprocessingManifest,
) -> Path:
    path = output_directory / MANIFEST_FILENAME
    _ = path.write_text(manifest.canonical_json(), encoding="utf-8")
    return path
