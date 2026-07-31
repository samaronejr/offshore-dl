"""Pure preprocessing configuration, imputation, and manifest contracts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum, unique
from typing import Final, NamedTuple, Never, assert_never

import numpy as np
import numpy.typing as npt
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data import forecasting_preprocessing_policy as forecasting_policy
from offshore_dl.data.feature_schema import (
    ALL_MISSING_REASON,
    IMPUTATION_POLICY,
    FeatureSchemaContractError,
    FittedInputImputer,
    ImputationBatch as ImputationBatch,
    ImputationFitSpec as ImputationFitSpec,
    fit_train_input_imputer as fit_train_input_imputer,
)
from offshore_dl.data.forecasting_preprocessing_policy import JsonObject, JsonPrimitive, JsonValue

PreprocessingContractError = FeatureSchemaContractError

PREPROCESSING_SCHEMA_VERSION: Final = 1
PREPROCESSING_MANIFEST_SCHEMA: Final = "offshore_dl.preprocessing_manifest"
PREPROCESSING_MANIFEST_SCHEMA_VERSION: Final = 1

@unique
class TargetKind(StrEnum):
    CLASSIFICATION = "classification"
    PHYSICAL_QUANTITY = "physical_quantity"


@unique
class ShutdownApplicability(StrEnum):
    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"


TargetContract = NamedTuple("TargetContract", [("identity", str), ("column", str), ("kind", TargetKind), ("unit", str | None), ("semantics", str)])
MissingnessProfile = NamedTuple("MissingnessProfile", [("name", str), ("version", int), ("missing_indicator_suffix", str), ("absent_indicator_suffix", str)])

_GOVERNED_TARGETS: Final[Mapping[str, TargetContract]] = {
    "3w": TargetContract("3w_event_class", "class", TargetKind.CLASSIFICATION, None, "categorical operating-state and fault-event class labels 0-9"),
    "ganymede": TargetContract("allocated_gas_volume_mmscf_daily", "ALLOC_GAS_VOL_MMSCF", TargetKind.PHYSICAL_QUANTITY, "MMSCF/day", "daily allocated gas production rate"),
    "spe_berg": TargetContract("gas_volume_mmscf_daily", "Gas_Volume_MMscf", TargetKind.PHYSICAL_QUANTITY, "MMscf/day", "daily gas production volume"),
    "volve": TargetContract("bore_oil_volume_sm3_daily", "BORE_OIL_VOL", TargetKind.PHYSICAL_QUANTITY, "Sm3/day", "daily bore oil production volume"),
    "inner_mongolia": TargetContract("daily_gas_volume_1e4m3", "daily_gas_volume_1e4m3", TargetKind.PHYSICAL_QUANTITY, "10^4 m3/day", "daily natural gas production volume"),
}


@dataclass(frozen=True, slots=True)
class PreprocessingContract:
    dataset_name: str
    preprocessing_schema_version: int
    preprocessing_profile: str
    preprocessing_profile_version: int
    target: TargetContract
    missingness_profile: MissingnessProfile
    imputation_policy: str
    manifest_schema: str
    manifest_schema_version: int
    preprocessing_node: JsonObject
    forecasting_policy: forecasting_policy.ForecastingPreprocessingPolicy | None
    contract_hash: str


TargetObservationMetadata = NamedTuple("TargetObservationMetadata", [("observed_target_mask", tuple[bool, ...]), ("observed_count", int), ("excluded_count", int)])


@dataclass(frozen=True, slots=True)
class PreprocessingManifest:
    payload: JsonObject
    manifest_hash: str

    def to_payload(self) -> JsonObject:
        return {**self.payload, "manifest_hash": self.manifest_hash}

    def canonical_json(self) -> str:
        return json.dumps(self.to_payload(), allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


_CONTRACT_FIELDS: Final[frozenset[str]] = frozenset({"preprocessing_schema_version", "preprocessing_profile", "target", "cadence", "shutdown", "raw_target_policy", "bounded_causal_fill", "train_input_imputation", "missingness_profile", "ordered_feature_policy", "excluded_fields", "dropped_fields", "manifest"})


def _fail(code: str, field: str, detail: str) -> Never:
    raise PreprocessingContractError(code, field, detail)


def digest_canonical_payload(payload: JsonObject | list[JsonValue]) -> str:
    return hashlib.sha256(json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def _object(value: JsonValue | None, field: str, fields: frozenset[str]) -> JsonObject:
    if not isinstance(value, dict):
        _fail("invalid_type", field, "expected object")
    missing, additional = fields - value.keys(), value.keys() - fields
    if missing or additional:
        _fail("fields", field, f"missing={sorted(missing)} additional={sorted(additional)}")
    return value


def _text(value: JsonValue | None, field: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        _fail("invalid_text", field, "expected non-empty canonical text")
    return value


def _integer(value: JsonValue | None, field: str) -> int:
    if type(value) is not int or value < 1:
        _fail("invalid_integer", field, "expected positive integer")
    return value


def _number(value: JsonValue | None, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        _fail("invalid_number", field, "expected finite number")
    return float(value)


def _expect(value: JsonValue | None, expected: JsonPrimitive, field: str) -> None:
    if value != expected or type(value) is not type(expected):
        _fail("invalid_policy", field, f"expected {expected!r}")


def _strings(value: JsonValue | None, field: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        _fail("invalid_type", field, "expected string list")
    result = tuple(_text(item, field) for item in value)
    if len(set(result)) != len(result):
        _fail("duplicate_field", field, "expected unique fields")
    return result


def _exact_policy(node: JsonObject, name: str, expected: Mapping[str, JsonPrimitive]) -> None:
    value = _object(node.get(name), name, frozenset(expected))
    for field, required in expected.items():
        _expect(value.get(field), required, f"{name}.{field}")


def _target(node: JsonObject) -> TargetContract:
    fields = frozenset({"identity", "column", "kind", "unit", "semantics"})
    value = _object(node.get("target"), "target", fields)
    try:
        kind = TargetKind(_text(value.get("kind"), "target.kind"))
    except ValueError as error:
        raise PreprocessingContractError("unknown_variant", "target.kind", str(error)) from error
    unit_value = value.get("unit")
    match kind:
        case TargetKind.CLASSIFICATION:
            _expect(unit_value, None, "target.unit")
            unit = None
        case TargetKind.PHYSICAL_QUANTITY:
            unit = _text(unit_value, "target.unit")
        case unreachable:
            assert_never(unreachable)
    return TargetContract(
        _text(value.get("identity"), "target.identity"),
        _text(value.get("column"), "target.column"),
        kind,
        unit,
        _text(value.get("semantics"), "target.semantics"),
    )


def _validate_policies(node: JsonObject, target: TargetContract) -> tuple[MissingnessProfile, str, str, int]:
    cadence = _object(node.get("cadence"), "cadence", frozenset({"interval", "unit", "resampling"}))
    _integer(cadence.get("interval"), "cadence.interval")
    _text(cadence.get("unit"), "cadence.unit")
    _text(cadence.get("resampling"), "cadence.resampling")
    shutdown = _object(node.get("shutdown"), "shutdown", frozenset({"applicability", "column", "threshold", "minimum_consecutive_samples", "emitted_mask", "reason"}))
    try:
        applicability = ShutdownApplicability(_text(shutdown.get("applicability"), "shutdown.applicability"))
    except ValueError as error:
        raise PreprocessingContractError("unknown_variant", "shutdown.applicability", str(error)) from error
    match applicability:
        case ShutdownApplicability.APPLICABLE:
            if _text(shutdown.get("column"), "shutdown.column") != target.column:
                _fail("target_mismatch", "shutdown.column", "must equal target column")
            _number(shutdown.get("threshold"), "shutdown.threshold")
            _integer(shutdown.get("minimum_consecutive_samples"), "shutdown.minimum_consecutive_samples")
            _expect(shutdown.get("emitted_mask"), "is_shutdown", "shutdown.emitted_mask")
            _expect(shutdown.get("reason"), None, "shutdown.reason")
        case ShutdownApplicability.NOT_APPLICABLE:
            for field in ("column", "threshold", "minimum_consecutive_samples", "emitted_mask"):
                _expect(shutdown.get(field), None, f"shutdown.{field}")
            _text(shutdown.get("reason"), "shutdown.reason")
        case unreachable:
            assert_never(unreachable)
    _exact_policy(node, "raw_target_policy", {"preserve": True, "impute": False, "observed_mask": "observed_target_mask", "unobserved_action": "exclude_from_loss_and_evaluation"})
    fill = _object(node.get("bounded_causal_fill"), "bounded_causal_fill", frozenset({"method", "max_gap", "gap_unit", "causal", "leading_gap_policy"}))
    for field, expected in (("method", "forward_fill"), ("causal", True), ("leading_gap_policy", "preserve_missing")):
        _expect(fill.get(field), expected, f"bounded_causal_fill.{field}")
    _integer(fill.get("max_gap"), "bounded_causal_fill.max_gap")
    _text(fill.get("gap_unit"), "bounded_causal_fill.gap_unit")
    imputation = _object(node.get("train_input_imputation"), "train_input_imputation", frozenset({"strategy", "fit_scope", "all_missing_fallback", "fallback_requires_indicator", "fallback_reason", "preserve_measured_zero"}))
    for field, expected in (("strategy", "median_finite_observed"), ("fit_scope", "training_split_only"), ("fallback_reason", ALL_MISSING_REASON)):
        _expect(imputation.get(field), expected, f"train_input_imputation.{field}")
    if _number(imputation.get("all_missing_fallback"), "train_input_imputation.all_missing_fallback") != 0.0:
        _fail("invalid_policy", "train_input_imputation.all_missing_fallback", "expected 0.0")
    for field in ("fallback_requires_indicator", "preserve_measured_zero"):
        _expect(imputation.get(field), True, f"train_input_imputation.{field}")
    missingness = _object(node.get("missingness_profile"), "missingness_profile", frozenset({"name", "version", "emit_missing_indicator", "emit_absent_indicator", "missing_indicator_suffix", "absent_indicator_suffix"}))
    for field in ("emit_missing_indicator", "emit_absent_indicator"):
        _expect(missingness.get(field), True, f"missingness_profile.{field}")
    profile = MissingnessProfile(_text(missingness.get("name"), "missingness_profile.name"), _integer(missingness.get("version"), "missingness_profile.version"), _text(missingness.get("missing_indicator_suffix"), "missingness_profile.missing_indicator_suffix"), _text(missingness.get("absent_indicator_suffix"), "missingness_profile.absent_indicator_suffix"))
    ordered = _object(node.get("ordered_feature_policy"), "ordered_feature_policy", frozenset({"name", "version", "include_missing_indicators", "include_absent_indicators", "generated_indicators_in_schema"}))
    _expect(ordered.get("name"), "base_then_missing_then_absent", "ordered_feature_policy.name")
    _integer(ordered.get("version"), "ordered_feature_policy.version")
    for field in ("include_missing_indicators", "include_absent_indicators", "generated_indicators_in_schema"):
        _expect(ordered.get(field), True, f"ordered_feature_policy.{field}")
    _exact_policy(node, "manifest", {"schema": PREPROCESSING_MANIFEST_SCHEMA, "version": PREPROCESSING_MANIFEST_SCHEMA_VERSION, "deterministic_encoding": "canonical_json_sha256"})
    _strings(node.get("excluded_fields"), "excluded_fields")
    _strings(node.get("dropped_fields"), "dropped_fields")
    return profile, IMPUTATION_POLICY, PREPROCESSING_MANIFEST_SCHEMA, PREPROCESSING_MANIFEST_SCHEMA_VERSION


def validate_preprocessing_config(config: DictConfig) -> PreprocessingContract:
    container = OmegaConf.to_container(config, resolve=True)
    if not isinstance(container, dict):
        _fail("invalid_type", "config", "expected object")
    data_value = container.get("data")
    if not isinstance(data_value, dict):
        _fail("invalid_type", "data", "expected object")
    data: JsonObject = data_value
    dataset_name = _text(data.get("name"), "data.name")
    fields: frozenset[str] = _CONTRACT_FIELDS | (forecasting_policy.FORECASTING_CONTRACT_FIELDS if dataset_name != "3w" else frozenset[str]())
    node = _object(data.get("preprocessing_contract"), "preprocessing_contract", fields)
    version = _integer(node.get("preprocessing_schema_version"), "preprocessing_schema_version")
    if version != PREPROCESSING_SCHEMA_VERSION:
        _fail("unsupported_version", "preprocessing_schema_version", "expected 1")
    profile_node = _object(node.get("preprocessing_profile"), "preprocessing_profile", frozenset({"name", "version"}))
    target = _target(node)
    governed_target = _GOVERNED_TARGETS.get(dataset_name)
    if governed_target is None:
        _fail("unknown_dataset", "data.name", "expected governed dataset")
    if target != governed_target:
        _fail("governed_target", "target", f"must match pinned contract for {dataset_name}")
    declared_target = data.get("label_column") if target.kind is TargetKind.CLASSIFICATION else data.get("target_column")
    if target.column != declared_target:
        _fail("target_mismatch", "target.column", "must match dataset target declaration")
    task = _text(data.get("task"), "data.task")
    expected_kind = {"classification": TargetKind.CLASSIFICATION, "forecasting": TargetKind.PHYSICAL_QUANTITY}.get(task)
    if expected_kind is None:
        _fail("task", "data.task", f"unsupported {task!r}")
    if target.kind is not expected_kind:
        _fail("target_kind", "target.kind", "must match dataset task")
    missingness, imputation, manifest_schema, manifest_version = _validate_policies(node, target)
    validators = forecasting_policy.ContractValidators(_fail, _object, _text, _integer, _number, _strings)
    policy = None if dataset_name == "3w" else forecasting_policy.parse_forecasting_preprocessing_policy(node, target.column, dataset_name, validators)
    return PreprocessingContract(dataset_name, version, _text(profile_node.get("name"), "preprocessing_profile.name"), _integer(profile_node.get("version"), "preprocessing_profile.version"), target, missingness, imputation, manifest_schema, manifest_version, node, policy, digest_canonical_payload(node))


def build_target_observation_metadata(targets: npt.NDArray[np.float64]) -> TargetObservationMetadata:
    values = np.asarray(targets)
    if values.ndim == 0 or values.shape[0] == 0:
        _fail("shape", "targets", "expected one or more target rows")
    observed = np.all(np.isfinite(values.reshape(len(values), -1)), axis=1)
    mask = tuple(bool(value) for value in observed)
    count = int(observed.sum())
    return TargetObservationMetadata(mask, count, len(mask) - count)


def build_preprocessing_manifest(
    contract: PreprocessingContract,
    imputer: FittedInputImputer,
    targets: TargetObservationMetadata,
) -> PreprocessingManifest:
    payload: JsonObject = {
        "manifest_schema": contract.manifest_schema,
        "manifest_schema_version": contract.manifest_schema_version,
        "dataset_name": contract.dataset_name,
        "preprocessing_schema_version": contract.preprocessing_schema_version,
        "preprocessing_profile": contract.preprocessing_profile,
        "preprocessing_profile_version": contract.preprocessing_profile_version,
        "target_identity": contract.target.identity,
        "target_column": contract.target.column,
        "target_unit": contract.target.unit,
        "missingness_profile": contract.missingness_profile.name,
        "missingness_profile_version": contract.missingness_profile.version,
        "imputation_policy": contract.imputation_policy,
        "config_contract_hash": contract.contract_hash,
        "imputation_channels": [
            {"feature_name": channel.feature_name, "fill_value": channel.fill_value, "training_observation_count": channel.training_observation_count, "reason": channel.reason}
            for channel in imputer.channels
        ],
        "observed_target_mask": list(targets.observed_target_mask),
        "target_observation_count": targets.observed_count,
        "target_exclusion_count": targets.excluded_count,
    }
    return PreprocessingManifest(payload, digest_canonical_payload(payload))
