"""Deterministic model-input identity and checkpoint compatibility contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final, NamedTuple, Never, TypeAlias, TypedDict, final

import numpy as np
import numpy.typing as npt

FEATURE_SCHEMA_VERSION: Final = 1
CHECKPOINT_SCHEMA_VERSION: Final = 1
MISSING_INDICATOR_SUFFIX: Final = "__was_missing"
ABSENT_INDICATOR_SUFFIX: Final = "__was_absent"
IMPUTATION_POLICY: Final = "median_finite_observed_training_only"
ALL_MISSING_REASON: Final = "no_training_observation"

CheckpointValue: TypeAlias = str | int | None | list[str] | list[int]
CheckpointMetadata: TypeAlias = dict[str, CheckpointValue]
FloatArray: TypeAlias = npt.NDArray[np.float64]
BoolArray: TypeAlias = npt.NDArray[np.bool_]


class FeatureModelInputKwargs(TypedDict):
    n_vars: int


@final
class FeatureSchemaContractError(Exception):
    __slots__ = ("code", "field", "detail")

    def __init__(self, code: str, field: str, detail: str) -> None:
        super().__init__(f"{code}: {field}: {detail}")
        self.code, self.field, self.detail = code, field, detail


@dataclass(frozen=True, slots=True)
class FeatureSchemaSpec:
    base_feature_names: tuple[str, ...]
    missing_indicator_features: tuple[str, ...]
    absent_indicator_features: tuple[str, ...]
    target_identity: str
    target_unit: str | None
    preprocessing_schema_version: int
    preprocessing_profile: str
    preprocessing_profile_version: int
    missingness_profile: str
    missingness_profile_version: int
    imputation_policy: str
    model_input_shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FeatureSchema:
    ordered_feature_names: tuple[str, ...]
    target_identity: str
    target_unit: str | None
    preprocessing_schema_version: int
    preprocessing_profile: str
    preprocessing_profile_version: int
    missingness_profile: str
    missingness_profile_version: int
    imputation_policy: str
    model_input_shape: tuple[int, ...]
    feature_schema_hash: str

    @property
    def model_input_width(self) -> int:
        return len(self.ordered_feature_names)

    def model_input_kwargs(self) -> FeatureModelInputKwargs:
        return {"n_vars": self.model_input_width}

    def to_payload(self) -> CheckpointMetadata:
        return {**_identity_payload(self), "feature_schema_hash": self.feature_schema_hash}

    def checkpoint_metadata(self) -> CheckpointMetadata:
        return {"checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION, **self.to_payload()}


ImputationBatch = NamedTuple("ImputationBatch", [("values", FloatArray), ("missing_mask", BoolArray), ("absent_mask", BoolArray)])
ImputationFitSpec = NamedTuple("ImputationFitSpec", [("batch", ImputationBatch), ("train_indices", tuple[int, ...]), ("feature_names", tuple[str, ...])])
ChannelImputation = NamedTuple("ChannelImputation", [("feature_name", str), ("fill_value", float), ("training_observation_count", int), ("reason", str | None)])
ImputedInputs = NamedTuple("ImputedInputs", [("values", FloatArray), ("missing_indicators", BoolArray), ("absent_indicators", BoolArray)])


@dataclass(frozen=True, slots=True)
class FittedInputImputer:
    feature_names: tuple[str, ...]
    channels: tuple[ChannelImputation, ...]

    def transform(self, batch: ImputationBatch) -> ImputedInputs:
        values = _validated_batch(batch, len(self.feature_names)).values.astype(np.float64, copy=True)
        marked = batch.missing_mask | batch.absent_mask
        for index, channel in enumerate(self.channels):
            values[marked[:, index], index] = channel.fill_value
        return ImputedInputs(values, batch.missing_mask.copy(), batch.absent_mask.copy())


_COMPARISON_FIELDS: Final = ("ordered_feature_names", "target_identity", "target_unit", "preprocessing_schema_version", "preprocessing_profile", "preprocessing_profile_version", "missingness_profile", "missingness_profile_version", "imputation_policy", "model_input_shape", "feature_schema_version", "checkpoint_schema_version", "feature_schema_hash")
_IDENTITY_FIELDS: Final = tuple(field for field in _COMPARISON_FIELDS if field not in {"feature_schema_hash", "checkpoint_schema_version"})
_METADATA_FIELDS: Final = frozenset(_COMPARISON_FIELDS)


def _fail(code: str, field: str, detail: str) -> Never:
    raise FeatureSchemaContractError(code, field, detail)


def _canonical(payload: Mapping[str, CheckpointValue]) -> str:
    return json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _identity_payload(schema: FeatureSchema) -> CheckpointMetadata:
    return {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "ordered_feature_names": list(schema.ordered_feature_names),
        "target_identity": schema.target_identity,
        "target_unit": schema.target_unit,
        "preprocessing_schema_version": schema.preprocessing_schema_version,
        "preprocessing_profile": schema.preprocessing_profile,
        "preprocessing_profile_version": schema.preprocessing_profile_version,
        "missingness_profile": schema.missingness_profile,
        "missingness_profile_version": schema.missingness_profile_version,
        "imputation_policy": schema.imputation_policy,
        "model_input_shape": list(schema.model_input_shape),
    }


def _digest(payload: Mapping[str, CheckpointValue]) -> str:
    return hashlib.sha256(_canonical(payload).encode()).hexdigest()


def _canonical_names(values: tuple[str, ...], field: str) -> tuple[str, ...]:
    if not values or any(type(value) is not str for value in values) or len(set(values)) != len(values):
        _fail("invalid_feature_names", field, "expected unique non-empty names")
    if any(not value or value.strip() != value for value in values):
        _fail("invalid_feature_names", field, "names must be canonical text")
    return values


def _indicators(
    base: tuple[str, ...], selected: tuple[str, ...], suffix: str, field: str
) -> tuple[str, ...]:
    if len(set(selected)) != len(selected) or not set(selected) <= set(base):
        _fail("invalid_indicator", field, "indicator sources must be unique base features")
    return tuple(f"{name}{suffix}" for name in base if name in set(selected))


def _positive_integer(value: int, field: str) -> int:
    if type(value) is not int or value < 1:
        _fail("invalid_integer", field, "expected positive integer")
    return value


def _canonical_text(value: str, field: str) -> str:
    if not value or value.strip() != value:
        _fail("invalid_text", field, "expected non-empty canonical text")
    return value


def build_feature_schema(spec: FeatureSchemaSpec) -> FeatureSchema:
    base = _canonical_names(spec.base_feature_names, "base_feature_names")
    missing = _indicators(
        base,
        spec.missing_indicator_features,
        MISSING_INDICATOR_SUFFIX,
        "missing_indicator_features",
    )
    absent = _indicators(
        base,
        spec.absent_indicator_features,
        ABSENT_INDICATOR_SUFFIX,
        "absent_indicator_features",
    )
    ordered = base + missing + absent
    if len(set(ordered)) != len(ordered):
        _fail("feature_collision", "ordered_feature_names", "generated names collide")
    shape = tuple(
        _positive_integer(value, "model_input_shape")
        for value in spec.model_input_shape
    )
    if not shape or shape[-1] != len(ordered):
        _fail("shape_mismatch", "model_input_shape", "last dimension must equal feature count")
    schema = FeatureSchema(
        ordered,
        _canonical_text(spec.target_identity, "target_identity"),
        None if spec.target_unit is None else _canonical_text(spec.target_unit, "target_unit"),
        _positive_integer(spec.preprocessing_schema_version, "preprocessing_schema_version"),
        _canonical_text(spec.preprocessing_profile, "preprocessing_profile"),
        _positive_integer(spec.preprocessing_profile_version, "preprocessing_profile_version"),
        _canonical_text(spec.missingness_profile, "missingness_profile"),
        _positive_integer(spec.missingness_profile_version, "missingness_profile_version"),
        _canonical_text(spec.imputation_policy, "imputation_policy"),
        shape,
        "",
    )
    return replace(schema, feature_schema_hash=_digest(_identity_payload(schema)))


def append_feature_schema_channels(
    schema: FeatureSchema,
    *,
    appended_feature_names: tuple[str, ...],
    model_input_shape: tuple[int, ...],
) -> FeatureSchema:
    """Append transformed input channels while preserving schema provenance."""
    appended = _canonical_names(appended_feature_names, "appended_feature_names")
    ordered = schema.ordered_feature_names + appended
    if len(set(ordered)) != len(ordered):
        _fail(
            "feature_collision",
            "appended_feature_names",
            "appended names must be distinct from existing features",
        )
    shape = tuple(
        _positive_integer(value, "model_input_shape") for value in model_input_shape
    )
    if (
        len(shape) != len(schema.model_input_shape)
        or shape[:-1] != schema.model_input_shape[:-1]
    ):
        _fail(
            "shape_mismatch",
            "model_input_shape",
            "appending channels may only change the final input dimension",
        )
    if shape[-1] != len(ordered):
        _fail(
            "shape_mismatch",
            "model_input_shape",
            "last dimension must equal feature count",
        )
    transformed = replace(
        schema,
        ordered_feature_names=ordered,
        model_input_shape=shape,
        feature_schema_hash="",
    )
    return replace(
        transformed,
        feature_schema_hash=_digest(_identity_payload(transformed)),
    )


def _integer_value(value: CheckpointValue, field: str) -> int:
    if type(value) is not int:
        _fail("invalid_type", field, "expected integer")
    return _positive_integer(value, field)


def _text_value(value: CheckpointValue, field: str) -> str:
    if not isinstance(value, str):
        _fail("invalid_type", field, "expected string")
    return _canonical_text(value, field)


def _string_list(value: CheckpointValue, field: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        _fail("invalid_type", field, "expected string list")
    result = [str(item) for item in value]
    _canonical_names(tuple(result), field)
    return result


def _integer_list(value: CheckpointValue, field: str) -> list[int]:
    if not isinstance(value, list) or not all(type(item) is int for item in value):
        _fail("invalid_type", field, "expected integer list")
    result: list[int] = []
    for item in value:
        result.append(_integer_value(item, field))
    return result


def _metadata(value: Mapping[str, CheckpointValue], field: str) -> CheckpointMetadata:
    missing, additional = _METADATA_FIELDS - value.keys(), value.keys() - _METADATA_FIELDS
    if missing or additional:
        _fail("metadata_fields", field, f"missing={sorted(missing)} additional={sorted(additional)}")
    parsed = dict(value)
    for name in ("checkpoint_schema_version", "feature_schema_version", "preprocessing_schema_version", "preprocessing_profile_version", "missingness_profile_version"):
        parsed[name] = _integer_value(value[name], name)
    for name in ("feature_schema_hash", "target_identity", "preprocessing_profile", "missingness_profile", "imputation_policy"):
        parsed[name] = _text_value(value[name], name)
    parsed["target_unit"] = None if value["target_unit"] is None else _text_value(value["target_unit"], "target_unit")
    parsed["ordered_feature_names"] = _string_list(value["ordered_feature_names"], "ordered_feature_names")
    parsed["model_input_shape"] = _integer_list(value["model_input_shape"], "model_input_shape")
    return parsed


def _metadata_identity(metadata: CheckpointMetadata) -> CheckpointMetadata:
    return {field: metadata[field] for field in _IDENTITY_FIELDS}


def normalize_checkpoint_metadata(
    metadata: Mapping[str, CheckpointValue],
) -> CheckpointMetadata:
    parsed = _metadata(metadata, "metadata")
    if parsed["checkpoint_schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        _fail("unsupported_version", "checkpoint_schema_version", "expected 1")
    if parsed["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
        _fail("unsupported_version", "feature_schema_version", "expected 1")
    shape = _integer_list(parsed["model_input_shape"], "model_input_shape")
    names = _string_list(parsed["ordered_feature_names"], "ordered_feature_names")
    if not shape or shape[-1] != len(names):
        _fail("shape_mismatch", "model_input_shape", "last dimension must equal feature count")
    if parsed["feature_schema_hash"] != _digest(_metadata_identity(parsed)):
        _fail("stale_hash", "feature_schema_hash", "hash does not match metadata")
    return parsed


def validate_checkpoint_metadata(
    actual: CheckpointMetadata | None,
    expected: Mapping[str, CheckpointValue],
) -> None:
    if not isinstance(actual, dict):
        _fail("missing_metadata", "metadata", "checkpoint has no feature metadata")
    actual_metadata = normalize_checkpoint_metadata(actual)
    expected_metadata = normalize_checkpoint_metadata(expected)
    for field in _COMPARISON_FIELDS:
        if actual_metadata[field] != expected_metadata[field]:
            _fail("checkpoint_mismatch", field, "actual and expected metadata differ")


def _validated_batch(batch: ImputationBatch, expected_features: int) -> ImputationBatch:
    if batch.values.ndim != 2 or batch.values.shape[1] != expected_features:
        _fail("shape", "values", "expected samples by declared features")
    if batch.missing_mask.shape != batch.values.shape or batch.absent_mask.shape != batch.values.shape:
        _fail("shape", "indicators", "indicator shapes must match values")
    if batch.missing_mask.dtype != np.bool_ or batch.absent_mask.dtype != np.bool_:
        _fail("invalid_type", "indicators", "expected boolean arrays")
    if np.any(batch.missing_mask & batch.absent_mask):
        _fail("overlap", "indicators", "missing and absent states are distinct")
    marked = batch.missing_mask | batch.absent_mask
    if np.any(np.isfinite(batch.values) & marked) or np.any(~np.isfinite(batch.values) & ~marked):
        _fail("state", "indicators", "every nonfinite value needs exactly one indicator")
    return batch


def fit_train_input_imputer(spec: ImputationFitSpec) -> FittedInputImputer:
    names = spec.feature_names
    if not names or len(set(names)) != len(names):
        _fail("feature_names", "feature_names", "expected unique non-empty names")
    batch = _validated_batch(spec.batch, len(names))
    if not spec.train_indices or len(set(spec.train_indices)) != len(spec.train_indices):
        _fail("train_indices", "train_indices", "expected unique training rows")
    if any(type(index) is not int or index < 0 or index >= batch.values.shape[0] for index in spec.train_indices):
        _fail("train_indices", "train_indices", "index outside input rows")
    train = batch.values[np.asarray(spec.train_indices, dtype=np.int64)]
    channels: list[ChannelImputation] = []
    for index, name in enumerate(names):
        observed = train[:, index][np.isfinite(train[:, index])]
        channels.append(ChannelImputation(name, float(np.median(observed)) if observed.size else 0.0, int(observed.size), None if observed.size else ALL_MISSING_REASON))
    return FittedInputImputer(names, tuple(channels))
