from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Final, NamedTuple, Never, TypeAlias

from offshore_dl.data.forecasting_target_scale import TargetLogPolicySpec, validate_target_log_policy

JsonPrimitive: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonPrimitive | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]


class ContractValidators(NamedTuple):
    fail: Callable[[str, str, str], Never]
    object: Callable[[JsonValue | None, str, frozenset[str]], JsonObject]
    text: Callable[[JsonValue | None, str], str]
    integer: Callable[[JsonValue | None, str], int]
    number: Callable[[JsonValue | None, str], float]
    strings: Callable[[JsonValue | None, str], tuple[str, ...]]

FORECASTING_CONTRACT_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "causal_features", "legacy_in_place_log", "separate_log1p_feature",
        "well_policy", "input_policy", "minimum_rows_per_well",
    }
)
TRANSFORM_FIELDS: Final[tuple[str, ...]] = (
    "cadence", "shutdown", "raw_target_policy", "bounded_causal_fill",
    "causal_features", "legacy_in_place_log", "separate_log1p_feature",
    "train_input_imputation", "missingness_profile", "ordered_feature_policy",
    "excluded_fields", "dropped_fields", "minimum_rows_per_well",
)


@dataclass(frozen=True, slots=True)
class ForecastingPreprocessingPolicy:
    ema_columns: tuple[str, ...]
    ema_windows: tuple[int, ...]
    ema_adjust: bool
    ema_minimum_periods: int
    rate_of_change_columns: tuple[str, ...]
    rate_of_change_periods: int
    bounded_causal_fill_limit: int
    legacy_log_columns: tuple[str, ...]
    legacy_log_epsilon: float
    separate_log1p_enabled: bool
    separate_log1p_source: str | None
    separate_log1p_output: str | None
    separate_log1p_epsilon: float
    allowed_modes: tuple[str, ...]
    mode: str
    eligible_wells: tuple[str, ...]
    selected_wells: tuple[str, ...]
    excluded_wells: tuple[str, ...]
    input_format: str
    input_logical_identity_template: str
    input_path_template: str
    shutdown_threshold: float
    shutdown_minimum_samples: int
    dropped_fields: tuple[str, ...]
    minimum_rows_per_well: int


def _optional_text(
    value: JsonValue | None,
    field: str,
    validators: ContractValidators,
) -> str | None:
    if value is None:
        return None
    return validators.text(value, field)


def _positive_number(
    value: JsonValue | None,
    field: str,
    validators: ContractValidators,
) -> float:
    if (result := validators.number(value, field)) <= 0.0:
        validators.fail("invalid_number", field, "expected positive finite number")
    return result


def _boolean(value: JsonValue | None, field: str, validators: ContractValidators) -> bool:
    if type(value) is not bool:
        validators.fail("invalid_type", field, "expected boolean")
    return value


def _required_strings(
    value: JsonValue | None,
    field: str,
    validators: ContractValidators,
) -> tuple[str, ...]:
    result = validators.strings(value, field)
    if not result:
        validators.fail("empty", field, "expected at least one value")
    return result


def _integers(
    value: JsonValue | None,
    field: str,
    validators: ContractValidators,
) -> tuple[int, ...]:
    if not isinstance(value, list):
        validators.fail("invalid_type", field, "expected integer list")
    result = tuple(validators.integer(item, field) for item in value)
    if not result or len(set(result)) != len(result) or tuple(sorted(result)) != result:
        validators.fail("invalid_windows", field, "expected unique ascending positive integers")
    return result


def _parse_features(node: JsonObject, validators: ContractValidators) -> tuple[
    tuple[str, ...],
    tuple[int, ...],
    bool,
    int,
    tuple[str, ...],
    int,
]:
    features = validators.object(
        node.get("causal_features"),
        "causal_features",
        frozenset({"ema", "rate_of_change"}),
    )
    ema = validators.object(
        features.get("ema"),
        "causal_features.ema",
        frozenset({"columns", "windows", "adjust", "minimum_periods"}),
    )
    roc = validators.object(
        features.get("rate_of_change"),
        "causal_features.rate_of_change",
        frozenset({"columns", "periods", "causal"}),
    )
    ema_columns = _required_strings(ema.get("columns"), "causal_features.ema.columns", validators)
    roc_columns = _required_strings(
        roc.get("columns"), "causal_features.rate_of_change.columns", validators
    )
    if roc_columns != ema_columns:
        validators.fail("feature_mismatch", "causal_features.rate_of_change.columns", "must equal EMA columns")
    if not _boolean(roc.get("causal"), "causal_features.rate_of_change.causal", validators):
        validators.fail("invalid_policy", "causal_features.rate_of_change.causal", "expected true")
    adjust = _boolean(ema.get("adjust"), "causal_features.ema.adjust", validators)
    if adjust:
        validators.fail("invalid_policy", "causal_features.ema.adjust", "expected false")
    return (
        ema_columns,
        _integers(ema.get("windows"), "causal_features.ema.windows", validators),
        adjust,
        validators.integer(ema.get("minimum_periods"), "causal_features.ema.minimum_periods"),
        roc_columns,
        validators.integer(roc.get("periods"), "causal_features.rate_of_change.periods"),
    )


def _parse_log_policies(
    node: JsonObject,
    target_column: str,
    validators: ContractValidators,
) -> tuple[tuple[str, ...], float, bool, str | None, str | None, float]:
    legacy = validators.object(
        node.get("legacy_in_place_log"),
        "legacy_in_place_log",
        frozenset({"columns", "epsilon"}),
    )
    separate = validators.object(
        node.get("separate_log1p_feature"),
        "separate_log1p_feature",
        frozenset({"enabled", "source_column", "output_column", "epsilon"}),
    )
    enabled = _boolean(separate.get("enabled"), "separate_log1p_feature.enabled", validators)
    source = _optional_text(
        separate.get("source_column"), "separate_log1p_feature.source_column", validators
    )
    output = _optional_text(
        separate.get("output_column"), "separate_log1p_feature.output_column", validators
    )
    legacy_columns = validators.strings(
        legacy.get("columns"),
        "legacy_in_place_log.columns",
    )
    validate_target_log_policy(
        TargetLogPolicySpec(target_column, legacy_columns, enabled, source, output),
        validators.fail,
    )
    return (
        legacy_columns,
        _positive_number(legacy.get("epsilon"), "legacy_in_place_log.epsilon", validators),
        enabled,
        source,
        output,
        _positive_number(separate.get("epsilon"), "separate_log1p_feature.epsilon", validators),
    )


def _parse_wells(
    node: JsonObject,
    validators: ContractValidators,
) -> tuple[tuple[str, ...], str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    wells = validators.object(
        node.get("well_policy"),
        "well_policy",
        frozenset(
            {"allowed_modes", "mode", "eligible_wells", "selected_wells", "excluded_wells"}
        ),
    )
    allowed = _required_strings(wells.get("allowed_modes"), "well_policy.allowed_modes", validators)
    if allowed != ("multi_well", "per_well"):
        validators.fail("allowed_modes", "well_policy.allowed_modes", "expected multi_well then per_well")
    mode = validators.text(wells.get("mode"), "well_policy.mode")
    if mode not in allowed:
        validators.fail("unknown_mode", "well_policy.mode", f"expected one of {list(allowed)}")
    eligible = _required_strings(wells.get("eligible_wells"), "well_policy.eligible_wells", validators)
    selected = _required_strings(wells.get("selected_wells"), "well_policy.selected_wells", validators)
    excluded = validators.strings(wells.get("excluded_wells"), "well_policy.excluded_wells")
    unknown = sorted(set(selected) - set(eligible))
    if unknown:
        validators.fail("unknown_well", "well_policy.selected_wells", f"unknown={unknown}")
    if set(eligible) & set(excluded) or set(selected) & set(excluded):
        validators.fail("excluded_well", "well_policy", "eligible and selected wells must not be excluded")
    if mode == "per_well" and len(selected) != 1:
        validators.fail("well_count", "well_policy.selected_wells", "per_well requires exactly one well")
    return allowed, mode, eligible, selected, excluded


def parse_forecasting_preprocessing_policy(
    node: JsonObject,
    target_column: str,
    validators: ContractValidators,
) -> ForecastingPreprocessingPolicy:
    features = _parse_features(node, validators)
    logs = _parse_log_policies(node, target_column, validators)
    wells = _parse_wells(node, validators)
    input_policy = validators.object(
        node.get("input_policy"),
        "input_policy",
        frozenset({"format", "logical_identity_template", "path_template"}),
    )
    input_format = validators.text(input_policy.get("format"), "input_policy.format")
    if input_format not in {"csv", "xlsx"}:
        validators.fail("input_format", "input_policy.format", "expected csv or xlsx")
    identity = validators.text(
        input_policy.get("logical_identity_template"),
        "input_policy.logical_identity_template",
    )
    path_template = validators.text(input_policy.get("path_template"), "input_policy.path_template")
    if identity.startswith("/") or path_template.startswith("/") or ".." in path_template:
        validators.fail("host_path", "input_policy", "expected host-independent relative identity")
    fill = validators.object(
        node.get("bounded_causal_fill"),
        "bounded_causal_fill",
        frozenset({"method", "max_gap", "gap_unit", "causal", "leading_gap_policy"}),
    )
    shutdown = validators.object(
        node.get("shutdown"),
        "shutdown",
        frozenset({"applicability", "column", "threshold", "minimum_consecutive_samples", "emitted_mask", "reason"}),
    )
    return ForecastingPreprocessingPolicy(
        *features,
        validators.integer(fill.get("max_gap"), "bounded_causal_fill.max_gap"),
        *logs,
        *wells,
        input_format,
        identity,
        path_template,
        validators.number(shutdown.get("threshold"), "shutdown.threshold"),
        validators.integer(shutdown.get("minimum_consecutive_samples"), "shutdown.minimum_consecutive_samples"),
        validators.strings(node.get("dropped_fields"), "dropped_fields"),
        validators.integer(node.get("minimum_rows_per_well"), "minimum_rows_per_well"),
    )
