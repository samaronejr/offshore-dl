from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Final

from .forecasting_split_identity import ContractValue

_A2_PROFILE: Final = "A2_per_well_robust"
_A3_PROFILE: Final = "A3_log_target"
_SCALER_FIELDS: Final = {"scale_mode", "clip_iqr", "columns"}
_COLUMN_STAT_FIELDS: Final = {
    "center",
    "scale",
    "lower",
    "upper",
    "mean",
    "std",
    "median",
    "iqr",
}
_TARGET_TRANSFORM_FIELDS: Final = {
    "formula",
    "inverse_formula",
    "negative_reconstruction_policy",
    "nonfinite_reconstruction_policy",
    "raw_negative_target_count",
    "fit_indices_count",
    "fit_indices_fingerprint",
    "transform_fit_scope",
}
_PREDICTION_GOVERNANCE_FIELDS: Final = {"negative_before_policy_count"}
_SHA256_PATTERN: Final = re.compile(r"[0-9a-f]{64}")


def _finite_number(value: ContractValue) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def _valid_column_stats(value: ContractValue, clip_iqr: float) -> bool:
    if not isinstance(value, Mapping) or set(value) != _COLUMN_STAT_FIELDS:
        return False
    center = _finite_number(value.get("center"))
    scale = _finite_number(value.get("scale"))
    lower = _finite_number(value.get("lower"))
    upper = _finite_number(value.get("upper"))
    mean = _finite_number(value.get("mean"))
    median = _finite_number(value.get("median"))
    std = _finite_number(value.get("std"))
    iqr = _finite_number(value.get("iqr"))
    if (
        center is None
        or scale is None
        or lower is None
        or upper is None
        or mean is None
        or median is None
        or std is None
        or iqr is None
    ):
        return False
    return (
        scale > 0.0
        and std > 0.0
        and iqr > 0.0
        and lower <= upper
        and math.isclose(center, median, rel_tol=1e-12, abs_tol=1e-12)
        and math.isclose(scale, iqr, rel_tol=1e-12, abs_tol=1e-12)
        and math.isclose(
            lower,
            median - clip_iqr * iqr,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        and math.isclose(
            upper,
            median + clip_iqr * iqr,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    )


def _valid_a2_scaler(value: ContractValue) -> tuple[str, ...] | None:
    if not isinstance(value, Mapping) or set(value) != _SCALER_FIELDS:
        return None
    clip_iqr = _finite_number(value.get("clip_iqr"))
    columns = value.get("columns")
    if (
        value.get("scale_mode") != "robust"
        or clip_iqr is None
        or clip_iqr != 6.0
        or not isinstance(columns, Mapping)
        or not columns
        or not all(columns)
        or not all(_valid_column_stats(stats, clip_iqr) for stats in columns.values())
    ):
        return None
    return tuple(columns)


def _valid_a2_metadata(
    value: ContractValue,
    expected_wells: tuple[str, ...] | None,
) -> bool:
    if not isinstance(value, Mapping) or expected_wells is None:
        return False
    well_order = value.get("well_order")
    scalers = value.get("scalers_by_well")
    scaled_names = value.get("scaled_feature_names")
    input_names = value.get("input_feature_names")
    if (
        not isinstance(well_order, list)
        or not all(isinstance(well, str) and well.strip() for well in well_order)
        or tuple(well_order) != expected_wells
        or not isinstance(scalers, Mapping)
        or tuple(scalers) != expected_wells
        or not isinstance(scaled_names, list)
        or not scaled_names
        or not all(isinstance(name, str) and name.strip() for name in scaled_names)
        or len(set(scaled_names)) != len(scaled_names)
        or not isinstance(input_names, list)
        or not all(isinstance(name, str) and name.strip() for name in input_names)
    ):
        return False
    wells = tuple(well for well in well_order if isinstance(well, str))
    expected_columns = tuple(name for name in scaled_names if isinstance(name, str))
    input_columns = tuple(name for name in input_names if isinstance(name, str))
    if tuple(name for name in input_columns if name in set(expected_columns)) != expected_columns:
        return False
    return all(_valid_a2_scaler(scalers[well]) == expected_columns for well in wells)


def _valid_target_transform(value: ContractValue) -> bool:
    if not isinstance(value, Mapping) or set(value) != _TARGET_TRANSFORM_FIELDS:
        return False
    raw_negative_count = value.get("raw_negative_target_count")
    fit_count = value.get("fit_indices_count")
    fingerprint = value.get("fit_indices_fingerprint")
    return (
        value.get("formula") == "log1p(max(raw,0))"
        and value.get("inverse_formula") == "expm1(log_prediction)"
        and value.get("negative_reconstruction_policy") == "clamp_zero"
        and value.get("nonfinite_reconstruction_policy") == "reject"
        and value.get("transform_fit_scope") == "train_only"
        and isinstance(raw_negative_count, int)
        and not isinstance(raw_negative_count, bool)
        and raw_negative_count >= 0
        and isinstance(fit_count, int)
        and not isinstance(fit_count, bool)
        and fit_count > 0
        and isinstance(fingerprint, str)
        and _SHA256_PATTERN.fullmatch(fingerprint) is not None
    )


def _valid_prediction_governance(value: ContractValue) -> bool:
    if not isinstance(value, Mapping) or set(value) != _PREDICTION_GOVERNANCE_FIELDS:
        return False
    count = value.get("negative_before_policy_count")
    return isinstance(count, int) and not isinstance(count, bool) and count >= 0


def governed_profile_mismatches(
    payload: Mapping[str, ContractValue],
    expected_well_order: Sequence[str] | None = None,
) -> Mapping[str, ContractValue]:
    """Parse governed A2/A3 metadata and return exact boundary mismatches."""
    campaign = payload.get("campaign")
    preprocessing = payload.get("preprocessing_metadata")
    campaign_profile = (
        campaign.get("preprocessing_profile")
        if isinstance(campaign, Mapping)
        else None
    )
    nested_profile = (
        preprocessing.get("preprocessing_profile")
        if isinstance(preprocessing, Mapping)
        else None
    )
    top_profile = payload.get("preprocessing_profile")
    governed_profiles = {_A2_PROFILE, _A3_PROFILE}
    governed = (
        "result_schema_version" in payload
        or (isinstance(campaign, Mapping) and "result_schema_version" in campaign)
        or nested_profile in governed_profiles
        or campaign_profile in governed_profiles
        or top_profile in governed_profiles
    )
    mismatches: dict[str, ContractValue] = {}
    if (
        governed
        and campaign_profile is not None
        and nested_profile is not None
        and campaign_profile != nested_profile
    ):
        mismatches["preprocessing_profile"] = {
            "campaign": campaign_profile,
            "preprocessing_metadata": nested_profile,
        }
    if (
        governed
        and campaign_profile is not None
        and top_profile is not None
        and campaign_profile != top_profile
    ):
        mismatches["preprocessing_profile"] = {
            "campaign": campaign_profile,
            "top_level": top_profile,
        }
    effective_profile = nested_profile or campaign_profile or top_profile
    expected_wells = (
        tuple(expected_well_order) if expected_well_order is not None else None
    )
    if governed and effective_profile == _A2_PROFILE and not _valid_a2_metadata(
        preprocessing, expected_wells
    ):
        mismatches["preprocessing_metadata"] = {
            "profile": _A2_PROFILE,
            "well_order": preprocessing.get("well_order") if isinstance(preprocessing, Mapping) else None,
            "scalers_by_well": preprocessing.get("scalers_by_well") if isinstance(preprocessing, Mapping) else None,
        }
    if governed and effective_profile == _A3_PROFILE:
        target_transform = preprocessing.get("target_transform") if isinstance(preprocessing, Mapping) else None
        if not _valid_target_transform(target_transform):
            mismatches["target_transform"] = target_transform
        prediction_governance = payload.get("prediction_governance")
        if not _valid_prediction_governance(prediction_governance):
            mismatches["prediction_governance"] = prediction_governance
    return mismatches
