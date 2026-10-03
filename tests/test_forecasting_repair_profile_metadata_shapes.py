from __future__ import annotations

from copy import deepcopy
from typing import Literal, assert_never

import pytest

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_artifact_validation import (
    validate_successful_result_payload,
)
from offshore_dl.data.forecasting_split_identity import SelectionMetadata
from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ForecastingWellSelection,
)
from scripts import run_production_ganymede
from tests.forecasting_final_result_r15_support import (
    SyntheticRunner,
    synthetic_dataset,
)
from tests.test_forecasting_repair_profiles_a2 import _fit as fit_a2
from tests.test_forecasting_repair_profiles_a2 import _TwoWellDataset
from tests.test_forecasting_repair_profiles_a3 import _A3Dataset
from tests.test_forecasting_repair_profiles_a3 import _fit as fit_a3

A2MalformedCase = Literal[
    "well_order_string",
    "well_order_nonlist",
    "well_order_element_type",
    "scalers_nonmapping",
    "scaler_keys_mismatch",
    "scaler_entry_nonmapping",
    "scaler_entry_keys",
    "scale_mode",
    "clip_iqr_type",
    "columns_nonmapping",
    "column_stats_nonmapping",
    "column_stats_keys",
    "column_stat_type",
]
A3TargetMalformedCase = Literal[
    "empty",
    "nonmapping",
    "unknown_only",
    "missing_key",
    "formula",
    "count_type",
    "fingerprint",
]
def _payload(
    profile: str,
    preprocessing_metadata: dict[str, ContractValue],
) -> tuple[
    dict[str, ContractValue], ForecastingWellSelection, SelectionMetadata
]:
    dataset = synthetic_dataset(run_production_ganymede)
    payload: dict[str, ContractValue] = SyntheticRunner(dataset).result()
    payload.update(
        {
            "preprocessing_profile": profile,
            "result_schema_version": "forecast_campaign_v1",
            "campaign": {
                "preprocessing_profile": profile,
                "result_schema_version": "forecast_campaign_v1",
            },
            "preprocessing_metadata": preprocessing_metadata,
        }
    )
    contract = run_production_ganymede.build_forecasting_artifact_contract(
        dataset.selection, 7
    )
    return payload, dataset.selection, contract.metadata(dataset.get_metadata())


def _malformed_a2_metadata(case: A2MalformedCase) -> dict[str, ContractValue]:
    metadata = deepcopy(fit_a2(_TwoWellDataset()).metadata())
    scalers = metadata["scalers_by_well"]
    assert isinstance(scalers, dict)
    scaler = scalers["well-a"]
    assert isinstance(scaler, dict)
    columns = scaler["columns"]
    assert isinstance(columns, dict)
    rate = columns["rate"]
    assert isinstance(rate, dict)
    match case:
        case "well_order_string":
            metadata["well_order"] = "well-a"
        case "well_order_nonlist":
            metadata["well_order"] = {"well-a": True}
        case "well_order_element_type":
            metadata["well_order"] = [1]
        case "scalers_nonmapping":
            metadata["scalers_by_well"] = ["well-a"]
        case "scaler_keys_mismatch":
            metadata["well_order"] = ["well-a", "well-c"]
        case "scaler_entry_nonmapping":
            scalers["well-a"] = []
        case "scaler_entry_keys":
            scaler["unexpected"] = True
        case "scale_mode":
            scaler["scale_mode"] = "standard"
        case "clip_iqr_type":
            scaler["clip_iqr"] = "6.0"
        case "columns_nonmapping":
            scaler["columns"] = []
        case "column_stats_nonmapping":
            columns["rate"] = []
        case "column_stats_keys":
            del rate["iqr"]
        case "column_stat_type":
            rate["scale"] = True
        case unreachable:
            assert_never(unreachable)
    return metadata


def _malformed_a3_target_metadata(
    case: A3TargetMalformedCase,
) -> dict[str, ContractValue]:
    metadata = deepcopy(fit_a3(_A3Dataset()).metadata())
    target = metadata["target_transform"]
    assert isinstance(target, dict)
    match case:
        case "empty":
            metadata["target_transform"] = {}
        case "nonmapping":
            metadata["target_transform"] = []
        case "unknown_only":
            metadata["target_transform"] = {"unexpected": True}
        case "missing_key":
            del target["inverse_formula"]
        case "formula":
            target["formula"] = "log(raw)"
        case "count_type":
            target["fit_indices_count"] = True
        case "fingerprint":
            target["fit_indices_fingerprint"] = "not-a-sha256"
        case unreachable:
            assert_never(unreachable)
    return metadata


def test_real_a2_metadata_shape_is_accepted() -> None:
    # Given
    metadata = deepcopy(fit_a2(_TwoWellDataset()).metadata())
    payload, selection, expected = _payload("A2_per_well_robust", metadata)
    scalers = metadata["scalers_by_well"]
    assert isinstance(scalers, dict)
    template = deepcopy(next(iter(scalers.values())))
    metadata["well_order"] = list(selection.selected_wells)
    metadata["scalers_by_well"] = {
        well: deepcopy(template) for well in selection.selected_wells
    }

    # When / Then
    validate_successful_result_payload(selection, payload, expected, 7)


def test_real_a3_metadata_shape_is_accepted() -> None:
    # Given
    payload, selection, expected = _payload(
        "A3_log_target", deepcopy(fit_a3(_A3Dataset()).metadata())
    )
    payload["prediction_governance"] = {"negative_before_policy_count": 0}

    # When / Then
    validate_successful_result_payload(selection, payload, expected, 7)


@pytest.mark.parametrize(
    "case",
    (
        "well_order_string",
        "well_order_nonlist",
        "well_order_element_type",
        "scalers_nonmapping",
        "scaler_keys_mismatch",
        "scaler_entry_nonmapping",
        "scaler_entry_keys",
        "scale_mode",
        "clip_iqr_type",
        "columns_nonmapping",
        "column_stats_nonmapping",
        "column_stats_keys",
        "column_stat_type",
    ),
)
def test_a2_profile_rejects_malformed_scaler_metadata(case: A2MalformedCase) -> None:
    # Given
    payload, selection, expected = _payload(
        "A2_per_well_robust", _malformed_a2_metadata(case)
    )

    # When / Then
    with pytest.raises(FeatureSchemaContractError, match="preprocessing_metadata"):
        validate_successful_result_payload(selection, payload, expected, 7)


@pytest.mark.parametrize(
    "case",
    ("empty", "nonmapping", "unknown_only", "missing_key", "formula", "count_type", "fingerprint"),
)
def test_a3_profile_rejects_malformed_target_transform(
    case: A3TargetMalformedCase,
) -> None:
    # Given
    payload, selection, expected = _payload(
        "A3_log_target", _malformed_a3_target_metadata(case)
    )
    payload["prediction_governance"] = {"negative_before_policy_count": 0}

    # When / Then
    with pytest.raises(FeatureSchemaContractError, match="target_transform"):
        validate_successful_result_payload(selection, payload, expected, 7)


@pytest.mark.parametrize(
    "governance",
    (
        {},
        [],
        {"unexpected": 0},
        {"negative_before_policy_count": -1},
        {"negative_before_policy_count": True},
        {"negative_before_policy_count": 0, "unexpected": 0},
    ),
    ids=(
        "empty",
        "nonmapping",
        "unknown_only",
        "negative_count",
        "boolean_count",
        "extra_field",
    ),
)
def test_a3_profile_rejects_malformed_prediction_governance(
    governance: ContractValue,
) -> None:
    # Given
    payload, selection, expected = _payload(
        "A3_log_target", deepcopy(fit_a3(_A3Dataset()).metadata())
    )
    payload["prediction_governance"] = governance

    # When / Then
    with pytest.raises(FeatureSchemaContractError, match="prediction_governance"):
        validate_successful_result_payload(selection, payload, expected, 7)
