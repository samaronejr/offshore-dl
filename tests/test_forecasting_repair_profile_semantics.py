from __future__ import annotations

from copy import deepcopy
from typing import Literal, assert_never

import pytest

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_artifact_validation import (
    validate_successful_result_payload,
)
from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ForecastingWellSelection,
)
from scripts import run_production_ganymede
from tests.forecasting_final_result_r15_support import (
    SyntheticRunner,
    synthetic_dataset,
)
from tests.test_forecasting_repair_profile_metadata_shapes import _payload
from tests.test_forecasting_repair_profiles_a2 import _fit as fit_a2
from tests.test_forecasting_repair_profiles_a2 import _TwoWellDataset

A2IdentityCase = Literal[
    "reversed_wells",
    "whitespace_well",
    "invented_columns",
    "misordered_columns",
    "missing_columns",
    "missing_scaler_key",
    "duplicate_well",
]
ClaimSource = Literal["campaign", "top_level"]
NUMERIC_STAT_FIELDS = (
    "center",
    "scale",
    "lower",
    "upper",
    "mean",
    "std",
    "median",
    "iqr",
)


def _a2_payload() -> tuple[
    dict[str, ContractValue], ForecastingWellSelection, dict[str, ContractValue]
]:
    metadata = deepcopy(fit_a2(_TwoWellDataset()).metadata())
    payload, selection, expected = _payload("A2_per_well_robust", metadata)
    scalers = metadata["scalers_by_well"]
    assert isinstance(scalers, dict)
    template = deepcopy(next(iter(scalers.values())))
    metadata["well_order"] = list(selection.selected_wells)
    metadata["scalers_by_well"] = {
        well: deepcopy(template) for well in selection.selected_wells
    }
    return payload, selection, expected


def _first_stats(metadata: dict[str, ContractValue]) -> dict[str, ContractValue]:
    scalers = metadata["scalers_by_well"]
    assert isinstance(scalers, dict)
    scaler = next(iter(scalers.values()))
    assert isinstance(scaler, dict)
    columns = scaler["columns"]
    assert isinstance(columns, dict)
    stats = next(iter(columns.values()))
    assert isinstance(stats, dict)
    return stats


def _mutate_a2_identity(
    metadata: dict[str, ContractValue],
    case: A2IdentityCase,
) -> None:
    well_order = metadata["well_order"]
    scalers = metadata["scalers_by_well"]
    assert isinstance(well_order, list)
    assert isinstance(scalers, dict)
    match case:
        case "reversed_wells":
            metadata["well_order"] = list(reversed(well_order))
        case "whitespace_well":
            old = well_order[0]
            assert isinstance(old, str)
            well_order[0] = "   "
            scalers["   "] = scalers.pop(old)
        case "invented_columns" | "misordered_columns" | "missing_columns":
            for scaler in scalers.values():
                assert isinstance(scaler, dict)
                columns = scaler["columns"]
                assert isinstance(columns, dict)
                names = list(columns)
                if case == "invented_columns":
                    columns["invented_column"] = columns.pop(names[0])
                elif case == "misordered_columns":
                    scaler["columns"] = {
                        name: columns[name] for name in reversed(names)
                    }
                else:
                    del columns[names[0]]
        case "missing_scaler_key":
            first_well = well_order[0]
            assert isinstance(first_well, str)
            del scalers[first_well]
        case "duplicate_well":
            well_order[1] = well_order[0]
        case unreachable:
            assert_never(unreachable)


def _unversioned_claim(
    source: ClaimSource,
    profile: str,
) -> tuple[dict[str, ContractValue], ForecastingWellSelection, dict[str, ContractValue]]:
    dataset = synthetic_dataset(run_production_ganymede)
    payload: dict[str, ContractValue] = SyntheticRunner(dataset).result()
    match source:
        case "campaign":
            payload["campaign"] = {"preprocessing_profile": profile}
        case "top_level":
            payload["preprocessing_profile"] = profile
        case unreachable:
            assert_never(unreachable)
    contract = run_production_ganymede.build_forecasting_artifact_contract(
        dataset.selection, 7
    )
    return payload, dataset.selection, contract.metadata(dataset.get_metadata())


def test_a2_accepts_finite_integer_numeric_stats() -> None:
    # Given
    payload, selection, expected = _a2_payload()
    metadata = payload["preprocessing_metadata"]
    assert isinstance(metadata, dict)
    scalers = metadata["scalers_by_well"]
    assert isinstance(scalers, dict)
    integer_stats = {
        "center": 10, "scale": 2, "lower": -2, "upper": 22,
        "mean": 10, "std": 2, "median": 10, "iqr": 2,
    }
    for scaler in scalers.values():
        assert isinstance(scaler, dict)
        columns = scaler["columns"]
        assert isinstance(columns, dict)
        for name in columns:
            columns[name] = dict(integer_stats)

    # When / Then
    validate_successful_result_payload(selection, payload, expected, 7)


@pytest.mark.parametrize("field", NUMERIC_STAT_FIELDS)
@pytest.mark.parametrize(
    "invalid",
    (float("nan"), float("inf"), True),
    ids=("nan", "inf", "bool"),
)
def test_a2_rejects_every_nonfinite_or_boolean_numeric_stat(
    field: str,
    invalid: float | bool,
) -> None:
    # Given
    payload, selection, expected = _a2_payload()
    metadata = payload["preprocessing_metadata"]
    assert isinstance(metadata, dict)
    _first_stats(metadata)[field] = invalid

    # When / Then
    with pytest.raises(FeatureSchemaContractError, match="preprocessing_metadata"):
        validate_successful_result_payload(selection, payload, expected, 7)


@pytest.mark.parametrize(
    "case",
    (
        "reversed_wells",
        "whitespace_well",
        "invented_columns",
        "misordered_columns",
        "missing_columns",
        "missing_scaler_key",
        "duplicate_well",
    ),
)
def test_a2_rejects_identity_not_bound_to_producer_context(
    case: A2IdentityCase,
) -> None:
    # Given
    payload, selection, expected = _a2_payload()
    metadata = payload["preprocessing_metadata"]
    assert isinstance(metadata, dict)
    _mutate_a2_identity(metadata, case)

    # When / Then
    with pytest.raises(FeatureSchemaContractError, match="preprocessing_metadata"):
        validate_successful_result_payload(selection, payload, expected, 7)


@pytest.mark.parametrize("source", ("campaign", "top_level"))
@pytest.mark.parametrize("profile", ("A2_per_well_robust", "A3_log_target"))
def test_a2_a3_claim_requires_nested_governed_metadata(
    source: ClaimSource,
    profile: str,
) -> None:
    # Given
    payload, selection, expected = _unversioned_claim(source, profile)

    # When / Then
    with pytest.raises(FeatureSchemaContractError):
        validate_successful_result_payload(selection, payload, expected, 7)


@pytest.mark.parametrize("source", ("campaign", "top_level"))
@pytest.mark.parametrize("profile", ("A0_current_baseline", "A1_missing_robust"))
def test_legacy_a0_a1_claim_without_nested_metadata_remains_accepted(
    source: ClaimSource,
    profile: str,
) -> None:
    # Given
    payload, selection, expected = _unversioned_claim(source, profile)

    # When / Then
    validate_successful_result_payload(selection, payload, expected, 7)


def test_result_evidence_preserves_pre_extraction_public_surface() -> None:
    # Given / When
    from offshore_dl.data import forecasting_result_evidence as module

    # Then
    assert "__all__" not in vars(module)
    assert {
        "ChronosFinetuneEvidence",
        "EnsembleStackEvidence",
        "StandardCvFoldEvidence",
        "parse_successful_cv_results",
        "parse_successful_heldout_evidence",
        "parse_successful_metrics",
        "parse_successful_result_evidence",
    }.issubset(vars(module))
