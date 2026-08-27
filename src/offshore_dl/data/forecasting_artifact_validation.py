from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Final

from .feature_schema import FeatureSchemaContractError
from .forecasting_profile_artifact import (
    governed_profile_mismatches,
)
from .forecasting_result_evidence import (
    parse_successful_cv_results,
    parse_successful_heldout_evidence,
    parse_successful_metrics,
    parse_successful_result_evidence,
)
from .forecasting_split_identity import (
    ArtifactSelection,
    ContractValue,
    SelectionMetadata,
    digest_contract_payload,
    parse_forecasting_split_identity,
)

SPLIT_METADATA_KEYS: Final = (
    "data_fingerprint",
    "preprocessing_fingerprint",
    "split_contract",
    "split_fingerprint",
)


def artifact_metadata(
    selection: ArtifactSelection,
    dataset_metadata: Mapping[str, ContractValue] | None = None,
) -> SelectionMetadata:
    metadata = selection.metadata()
    if dataset_metadata is not None:
        metadata.update({key: dataset_metadata.get(key) for key in SPLIT_METADATA_KEYS})
    return metadata


def raise_artifact_mismatch(
    selection: ArtifactSelection,
    field: str,
    expected: SelectionMetadata,
    mismatches: Mapping[str, ContractValue],
) -> None:
    raise FeatureSchemaContractError(
        "well_selection_mismatch",
        f"{selection.dataset_name}.{field}",
        f"expected={expected!r}; mismatches={dict(mismatches)!r}",
    )


def validate_artifact(
    selection: ArtifactSelection,
    filename: str,
    dataset_metadata: Mapping[str, ContractValue],
    result_metadata: Mapping[str, ContractValue],
    output_path: str | Path,
) -> SelectionMetadata:
    expected = artifact_metadata(selection, dataset_metadata)
    observed_wells = dataset_metadata.get("well_counts")
    dataset_wells = tuple(observed_wells) if isinstance(observed_wells, Mapping) else ()
    mismatches: dict[str, ContractValue] = {
        key: result_metadata.get(key)
        for key, value in expected.items()
        if result_metadata.get(key) != value
    }
    mismatches.update(
        {
            f"dataset_{key}": dataset_metadata.get(key)
            for key, value in expected.items()
            if dataset_metadata.get(key) != value
        }
    )
    if dataset_wells != selection.selected_wells:
        mismatches["dataset_population"] = list(dataset_wells)
    if isinstance(observed_wells, Mapping):
        invalid_counts = {
            str(well): count
            for well, count in observed_wells.items()
            if isinstance(count, bool) or not isinstance(count, int) or count < 1
        }
        if invalid_counts:
            mismatches["well_counts"] = invalid_counts
        observed_length = dataset_metadata.get("length")
        valid_counts = (
            count
            for count in observed_wells.values()
            if isinstance(count, int) and not isinstance(count, bool)
        )
        if (
            isinstance(observed_length, bool)
            or not isinstance(observed_length, int)
            or observed_length != sum(valid_counts)
        ):
            mismatches["dataset_length"] = observed_length
    else:
        mismatches["well_counts"] = observed_wells
    if Path(output_path).name != filename:
        mismatches["filename"] = Path(output_path).name
    if mismatches:
        raise_artifact_mismatch(selection, "artifact", expected, mismatches)
    return expected


def validate_artifact_identity(
    selection: ArtifactSelection,
    horizon: int,
    filename: str,
    payload: Mapping[str, ContractValue],
    output_path: str | Path,
) -> SelectionMetadata:
    expected = selection.metadata()
    mismatches: dict[str, ContractValue] = {
        key: payload.get(key)
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if payload.get("dataset") != selection.dataset_name:
        mismatches["dataset"] = payload.get("dataset")
    if payload.get("horizon") != horizon:
        mismatches["horizon"] = payload.get("horizon")
    campaign = payload.get("campaign")
    if "campaign" in payload:
        if not isinstance(campaign, Mapping):
            mismatches["campaign"] = campaign
        else:
            mismatches.update(
                {
                    f"campaign_{key}": campaign.get(key)
                    for key, value in expected.items()
                    if campaign.get(key) != value
                }
            )
    expected_path = str(Path(output_path))
    if "output_path" in payload and payload["output_path"] != expected_path:
        mismatches["output_path"] = payload["output_path"]
    if "well" in payload:
        expected_well = (
            None if selection.well_mode == "multi_well" else selection.selected_wells[0]
        )
        if payload["well"] != expected_well:
            mismatches["well"] = payload["well"]
    if Path(output_path).name != filename:
        mismatches["filename"] = Path(output_path).name
    split_contract = payload.get("split_contract")
    parsed_split = parse_forecasting_split_identity(split_contract)
    if parsed_split is None:
        mismatches["split_contract"] = split_contract
    else:
        canonical_split = parsed_split.contract_payload()
        if payload.get("split_fingerprint") != digest_contract_payload(canonical_split):
            mismatches["split_fingerprint"] = payload.get("split_fingerprint")
        if parsed_split.dataset_name != selection.dataset_name:
            mismatches["split_dataset"] = parsed_split.dataset_name
        if parsed_split.well_mode != selection.well_mode:
            mismatches["split_well_mode"] = parsed_split.well_mode
        if parsed_split.selected_wells != selection.selected_wells:
            mismatches["split_selected_wells"] = list(parsed_split.selected_wells)
        if parsed_split.selection_fingerprint != selection.selection_fingerprint:
            mismatches["split_selection_fingerprint"] = (
                parsed_split.selection_fingerprint
            )
        if parsed_split.horizon != horizon:
            mismatches["split_horizon"] = parsed_split.horizon
        for key in ("data_fingerprint", "preprocessing_fingerprint"):
            if payload.get(key) != canonical_split[key]:
                mismatches[key] = payload.get(key)
    if mismatches:
        raise_artifact_mismatch(selection, "existing_artifact", expected, mismatches)
    return expected


def _positive_int(value: ContractValue) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_explicit_no_cv_mode(
    n_cv_folds: ContractValue,
    cv_fold_results: ContractValue,
) -> bool:
    return (
        isinstance(n_cv_folds, int)
        and not isinstance(n_cv_folds, bool)
        and n_cv_folds == 0
        and cv_fold_results == []
    )


def validate_existing_artifact(
    selection: ArtifactSelection,
    horizon: int,
    filename: str,
    payload: Mapping[str, ContractValue],
    output_path: str | Path,
) -> SelectionMetadata:
    expected = validate_artifact_identity(
        selection, horizon, filename, payload, output_path
    )
    validate_successful_result_payload(selection, payload, expected, horizon)
    return expected


def validate_successful_result_payload(
    selection: ArtifactSelection,
    payload: Mapping[str, ContractValue],
    expected: SelectionMetadata,
    horizon: int,
) -> None:
    profile_mismatches = governed_profile_mismatches(
        payload, selection.selected_wells
    )
    if profile_mismatches:
        raise_artifact_mismatch(
            selection,
            "existing_artifact",
            expected,
            profile_mismatches,
        )

    n_cv_folds = payload.get("n_cv_folds")
    cv_fold_results = payload.get("cv_fold_results")
    cv_complete = (
        "result_evidence" not in payload
        and parse_successful_cv_results(cv_fold_results, n_cv_folds, horizon)
        is not None
    )
    alternative_complete = (
        _is_explicit_no_cv_mode(n_cv_folds, cv_fold_results)
        and parse_successful_result_evidence(payload.get("result_evidence")) is not None
    )
    test_metrics = parse_successful_metrics(payload.get("test_metrics"))
    heldout = parse_successful_heldout_evidence(payload, payload.get("n_test"), horizon)
    complete = (
        payload.get("status") == "ok"
        and test_metrics is not None
        and _positive_int(payload.get("n_train"))
        and _positive_int(payload.get("n_test"))
        and heldout is not None
        and (cv_complete or alternative_complete)
    )
    if not complete:
        evidence: dict[str, ContractValue] = {
            "status": payload.get("status"),
            "test_metrics": test_metrics,
            "n_train": payload.get("n_train"),
            "n_test": payload.get("n_test"),
            "heldout_evidence": None if heldout is None else list(heldout),
            "n_cv_folds": n_cv_folds,
            "cv_fold_results": cv_fold_results,
            "result_evidence": payload.get("result_evidence"),
        }
        raise_artifact_mismatch(selection, "existing_artifact", expected, evidence)
