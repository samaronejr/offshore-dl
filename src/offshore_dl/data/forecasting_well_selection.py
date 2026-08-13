from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_cli_types import (
    ExperimentCliNamespace as ExperimentCliNamespace,
    ExperimentDatasetOptions as ExperimentDatasetOptions,
    ForecastingLauncherNamespace as ForecastingLauncherNamespace,
    ForecastingRunSpec as ForecastingRunSpec,
)
from offshore_dl.data.forecasting_artifact_contract import (
    ContractValue as ContractValue,
    ForecastingSplitIdentity as ForecastingSplitIdentity,
    ForecastingArtifactContract as ForecastingArtifactContract,
    SelectionMetadata as SelectionMetadata,
    SelectionMetadataValue as SelectionMetadataValue,
    build_forecasting_artifact_contract as build_forecasting_artifact_contract,
    build_forecasting_split_identity as _build_forecasting_split_identity,
    forecasting_result_filename as forecasting_result_filename,
    require_current_forecasting_split_identity as require_current_forecasting_split_identity,
)
from offshore_dl.data.forecasting_selection_identity import (
    ForecastingResultIdentity as ForecastingResultIdentity,
    ForecastingWellSelection as ForecastingWellSelection,
    decode_forecasting_well_filename_token as decode_forecasting_well_filename_token,
)
from offshore_dl.data.forecasting_well_policy import (
    ContractValidators as ContractValidators,
    JsonObject as JsonObject,
    JsonPrimitive as JsonPrimitive,
    JsonValue as JsonValue,
    RequestedWells as RequestedWells,
    WELL_MODES,
    WellMode as WellMode,
    forecasting_well_artifact_stem as forecasting_well_artifact_stem,
    is_safe_well_identifier as is_safe_well_identifier,
    parse_forecasting_well_policy as parse_forecasting_well_policy,
    raise_well_selection_error as raise_well_selection_error,
)


def resolve_forecasting_well_selection(
    cfg: DictConfig,
    mode: str,
    requested_wells: RequestedWells,
) -> ForecastingWellSelection:
    from offshore_dl.data.preprocessing_schema import validate_preprocessing_config

    contract = validate_preprocessing_config(cfg)
    policy = contract.forecasting_policy
    if policy is None:
        raise FeatureSchemaContractError(
            "missing_policy",
            "data.preprocessing_contract",
            "forecasting dataset requires a well policy",
        )
    available = tuple(policy.eligible_wells)
    if mode == "multi_well":
        if requested_wells is not None:
            raise_well_selection_error(
                contract.dataset_name, requested_wells, available
            )
        return ForecastingWellSelection(contract.dataset_name, "multi_well", available)
    if mode != "per_well":
        raise_well_selection_error(contract.dataset_name, requested_wells, available)
    if isinstance(requested_wells, str):
        selected = (requested_wells,)
    elif requested_wells is None:
        selected = ()
    else:
        selected = tuple(requested_wells)
    if (
        len(selected) != 1
        or not is_safe_well_identifier(contract.dataset_name, selected[0])
        or selected[0] not in available
        or selected[0] in policy.excluded_wells
    ):
        raise_well_selection_error(contract.dataset_name, requested_wells, available)
    return ForecastingWellSelection(contract.dataset_name, "per_well", selected)


def apply_forecasting_dataset_options(
    cfg: DictConfig,
    options: ExperimentDatasetOptions,
) -> ForecastingWellSelection:
    selection = resolve_forecasting_well_selection(
        cfg,
        options.get("mode", "multi_well"),
        options.get("well_name"),
    )
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy.mode",
        selection.well_mode,
    )
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy.selected_wells",
        list(selection.selected_wells),
    )
    return selection


def selected_well_paths(
    processed_dir: Path,
    selection: ForecastingWellSelection,
) -> tuple[tuple[str, Path], ...]:
    paths = tuple(
        (
            well,
            processed_dir
            / f"{forecasting_well_artifact_stem(selection.dataset_name, well)}.parquet",
        )
        for well in selection.selected_wells
    )
    missing = tuple(well for well, path in paths if not path.is_file())
    if missing:
        raise FeatureSchemaContractError(
            "well_artifact_missing",
            f"{selection.dataset_name}.selected_wells",
            f"missing={list(missing)!r}; available={list(selection.selected_wells)!r}",
        )
    return paths


def build_forecasting_dataset_split_identity(
    cfg: DictConfig,
    processed_dir: Path,
    selection: ForecastingWellSelection,
    *,
    input_window: int,
    horizon: int,
    gap: int,
    filter_shutdowns: bool,
) -> ForecastingSplitIdentity:
    from offshore_dl.data.preprocessing_schema import validate_preprocessing_config

    contract = validate_preprocessing_config(cfg)
    return _build_forecasting_split_identity(
        selection,
        contract.contract_hash,
        selected_well_paths(processed_dir, selection),
        input_window=input_window,
        horizon=horizon,
        gap=gap,
        filter_shutdowns=filter_shutdowns,
    )


def resolve_forecasting_result_identity(
    cfg: DictConfig,
    payload: Mapping[str, ContractValue],
    path: Path,
) -> ForecastingResultIdentity:
    from offshore_dl.data.preprocessing_schema import validate_preprocessing_config

    contract = validate_preprocessing_config(cfg)
    dataset_name = payload.get("dataset")
    mode = payload.get("well_mode")
    horizon = payload.get("horizon")
    selected = payload.get("selected_wells")
    if (
        dataset_name != contract.dataset_name
        or mode not in WELL_MODES
        or type(horizon) is not int
        or not isinstance(selected, Sequence)
        or isinstance(selected, (str, bytes))
        or any(type(well) is not str for well in selected)
    ):
        raise FeatureSchemaContractError(
            "well_selection_mismatch",
            f"{contract.dataset_name}.result_metadata",
            "expected authoritative dataset, horizon, well_mode, and selected_wells",
        )
    selected_wells = tuple(str(well) for well in selected)
    requested: RequestedWells = (
        selected_wells if mode == "per_well" else None
    )
    selection = resolve_forecasting_well_selection(cfg, str(mode), requested)
    if selected_wells != selection.selected_wells:
        raise_well_selection_error(contract.dataset_name, selected_wells, selection.selected_wells)
    artifact = build_forecasting_artifact_contract(selection, horizon)
    _ = artifact.validate_identity(payload, path)
    return ForecastingResultIdentity(selection, horizon)
