from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Callable, Final, Protocol, runtime_checkable

from omegaconf import DictConfig

from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ForecastingArtifactContract,
    ForecastingLauncherNamespace as ForecastingLauncherNamespace,
    ForecastingRunSpec as ForecastingRunSpec,
    ForecastingWellSelection,
    RequestedWells,
    SelectionMetadata,
    WellMode,
    build_forecasting_artifact_contract,
    is_safe_well_identifier,
    raise_well_selection_error,
    resolve_forecasting_well_selection,
)
from offshore_dl.data.forecasting_well_policy import WELL_MODES
from offshore_dl.data.preprocessing_schema import (
    PreprocessingContractError,
    validate_preprocessing_config,
)
from offshore_dl.data.forecasting_split_identity import (
    ForecastingSplitIdentity,
    require_current_forecasting_split_identity,
)
from offshore_dl.evaluation.scalar_metric import parse_json_value
from offshore_dl.utils.config import load_merged_config

FORECASTING_CONFIG_PATHS: Final[dict[str, str]] = {
    "ganymede": "configs/data/ganymede.yaml",
    "spe_berg": "configs/data/spe_berg.yaml",
    "volve": "configs/data/volve.yaml",
    "inner_mongolia": "configs/data/inner_mongolia.yaml",
}


@runtime_checkable
class ForecastingMetadataDataset(Protocol):
    @property
    def horizon(self) -> int: ...

    def get_metadata(self) -> Mapping[str, ContractValue]: ...


@runtime_checkable
class ForecastingDatasetOwner(Protocol):
    @property
    def dataset(self) -> object: ...


def require_forecasting_metadata_dataset(
    runner: object,
) -> ForecastingMetadataDataset:
    if not isinstance(runner, ForecastingDatasetOwner):
        raise TypeError("experiment runner does not expose a dataset")
    dataset = runner.dataset
    if not isinstance(dataset, ForecastingMetadataDataset):
        raise TypeError("forecasting runner dataset lacks horizon or metadata")
    return dataset


def flatten_forecasting_well_occurrences(
    occurrences: Sequence[Sequence[str]] | None,
) -> tuple[str, ...] | None:
    if occurrences is None:
        return None
    return tuple(
        value
        for occurrence in occurrences
        for value in (occurrence if occurrence else ("",))
    )


def resolve_forecasting_launcher_modes(
    cfg: DictConfig,
    occurrences: Sequence[Sequence[str]] | None,
    default_modes: Sequence[str],
) -> tuple[WellMode, ...]:
    contract = validate_preprocessing_config(cfg)
    policy = contract.forecasting_policy
    if policy is None:
        raise PreprocessingContractError(
            "missing_policy",
            "data.preprocessing_contract",
            "forecasting dataset requires a well policy",
        )
    requested = (
        tuple(default_modes)
        if occurrences is None
        else tuple(value for occurrence in occurrences for value in occurrence)
    )
    if not requested or len(set(requested)) != len(requested):
        raise_well_selection_error(
            contract.dataset_name,
            requested,
            tuple(policy.eligible_wells),
        )
    resolved: list[WellMode] = []
    for mode in requested:
        if mode == "multi_well":
            resolved.append("multi_well")
        elif mode == "per_well":
            resolved.append("per_well")
        else:
            raise_well_selection_error(
                contract.dataset_name,
                requested,
                tuple(policy.eligible_wells),
            )
    return tuple(mode for mode in WELL_MODES if mode in resolved)


def resolve_forecasting_cli_mode(
    cfg: DictConfig,
    occurrences: Sequence[str] | None,
) -> WellMode:
    groups = None if occurrences is None else tuple((mode,) for mode in occurrences)
    resolved = resolve_forecasting_launcher_modes(
        cfg,
        groups,
        ("multi_well",),
    )
    if len(resolved) != 1:
        contract = validate_preprocessing_config(cfg)
        policy = contract.forecasting_policy
        available = () if policy is None else tuple(policy.eligible_wells)
        raise_well_selection_error(contract.dataset_name, occurrences, available)
    return resolved[0]


def resolve_experiment_dataset_occurrences(
    occurrences: Sequence[str],
) -> str:
    if len(occurrences) == 1:
        return occurrences[0]
    diagnostic_dataset = next(
        (name for name in occurrences if name in FORECASTING_CONFIG_PATHS),
        None,
    )
    if diagnostic_dataset is None:
        raise PreprocessingContractError(
            "well_selection",
            "experiment.dataset",
            f"expected exactly one dataset occurrence; requested={list(occurrences)!r}",
        )
    cfg = load_merged_config(
        "configs/base.yaml",
        FORECASTING_CONFIG_PATHS[diagnostic_dataset],
    )
    contract = validate_preprocessing_config(cfg)
    policy = contract.forecasting_policy
    available = () if policy is None else tuple(policy.eligible_wells)
    raise_well_selection_error(contract.dataset_name, occurrences, available)


def resolve_forecasting_launcher_wells(
    cfg: DictConfig,
    requested_wells: RequestedWells,
    requested_modes: Sequence[WellMode],
) -> tuple[str, ...]:
    contract = validate_preprocessing_config(cfg)
    policy = contract.forecasting_policy
    if policy is None:
        raise PreprocessingContractError(
            "missing_policy",
            "data.preprocessing_contract",
            "forecasting dataset requires a well policy",
        )
    available = tuple(policy.eligible_wells)
    if requested_wells is not None and tuple(requested_modes) == ("multi_well",):
        raise_well_selection_error(contract.dataset_name, requested_wells, available)
    if requested_wells is None:
        return available
    requested = (
        (requested_wells,)
        if isinstance(requested_wells, str)
        else tuple(requested_wells)
    )
    if len(requested) != 1 or any(
        not is_safe_well_identifier(contract.dataset_name, well)
        or well not in available
        or well in policy.excluded_wells
        for well in requested
    ):
        raise_well_selection_error(contract.dataset_name, requested_wells, available)
    return requested


def validate_forecasting_plan_output_paths(
    cfg: DictConfig,
    plan: Sequence[ForecastingRunSpec],
) -> None:
    seen: dict[Path, tuple[int, ForecastingRunSpec]] = {}
    for index, run in enumerate(plan):
        selection = resolve_forecasting_well_selection(cfg, run["mode"], run["well"])
        artifact = build_forecasting_artifact_contract(selection, run["horizon"])
        relative_path = Path(run["model"]) / artifact.filename
        first = seen.get(relative_path)
        if first is not None:
            details = "; ".join(
                (
                    "final output collision",
                    f"path={relative_path.as_posix()!r}",
                    f"first_index={first[0]}",
                    f"duplicate_index={index}",
                    f"first={first[1]!r}",
                    f"duplicate={run!r}",
                )
            )
            raise PreprocessingContractError(
                "well_selection",
                f"{selection.dataset_name}.production_plan",
                details,
            )
        seen[relative_path] = (index, run)


def validate_existing_forecasting_artifact(
    output_path: str | Path,
    contract: ForecastingArtifactContract,
    current_split_identity: Callable[[], ForecastingSplitIdentity],
) -> SelectionMetadata:
    path = Path(output_path)
    try:
        payload = parse_json_value(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise PreprocessingContractError(
            "well_selection_mismatch",
            f"{contract.selection.dataset_name}.existing_artifact",
            f"cannot validate {path.name!r}: {exc}",
        ) from exc
    if not isinstance(payload, Mapping):
        raise PreprocessingContractError(
            "well_selection_mismatch",
            f"{contract.selection.dataset_name}.existing_artifact",
            "expected JSON object with selection metadata",
        )
    metadata = contract.validate_existing(payload, path)
    require_current_forecasting_split_identity(
        payload,
        current_split_identity(),
        f"{contract.selection.dataset_name}.existing_artifact.current_split",
    )
    return metadata


def prepare_forecasting_result_artifact(
    selection: ForecastingWellSelection,
    horizon: int,
    output_root: str | Path,
    model_name: str,
    dataset_metadata: Mapping[str, ContractValue],
    result_metadata: Mapping[str, ContractValue] | None,
) -> tuple[ForecastingArtifactContract, Path]:
    contract = build_forecasting_artifact_contract(selection, horizon)
    output_path = Path(output_root) / model_name / contract.filename
    expected = contract.metadata(dataset_metadata)
    supplied = {
        key: result_metadata.get(key, value) if result_metadata is not None else value
        for key, value in expected.items()
    }
    _ = contract.validate(dataset_metadata, supplied, output_path)
    return contract, output_path
