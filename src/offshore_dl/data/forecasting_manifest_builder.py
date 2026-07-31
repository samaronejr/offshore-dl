from __future__ import annotations

from typing import Never

from offshore_dl.data.forecasting_preprocessing_manifest import (
    ForecastingPreprocessingRun,
    ManifestArtifacts,
)
from offshore_dl.data.forecasting_preprocessing_policy import JsonObject, JsonValue
from offshore_dl.data.forecasting_target_scale import LOG1P_FORMULA
from offshore_dl.data.forecasting_well_selection import (
    ForecastingWellSelection,
    WellMode,
)
from offshore_dl.data.preprocessing_schema import (
    PreprocessingContractError,
    PreprocessingManifest,
    digest_canonical_payload,
)


def _fail(code: str, field: str, detail: str) -> Never:
    raise PreprocessingContractError(code, field, detail)


def _parse_well_mode(value: str) -> WellMode:
    if value == "multi_well":
        return "multi_well"
    if value == "per_well":
        return "per_well"
    _fail(
        "invalid_mode",
        "well_policy.mode",
        f"expected multi_well or per_well; actual={value!r}",
    )


def build_forecasting_preprocessing_manifest(
    run: ForecastingPreprocessingRun,
    artifacts: ManifestArtifacts,
) -> PreprocessingManifest:
    if not artifacts.inputs or not artifacts.outputs:
        _fail("empty_artifacts", "artifacts", "expected inputs and outputs")
    input_ids = tuple(item.logical_identity for item in artifacts.inputs)
    output_ids = tuple(item.logical_identity for item in artifacts.outputs)
    if len(set(input_ids)) != len(input_ids) or len(set(output_ids)) != len(
        output_ids
    ):
        _fail(
            "duplicate_identity",
            "artifacts",
            "logical identities must be unique",
        )
    if output_ids != run.policy.selected_wells:
        _fail(
            "output_wells",
            "outputs",
            "outputs must match selected wells exactly",
        )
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
            "target_log1p_clipping_count": item.target_log1p_clipping_count,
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
    selection = ForecastingWellSelection(
        run.contract.dataset_name,
        _parse_well_mode(run.policy.mode),
        run.policy.selected_wells,
    )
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
        "target_scale": {
            "raw_target_preserved": True,
            "target_identity": run.contract.target.identity,
            "target_column": run.contract.target.column,
            "target_unit": run.contract.target.unit,
            "log1p_feature": {
                "enabled": run.policy.separate_log1p_enabled,
                "source_column": run.policy.separate_log1p_source,
                "output_column": run.policy.separate_log1p_output,
                "formula": (
                    LOG1P_FORMULA
                    if run.policy.separate_log1p_enabled
                    else None
                ),
                "epsilon": run.policy.separate_log1p_epsilon,
                "clipping_count": sum(
                    item.target_log1p_clipping_count for item in artifacts.outputs
                ),
            },
        },
        "source_commit": run.source_commit,
        "config_hash": run.config_hash,
        "config_contract_hash": run.contract.contract_hash,
        "inputs": inputs,
        "output_schema": outputs,
        "ordered_feature_schema_hash": digest_canonical_payload(schema_identity),
        "mode": run.policy.mode,
        "selected_wells": list(run.policy.selected_wells),
        "selection_fingerprint": selection.selection_fingerprint,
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
