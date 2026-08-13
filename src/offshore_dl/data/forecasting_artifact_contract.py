from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_artifact_validation import (
    artifact_metadata,
    raise_artifact_mismatch,
    validate_artifact,
    validate_artifact_identity,
    validate_existing_artifact,
    validate_successful_result_payload,
)
from offshore_dl.data.forecasting_result_evidence import (
    parse_successful_result_evidence,
)
from offshore_dl.data.forecasting_split_identity import (
    ArtifactSelection as ArtifactSelection,
    ContractValue as ContractValue,
    ForecastingSplitIdentity as ForecastingSplitIdentity,
    SelectionMetadata as SelectionMetadata,
    SelectionMetadataValue as SelectionMetadataValue,
    build_forecasting_split_identity as build_forecasting_split_identity,
    require_current_forecasting_split_identity as require_current_forecasting_split_identity,
)
from offshore_dl.utils.serialization import (
    SerializableInput,
    make_serializable,
)

ResultPayload: TypeAlias = Mapping[str, SerializableInput]


@dataclass(frozen=True, slots=True)
class ForecastingArtifactContract:
    selection: ArtifactSelection
    horizon: int
    filename: str

    def metadata(
        self,
        dataset_metadata: Mapping[str, ContractValue] | None = None,
    ) -> SelectionMetadata:
        return artifact_metadata(self.selection, dataset_metadata)

    def validate(
        self,
        dataset_metadata: Mapping[str, ContractValue],
        result_metadata: Mapping[str, ContractValue],
        output_path: str | Path,
    ) -> SelectionMetadata:
        return validate_artifact(
            self.selection,
            self.filename,
            dataset_metadata,
            result_metadata,
            output_path,
        )

    def validate_identity(
        self,
        payload: Mapping[str, ContractValue],
        output_path: str | Path,
    ) -> SelectionMetadata:
        """Require duplicate selection observables to agree exactly.

        A multi-well artifact may omit the singular ``well`` field or set it
        to null; every non-null singular value is contradictory.
        """
        return validate_artifact_identity(
            self.selection,
            self.horizon,
            self.filename,
            payload,
            output_path,
        )

    def complete_result_payload(
        self,
        payload: ResultPayload,
        dataset_metadata: Mapping[str, ContractValue],
        output_path: str | Path,
    ) -> dict[str, ContractValue]:
        serialized = make_serializable(payload)
        if not isinstance(serialized, dict):
            raise FeatureSchemaContractError(
                "invalid_result_payload",
                "result_payload",
                "forecasting result payload must be a mapping",
            )
        complete = dict[str, ContractValue](serialized)
        if parse_successful_result_evidence(complete.get("result_evidence")) is not None:
            _ = complete.setdefault("n_cv_folds", 0)
            _ = complete.setdefault("cv_fold_results", [])
        expected: dict[str, ContractValue] = {
            "dataset": self.selection.dataset_name,
            "horizon": self.horizon,
            **self.metadata(dataset_metadata),
        }
        mismatches = {
            key: complete[key]
            for key, value in expected.items()
            if key in complete and complete[key] != value
        }
        if mismatches:
            raise_artifact_mismatch(
                self.selection,
                "result_payload",
                self.metadata(dataset_metadata),
                mismatches,
            )
        complete.update(expected)
        _ = self.validate(dataset_metadata, complete, output_path)
        expected_identity = self.validate_identity(complete, output_path)
        if complete.get("status") == "ok":
            validate_successful_result_payload(
                self.selection,
                complete,
                expected_identity,
                self.horizon,
            )
        return complete

    def validate_existing(
        self,
        payload: Mapping[str, ContractValue],
        output_path: str | Path,
    ) -> SelectionMetadata:
        return validate_existing_artifact(
            self.selection,
            self.horizon,
            self.filename,
            payload,
            output_path,
        )


def forecasting_result_filename(
    dataset_name: str,
    horizon: int,
    selection: ArtifactSelection,
) -> str:
    if dataset_name != selection.dataset_name:
        raise FeatureSchemaContractError(
            "well_selection_mismatch",
            "result.dataset_name",
            f"expected={selection.dataset_name!r}; actual={dataset_name!r}",
        )
    return f"{dataset_name}_h{horizon}_{selection.filename_token}.json"


def build_forecasting_artifact_contract(
    selection: ArtifactSelection,
    horizon: int,
) -> ForecastingArtifactContract:
    if type(horizon) is not int or horizon < 1:
        raise FeatureSchemaContractError(
            "invalid_horizon",
            f"{selection.dataset_name}.horizon",
            "expected positive integer",
        )
    filename = forecasting_result_filename(selection.dataset_name, horizon, selection)
    return ForecastingArtifactContract(selection, horizon, filename)
