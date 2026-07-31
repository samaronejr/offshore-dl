from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ForecastingSplitIdentity,
    ForecastingWellSelection,
    build_forecasting_artifact_contract,
)
from offshore_dl.evaluation.aggregation import (
    FORECASTING_METRIC_NAMES,
    FoldMetrics,
    direct_metric_summary,
)
from offshore_dl.utils.atomic_output import atomic_write_text
from offshore_dl.utils.serialization import SerializableInput, make_serializable

class ScalarFoldResult(TypedDict):
    fold_idx: int
    metrics: FoldMetrics
    n_train: int
    n_val: int


@dataclass(frozen=True, slots=True)
class LightgbmArtifactPublication:
    selection: ForecastingWellSelection
    split_identity: ForecastingSplitIdentity
    horizon: int
    sample_well_names: tuple[str, ...]
    output_dir: Path


def canonical_lightgbm_cv_folds(
    fold_results: list[ScalarFoldResult],
) -> list[SerializableInput]:
    return [
        {
            "fold_idx": fold["fold_idx"],
            "metrics": direct_metric_summary(
                fold["metrics"], FORECASTING_METRIC_NAMES
            ),
            "n_train": fold["n_train"],
            "n_val": fold["n_val"],
        }
        for fold in fold_results
    ]


def complete_and_persist_lightgbm_result(
    result: dict[str, SerializableInput],
    publication: LightgbmArtifactPublication,
) -> tuple[dict[str, ContractValue], Path]:
    artifact = build_forecasting_artifact_contract(
        publication.selection,
        publication.horizon,
    )
    output_path = publication.output_dir / artifact.filename
    well_counts: dict[str, ContractValue] = {
        well: sum(name == well for name in publication.sample_well_names)
        for well in publication.selection.selected_wells
    }
    dataset_metadata: dict[str, ContractValue] = {
        **publication.selection.metadata(),
        **publication.split_identity.metadata(),
        "well_counts": well_counts,
        "length": len(publication.sample_well_names),
    }
    complete_result = artifact.complete_result_payload(
        result,
        dataset_metadata,
        output_path,
    )
    document = json.dumps(
        make_serializable(complete_result), indent=2, allow_nan=False
    )
    atomic_write_text(output_path, document)
    return complete_result, output_path
