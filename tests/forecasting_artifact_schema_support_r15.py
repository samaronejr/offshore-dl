from __future__ import annotations

from pathlib import Path


from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ForecastingArtifactContract,
    ForecastingSplitIdentity,
    ForecastingWellSelection,
    WellMode,
    build_forecasting_artifact_contract,
    resolve_forecasting_well_selection,
)
from tests.forecasting_artifact_schema_cases_r15 import (
    ObservableCase,
    simple_payload_updates,
)
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_well_selection_r2_support import config, well_policy


def _cv_case(fold: ContractValue) -> dict[str, ContractValue]:
    return {"cv_fold_results": [fold]}


def _matrix(*rows: tuple[float, ...]) -> ContractValue:
    matrix: list[ContractValue] = []
    for row in rows:
        values: list[ContractValue] = []
        values.extend(row)
        matrix.append(values)
    return matrix


def _selection_and_contract(
    dataset_name: DatasetName,
    mode: WellMode,
) -> tuple[ForecastingWellSelection, ForecastingArtifactContract, str]:
    cfg = config(dataset_name)
    eligible, _excluded = well_policy(cfg)
    requested = eligible[0] if mode == "per_well" else None
    selection = resolve_forecasting_well_selection(cfg, mode, requested)
    return selection, build_forecasting_artifact_contract(selection, 7), eligible[1]


def _mutated_payload(
    case_name: ObservableCase,
    contract: ForecastingArtifactContract,
    output_path: Path,
    stale_well: str,
) -> dict[str, ContractValue]:
    split_identity = ForecastingSplitIdentity(
        contract.selection.dataset_name,
        contract.selection.selection_fingerprint,
        contract.selection.well_mode,
        contract.selection.selected_wells,
        "a" * 64,
        "b" * 64,
        tuple((well, "c" * 64) for well in contract.selection.selected_wells),
        90,
        contract.horizon,
        0,
        False,
    )
    payload: dict[str, ContractValue] = {
        "dataset": contract.selection.dataset_name,
        "horizon": contract.horizon,
        **contract.metadata(),
        **split_identity.metadata(),
        "status": "ok",
        "test_metrics": {"mae": 1.0},
        "n_train": 3,
        "n_test": 1,
        "test_indices": [0],
        "test_predictions": _matrix((0.0,) * contract.horizon),
        "test_targets": _matrix((1.0,) * contract.horizon),
        "n_cv_folds": 1,
        "cv_fold_results": [
            {
                "fold_idx": 0,
                "metrics": {"mae": 1.0},
                "n_train": 2,
                "n_val": 1,
            }
        ],
    }
    updates = simple_payload_updates(contract, output_path, stale_well)
    updates.update(
        {
            "cv_entry_null": _cv_case(None),
            "cv_entry_scalar": _cv_case("junk"),
            "cv_entry_empty_mapping": _cv_case({}),
            "cv_entry_unknown_mapping": _cv_case({"unexpected": "shape"}),
            "cv_entry_extra_field": _cv_case(
                {
                    "fold_idx": 0,
                    "metrics": {"mae": 1.0},
                    "n_train": 2,
                    "n_val": 1,
                    "unexpected": "shape",
                }
            ),
            "cv_entry_partial_mapping": _cv_case(
                {"fold_idx": 0, "metrics": {"mae": 1.0}}
            ),
            "cv_metric_nonfinite": _cv_case(
                {
                    "fold_idx": 0,
                    "metrics": {"mae": float("inf")},
                    "n_train": 2,
                    "n_val": 1,
                }
            ),
            "cv_metric_malformed": _cv_case(
                {
                    "fold_idx": 0,
                    "metrics": {"mae": "not-a-metric"},
                    "n_train": 2,
                    "n_val": 1,
                }
            ),
            "cv_prediction_nonfinite": _cv_case(
                {
                    "fold_idx": 0,
                    "metrics": {"mae": 1.0},
                    "sample_indices": [0],
                    "instance_ids": None,
                    "predictions": [[float("inf")]],
                    "targets": [[1.0]],
                    "history": {"best_epoch": 0},
                    "cost": {},
                    "mase_seasonal_period": 1,
                    "target_normalization_metadata": None,
                    "preprocessing_metadata": None,
                    "model_shape_metadata": {"parameter_count": 1},
                }
            ),
            "cv_prediction_count_mismatch": _cv_case(
                {
                    "fold_idx": 0,
                    "metrics": {"mae": 1.0},
                    "sample_indices": [0, 1],
                    "instance_ids": None,
                    "predictions": [[1.0]],
                    "targets": [[1.0]],
                    "history": {"best_epoch": 0},
                    "cost": {},
                    "mase_seasonal_period": 1,
                    "target_normalization_metadata": None,
                    "preprocessing_metadata": None,
                    "model_shape_metadata": {"parameter_count": 1},
                }
            ),
            "cv_prediction_row_count_mismatch": _cv_case(
                {
                    "fold_idx": 0,
                    "metrics": {"mae": 1.0},
                    "sample_indices": [0, 1],
                    "instance_ids": None,
                    "predictions": _matrix((1.0,) * 7, (2.0,) * 7),
                    "targets": _matrix((1.0,) * 7),
                    "history": {"best_epoch": 0},
                    "cost": {},
                    "mase_seasonal_period": 1,
                    "target_normalization_metadata": None,
                    "preprocessing_metadata": None,
                    "model_shape_metadata": {"parameter_count": 1},
                }
            ),
            "cv_prediction_row_shape_mismatch": _cv_case(
                {
                    "fold_idx": 0,
                    "metrics": {"mae": 1.0},
                    "sample_indices": [0, 1],
                    "instance_ids": None,
                    "predictions": [[1.0, 2.0], [3.0, 4.0]],
                    "targets": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                    "history": {"best_epoch": 0},
                    "cost": {},
                    "mase_seasonal_period": 1,
                    "target_normalization_metadata": None,
                    "preprocessing_metadata": None,
                    "model_shape_metadata": {"parameter_count": 1},
                }
            ),
            "cv_prediction_wrong_horizon": _cv_case(
                {
                    "fold_idx": 0,
                    "metrics": {"mae": 1.0},
                    "sample_indices": [0, 1],
                    "instance_ids": None,
                    "predictions": [[1.0, 2.0], [3.0, 4.0]],
                    "targets": [[1.0, 2.0], [3.0, 4.0]],
                    "history": {"best_epoch": 0},
                    "cost": {},
                    "mase_seasonal_period": 1,
                    "target_normalization_metadata": None,
                    "preprocessing_metadata": None,
                    "model_shape_metadata": {"parameter_count": 1},
                }
            ),
            "cv_instance_ids_malformed": _cv_case(
                {
                    "fold_idx": 0,
                    "metrics": {"mae": 1.0},
                    "sample_indices": [0, 1],
                    "instance_ids": "not-an-identity-sequence",
                    "predictions": _matrix((1.0,) * 7, (2.0,) * 7),
                    "targets": _matrix((1.0,) * 7, (2.0,) * 7),
                    "history": {"best_epoch": 0},
                    "cost": {},
                    "mase_seasonal_period": 1,
                    "target_normalization_metadata": None,
                    "preprocessing_metadata": None,
                    "model_shape_metadata": {"parameter_count": 1},
                }
            ),
            "cv_instance_ids_valid": _cv_case(
                {
                    "fold_idx": 0,
                    "metrics": {"mae": 1.0},
                    "sample_indices": [0, 1],
                    "instance_ids": ["window-0", "window-1"],
                    "predictions": _matrix((1.0,) * 7, (2.0,) * 7),
                    "targets": _matrix((1.0,) * 7, (2.0,) * 7),
                    "history": {"best_epoch": 0},
                    "cost": {},
                    "mase_seasonal_period": 1,
                    "target_normalization_metadata": None,
                    "preprocessing_metadata": None,
                    "model_shape_metadata": {"parameter_count": 1},
                }
            ),
            "cv_n_train_zero": _cv_case(
                {
                    "fold_idx": 0,
                    "metrics": {"mae": 1.0},
                    "n_train": 0,
                    "n_val": 1,
                }
            ),
            "cv_n_val_negative": _cv_case(
                {
                    "fold_idx": 0,
                    "metrics": {"mae": 1.0},
                    "n_train": 2,
                    "n_val": -1,
                }
            ),
        }
    )
    payload.update(updates[case_name])
    return {} if case_name == "empty_payload" else payload


def _expected(mode: WellMode, per_well: bool, multi_well: bool) -> bool:
    return {"per_well": per_well, "multi_well": multi_well}[mode]


selection_and_contract = _selection_and_contract
mutated_payload = _mutated_payload
expected_acceptance = _expected
