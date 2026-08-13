from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

import numpy as np
import pytest

from offshore_dl.data.forecasting_well_selection import (
    ForecastingSplitIdentity,
    build_forecasting_artifact_contract,
)
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from offshore_dl.utils.serialization import make_serializable
from offshore_dl.utils.serialization import JsonValue
from scripts import run_ganymede_ensemble
from scripts import run_production_ganymede
from tests.forecasting_final_result_r15_support import (
    SyntheticRunner,
)
from tests.forecasting_r14_support import synthetic_forecasting_dataset


class _StoredBundle(TypedDict):
    source: str


class _ResolveModelBundle(Protocol):
    def __call__(
        self,
        model_name: str,
        horizon: int,
        batch_size: int,
        device: str,
        max_epochs: int | None,
        retrain_trained_models: bool,
        current_split_identity: ForecastingSplitIdentity,
        /,
    ) -> tuple[_StoredBundle | None, str | None]: ...


if TYPE_CHECKING:
    resolve_model_bundle: _ResolveModelBundle
else:
    resolve_model_bundle = getattr(run_ganymede_ensemble, "_resolve_model_bundle")


def _matrix(*rows: tuple[float, ...]) -> list[JsonValue]:
    matrix: list[JsonValue] = []
    for row in rows:
        values: list[JsonValue] = []
        values.extend(row)
        matrix.append(values)
    return matrix


def test_ensemble_valid_stored_payload_supplies_reusable_bundle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a valid strict-reusable stored result with current split identity.
    dataset = synthetic_forecasting_dataset(run_production_ganymede)
    result_root = tmp_path / "results"
    artifact = build_forecasting_artifact_contract(dataset.selection, 7)
    artifact_path = result_root / "lstm" / artifact.filename
    artifact_path.parent.mkdir(parents=True)
    payload = SyntheticRunner(dataset).result()
    complete = artifact.complete_result_payload(
        payload,
        dataset.get_metadata(),
        artifact_path,
    )
    _ = artifact_path.write_text(json.dumps(complete, allow_nan=False))
    monkeypatch.setattr(run_ganymede_ensemble, "RESULTS_DIR", result_root)

    # When: the ensemble resolves the stored prediction source.
    bundle, error = resolve_model_bundle(
        "lstm", 7, 1, "cpu", None, False, dataset.split_identity
    )

    # Then: the canonical stored bundle is accepted unchanged.
    assert error is None
    assert bundle is not None
    assert bundle["source"] == "stored_result"


@pytest.mark.parametrize(
    "invalid_kind",
    (
        "unavailable",
        "skipped",
        "error",
        "empty_metrics",
        "empty_counts",
        "malformed_cv",
        "ambiguous_evidence",
        "malformed_test_metrics",
        "malformed_instance_ids",
        "prediction_row_count_mismatch",
        "prediction_row_shape_mismatch",
        "prediction_wrong_horizon",
        "prediction_nonfinite",
    ),
)
def test_ensemble_stored_consumer_rejects_nonreusable_current_identity_payload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invalid_kind: str,
) -> None:
    # Given: strict JSON with current identity and arrays but invalid completion evidence.
    dataset = synthetic_forecasting_dataset(run_production_ganymede)
    result_root = tmp_path / "results"
    artifact = build_forecasting_artifact_contract(dataset.selection, 7)
    artifact_path = result_root / "lstm" / artifact.filename
    artifact_path.parent.mkdir(parents=True)
    payload = SyntheticRunner(dataset).result()
    payload.update(
        {
            "dataset": "ganymede",
            "horizon": 7,
            **dataset.selection.metadata(),
            **dataset.split_identity.metadata(),
        }
    )
    if invalid_kind in {"unavailable", "skipped", "error"}:
        payload["status"] = invalid_kind
    elif invalid_kind == "empty_metrics":
        payload["test_metrics"] = {}
    elif invalid_kind == "empty_counts":
        payload["n_train"] = 0
    elif invalid_kind == "malformed_cv":
        cv_fold_results = payload["cv_fold_results"]
        assert isinstance(cv_fold_results, list)
        first_fold = cv_fold_results[0]
        assert isinstance(first_fold, dict)
        first_fold["metrics"] = {}
    elif invalid_kind == "ambiguous_evidence":
        payload["result_evidence"] = {
            "kind": "ensemble_stack",
            "model_count": 2,
        }
    elif invalid_kind == "malformed_test_metrics":
        payload["test_metrics"] = {"mae": "not-a-metric"}
    else:
        cv_fold_results = payload["cv_fold_results"]
        assert isinstance(cv_fold_results, list)
        first_fold = cv_fold_results[0]
        assert isinstance(first_fold, dict)
        if invalid_kind == "malformed_instance_ids":
            first_fold["instance_ids"] = "not-an-identity-sequence"
        elif invalid_kind == "prediction_row_count_mismatch":
            first_fold["targets"] = _matrix((1.0,) * 7)
        elif invalid_kind == "prediction_row_shape_mismatch":
            first_fold["predictions"] = [[1.0, 2.0], [3.0, 4.0]]
            first_fold["targets"] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        elif invalid_kind == "prediction_wrong_horizon":
            first_fold["predictions"] = [[1.0, 2.0], [3.0, 4.0]]
            first_fold["targets"] = [[1.0, 2.0], [3.0, 4.0]]
        else:
            first_fold["predictions"] = _matrix(
                (float("inf"),) * 7,
                (2.0,) * 7,
            )
    _ = artifact_path.write_text(
        json.dumps(make_serializable(payload), allow_nan=False)
    )
    original = artifact_path.read_bytes()
    monkeypatch.setattr(run_ganymede_ensemble, "RESULTS_DIR", result_root)

    if invalid_kind in {"unavailable", "skipped", "error"}:
        bundle, error = resolve_model_bundle(
            "lstm", 7, 1, "cpu", None, False, dataset.split_identity
        )
        assert bundle is None
        assert (
            error
            == "missing sample-level predictions and no checkpoint-free inference path"
        )
        assert artifact_path.read_bytes() == original
        return

    # When / Then: invalid stored arrays are rejected before bundle construction.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = resolve_model_bundle(
            "lstm", 7, 1, "cpu", None, False, dataset.split_identity
        )
    assert raised.value.code == "well_selection_mismatch"
    assert artifact_path.read_bytes() == original


@pytest.mark.parametrize("mutation", ("duplicate", "mismatch", "order"))
def test_ensemble_requires_exact_unique_identity_population_and_order(
    mutation: str,
) -> None:
    align_indices = cast(
        Callable[
            [Sequence[Mapping[str, np.ndarray]], str],
            tuple[np.ndarray, list[np.ndarray], np.ndarray],
        ],
        cast(object, getattr(run_ganymede_ensemble, "_align_indices")),
    )
    first = {
        "test_indices": np.array([2, 4]),
        "test_predictions": np.array([[1.0], [2.0]]),
        "test_targets": np.array([[3.0], [4.0]]),
    }
    second = {
        "test_indices": np.array([2, 4]),
        "test_predictions": np.array([[5.0], [6.0]]),
        "test_targets": np.array([[3.0], [4.0]]),
    }
    if mutation == "duplicate":
        second["test_indices"] = np.array([2, 2])
    elif mutation == "mismatch":
        second["test_indices"] = np.array([2, 5])
    else:
        second["test_indices"] = np.array([4, 2])
        second["test_targets"] = np.array([[4.0], [3.0]])

    with pytest.raises(ValueError, match="identity population"):
        _ = align_indices([first, second], "test")
