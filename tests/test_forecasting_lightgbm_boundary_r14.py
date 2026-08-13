from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from offshore_dl.data import ganymede_lightgbm_artifact
from offshore_dl.data.forecasting_artifact_contract import ArtifactSelection
from offshore_dl.data.forecasting_well_selection import (
    build_forecasting_artifact_contract,
)
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from offshore_dl.evaluation.scalar_metric import parse_json_value
from offshore_dl.utils.serialization import make_serializable
from scripts import run_ganymede_lightgbm
from tests.forecasting_lightgbm_r17_support import (
    AmbiguousArtifactContract,
    CountMismatchedCv,
    EmptyOuterHoldout,
    FeatureImportanceModel,
    NoFoldCv,
    install_valid_lightgbm_boundary,
    run_lightgbm_horizon,
)


def test_lightgbm_valid_final_payload_round_trips_strict_reuse(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset, _supervised = install_valid_lightgbm_boundary(monkeypatch)

    result = run_lightgbm_horizon(
        "configs/data/ganymede.yaml", 7, None, tmp_path
    )

    artifact = build_forecasting_artifact_contract(dataset.selection, 7)
    artifact_path = tmp_path / artifact.filename
    stored = parse_json_value(artifact_path.read_text())
    assert isinstance(stored, dict)
    assert stored == make_serializable(result)
    assert artifact.validate_existing(stored, artifact_path) == artifact.metadata()


def test_lightgbm_capped_payload_is_explicitly_nonclaim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset, _supervised = install_valid_lightgbm_boundary(monkeypatch)

    result = run_lightgbm_horizon(
        "configs/data/ganymede.yaml", 7, 1, tmp_path
    )

    assert result["status"] == "diagnostic"
    assert result["claim_grade"] is False
    assert result["nonclaim_reason"] == "max_samples"
    artifact = build_forecasting_artifact_contract(dataset.selection, 7)
    artifact_path = tmp_path / artifact.filename
    with pytest.raises(PreprocessingContractError):
        _ = artifact.validate_existing(result, artifact_path)


@pytest.mark.parametrize(
    "invalid_kind",
    ("empty_metrics", "empty_counts", "count_mismatch", "ambiguous_evidence"),
)
def test_lightgbm_final_writer_rejects_nonreusable_payload_before_replace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invalid_kind: str,
) -> None:
    dataset, _supervised = install_valid_lightgbm_boundary(monkeypatch)
    artifact = build_forecasting_artifact_contract(dataset.selection, 7)
    artifact_path = tmp_path / artifact.filename
    _ = artifact_path.write_bytes(b"existing-lightgbm-result\n")
    original = artifact_path.read_bytes()
    if invalid_kind == "empty_metrics":
        def empty_evaluation(
            data: run_ganymede_lightgbm.SupervisedData,
            train_idx: NDArray[np.int64],
            eval_idx: NDArray[np.int64],
            params: dict[str, float | int],
            mase_seasonal_period: int,
        ) -> tuple[dict[str, float], list[FeatureImportanceModel]]:
            _ = (data, train_idx, eval_idx, params, mase_seasonal_period)
            return {}, [FeatureImportanceModel(np.ones(2))]

        monkeypatch.setattr(
            run_ganymede_lightgbm,
            "_evaluate_split",
            empty_evaluation,
        )
    elif invalid_kind == "empty_counts":
        monkeypatch.setattr(
            run_ganymede_lightgbm,
            "GroupedTemporalHoldoutSplitter",
            EmptyOuterHoldout,
        )
        monkeypatch.setattr(
            run_ganymede_lightgbm,
            "GroupedExpandingWindowCV",
            NoFoldCv,
        )
    elif invalid_kind == "count_mismatch":
        monkeypatch.setattr(
            run_ganymede_lightgbm,
            "GroupedExpandingWindowCV",
            CountMismatchedCv,
        )
    else:
        real_builder = build_forecasting_artifact_contract

        def ambiguous_builder(
            selection: ArtifactSelection,
            horizon: int,
        ) -> AmbiguousArtifactContract:
            return AmbiguousArtifactContract(real_builder(selection, horizon))

        monkeypatch.setattr(
            ganymede_lightgbm_artifact,
            "build_forecasting_artifact_contract",
            ambiguous_builder,
        )

    with pytest.raises(PreprocessingContractError) as raised:
        _ = run_lightgbm_horizon(
            "configs/data/ganymede.yaml", 7, None, tmp_path
        )
    assert raised.value.code == "well_selection_mismatch"
    assert artifact_path.read_bytes() == original


def test_lightgbm_rejects_before_creating_absent_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset, _supervised = install_valid_lightgbm_boundary(monkeypatch)
    real_builder = build_forecasting_artifact_contract

    def ambiguous_builder(
        selection: ArtifactSelection,
        horizon: int,
    ) -> AmbiguousArtifactContract:
        return AmbiguousArtifactContract(real_builder(selection, horizon))

    monkeypatch.setattr(
        ganymede_lightgbm_artifact,
        "build_forecasting_artifact_contract",
        ambiguous_builder,
    )
    output_root = tmp_path / "absent-lightgbm-root"

    with pytest.raises(PreprocessingContractError) as raised:
        _ = run_lightgbm_horizon(
            "configs/data/ganymede.yaml", 7, None, output_root
        )

    assert raised.value.code == "well_selection_mismatch"
    assert not output_root.exists()
    assert dataset.selection.dataset_name == "ganymede"


def test_lightgbm_replace_failure_rolls_back_absent_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    _dataset, _supervised = install_valid_lightgbm_boundary(monkeypatch)
    output_root = tmp_path / "interrupted-lightgbm-root"

    def interrupt_replace(
        _source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        _target: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        _ = (src_dir_fd, dst_dir_fd)
        raise OSError("synthetic LightGBM replace interruption")

    monkeypatch.setattr(os, "replace", interrupt_replace)

    # When / Then
    with pytest.raises(OSError, match="synthetic LightGBM replace interruption"):
        _ = run_lightgbm_horizon(
            "configs/data/ganymede.yaml", 7, None, output_root
        )
    assert not output_root.exists()
