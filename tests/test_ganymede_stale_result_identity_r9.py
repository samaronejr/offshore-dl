from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import TYPE_CHECKING, Protocol

import pytest

from offshore_dl.data.forecasting_artifact_contract import (
    ForecastingSplitIdentity,
    build_forecasting_artifact_contract,
)
from offshore_dl.data.forecasting_well_selection import ContractValue
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from scripts import run_ganymede_ensemble
from scripts import run_production_ganymede
from tests.forecasting_final_result_r15_support import (
    SyntheticForecastingDataset,
    SyntheticRunner,
    synthetic_ganymede_dataset,
)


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
    ) -> tuple[dict[str, ContractValue] | None, str | None]: ...


if TYPE_CHECKING:
    resolve_model_bundle: _ResolveModelBundle
else:
    resolve_model_bundle = getattr(run_ganymede_ensemble, "_resolve_model_bundle")


@pytest.mark.parametrize(
    ("replacement", "strict_error"),
    (
        (
            '"dataset": "ganymede", "dataset": null',
            "duplicate JSON object member 'dataset'",
        ),
        ('"horizon": NaN', "non-finite JSON constant 'NaN'"),
        ('"horizon": Infinity', "non-finite JSON constant 'Infinity'"),
    ),
)
def test_tcn_multiwell_existing_artifact_uses_strict_json_as_sole_boundary(
    tmp_path: Path,
    replacement: str,
    strict_error: str,
) -> None:
    # Given: malformed result bytes whose permissive projection changes identity.
    dataset = synthetic_ganymede_dataset(run_production_ganymede, horizon=14)
    result_root = tmp_path / "results"
    artifact_path = result_root / "tcn" / "ganymede_h14_multi_well.json"
    artifact_path.parent.mkdir(parents=True)
    split_identity = ForecastingSplitIdentity(
        dataset.selection.dataset_name,
        dataset.selection.selection_fingerprint,
        dataset.selection.well_mode,
        dataset.selection.selected_wells,
        "a" * 64,
        "b" * 64,
        tuple((well, "c" * 64) for well in dataset.selection.selected_wells),
        90,
        14,
        0,
        False,
    )
    payload: dict[str, ContractValue] = {
        "status": "ok",
        "dataset": "ganymede",
        "horizon": 14,
        **dataset.selection.metadata(),
        **split_identity.metadata(),
        "test_metrics": {"mae": 1.0},
        "n_train": 3,
        "n_test": 1,
        "n_cv_folds": 1,
        "cv_fold_results": [{"fold_idx": 0}],
    }
    document = json.dumps(payload, allow_nan=False)
    if replacement.startswith('"dataset"'):
        document = document.replace('"dataset": "ganymede"', replacement, 1)
    else:
        document = document.replace('"horizon": 14', replacement, 1)
    _ = artifact_path.write_text(document)
    before = artifact_path.read_bytes()

    # When: the real TCN --skip-existing helper validates the stored bytes.
    completed = subprocess.run(
        [sys.executable, "scripts/_run_tcn_multiwell_only.py"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=False,
        text=True,
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "OFFSHORE_DL_RESULTS_DIR": str(result_root),
        },
        timeout=30,
    )

    # Then: strict parsing owns the failure and no false skip or write occurs.
    combined_output = completed.stdout + completed.stderr
    assert completed.returncode != 0, combined_output
    assert strict_error in combined_output
    assert "SKIP" not in combined_output
    assert artifact_path.read_bytes() == before


def test_tcn_multiwell_existing_artifact_fails_closed_on_json_mismatch(
    tmp_path: Path,
) -> None:
    dataset = synthetic_ganymede_dataset(run_production_ganymede, horizon=14)
    result_root = tmp_path / "results"
    for horizon in (14, 30, 90):
        split_identity = ForecastingSplitIdentity(
            dataset.selection.dataset_name,
            dataset.selection.selection_fingerprint,
            dataset.selection.well_mode,
            dataset.selection.selected_wells,
            "a" * 64,
            "b" * 64,
            tuple((well, "c" * 64) for well in dataset.selection.selected_wells),
            90,
            horizon,
            0,
            False,
        )
        artifact_path = result_root / "tcn" / f"ganymede_h{horizon}_multi_well.json"
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        _ = artifact_path.write_text(
            json.dumps(
                {
                    "status": "ok",
                    "dataset": "stale" if horizon == 14 else "ganymede",
                    "horizon": horizon,
                    **dataset.selection.metadata(),
                    **split_identity.metadata(),
                    "test_metrics": {"mae": 1.0},
                    "n_train": 3,
                    "n_test": 1,
                    "n_cv_folds": 1,
                    "cv_fold_results": [{"fold_idx": 0}],
                },
                allow_nan=False,
            )
        )

    completed = subprocess.run(
        [sys.executable, "scripts/_run_tcn_multiwell_only.py"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=False,
        text=True,
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "OFFSHORE_DL_RESULTS_DIR": str(result_root),
        },
        timeout=30,
    )

    assert completed.returncode != 0
    assert "well_selection_mismatch" in completed.stdout + completed.stderr


def test_ganymede_ensemble_rejects_stale_self_consistent_predictions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    current_dataset = synthetic_ganymede_dataset(run_production_ganymede)
    stored_split = ForecastingSplitIdentity(
        current_dataset.selection.dataset_name,
        current_dataset.selection.selection_fingerprint,
        current_dataset.selection.well_mode,
        current_dataset.selection.selected_wells,
        "d" * 64,
        "e" * 64,
        tuple((well, "f" * 64) for well in current_dataset.selection.selected_wells),
        90,
        7,
        0,
        False,
    )
    result_root = tmp_path / "results"
    stored_dataset = SyntheticForecastingDataset(
        current_dataset.selection,
        7,
        stored_split,
    )
    artifact = build_forecasting_artifact_contract(
        stored_dataset.selection,
        7,
    )
    artifact_path = result_root / "model_a" / artifact.filename
    payload = artifact.complete_result_payload(
        SyntheticRunner(stored_dataset).result(),
        stored_dataset.get_metadata(),
        artifact_path,
    )
    artifact_path.parent.mkdir(parents=True)
    _ = artifact_path.write_text(json.dumps(payload, allow_nan=False))

    monkeypatch.setattr(run_ganymede_ensemble, "RESULTS_DIR", result_root)

    with pytest.raises(PreprocessingContractError) as raised:
        _ = resolve_model_bundle(
            "model_a",
            7,
            1,
            "cpu",
            None,
            False,
            current_dataset.split_identity,
        )

    assert raised.value.code == "well_selection_mismatch"
    assert raised.value.field == "ganymede.ensemble.model_a.stored_result"
    assert not (result_root / "ensemble_stack" / artifact.filename).exists()
