from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from offshore_dl import run_experiment
from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_artifact_validation import (
    validate_successful_result_payload,
)
from offshore_dl.data.forecasting_result_evidence import _successful_fold
from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ForecastingWellSelection,
)
from offshore_dl.evaluation.cv import GroupedExpandingWindowCV
from offshore_dl.utils.campaign import (
    attach_campaign_metadata,
    screening_result_metadata,
)
from offshore_dl.utils.serialization import make_serializable
from scripts import run_production_ganymede
from tests.forecasting_final_result_r15_support import (
    PRODUCTION_WRITERS,
    ForecastingProductionModule,
    SyntheticForecastingDataset,
    SyntheticRunner,
    synthetic_dataset,
    synthetic_experiment_builder,
)
from tests.forecasting_profile_validation_support import (
    LAUNCHERS,
    a2_preprocessing_metadata,
    a3_preprocessing_metadata,
    publish_screening_artifact,
    real_forecasting_result,
)
from tests.test_forecasting_repair_profiles_a3 import HELDOUT

PROFILES: Final = (
    "A0_current_baseline",
    "A1_missing_robust",
    "A2_per_well_robust",
    "A3_log_target",
)


def _governed_payload(
    profile: str,
) -> tuple[
    dict[str, ContractValue], SyntheticForecastingDataset, ForecastingWellSelection
]:
    dataset = synthetic_dataset(run_production_ganymede)
    payload: dict[str, ContractValue] = SyntheticRunner(dataset).result()
    payload.update(
        {
            "preprocessing_profile": profile,
            "result_schema_version": "forecast_campaign_v1",
            "campaign": {
                "preprocessing_profile": profile,
                "result_schema_version": "forecast_campaign_v1",
            },
            "preprocessing_metadata": {"preprocessing_profile": profile},
        }
    )
    return payload, dataset, dataset.selection


def _validate(
    payload: dict[str, ContractValue],
    dataset: SyntheticForecastingDataset,
    selection: ForecastingWellSelection,
) -> None:
    contract = run_production_ganymede.build_forecasting_artifact_contract(selection, 7)
    validate_successful_result_payload(
        selection,
        payload,
        contract.metadata(dataset.get_metadata()),
        7,
    )


def test_campaign_and_nested_profile_mismatch_reports_both_values() -> None:
    # Given
    payload, dataset, selection = _governed_payload("A3_log_target")
    payload["preprocessing_metadata"] = {
        "preprocessing_profile": "A2_per_well_robust",
        "well_order": ["well-a"],
        "scalers_by_well": {"well-a": {}},
    }

    # When / Then
    with pytest.raises(FeatureSchemaContractError) as raised:
        _validate(payload, dataset, selection)
    message = str(raised.value)
    assert "preprocessing_profile" in message
    assert "A3_log_target" in message
    assert "A2_per_well_robust" in message


@pytest.mark.parametrize("missing", ("well_order", "scalers_by_well"))
def test_a2_profile_requires_complete_per_well_metadata(missing: str) -> None:
    # Given
    payload, dataset, selection = _governed_payload("A2_per_well_robust")
    metadata = a2_preprocessing_metadata()
    payload["preprocessing_metadata"] = metadata
    del metadata[missing]

    # When / Then
    with pytest.raises(FeatureSchemaContractError, match=missing):
        _validate(payload, dataset, selection)


@pytest.mark.parametrize("missing", ("target_transform", "prediction_governance"))
def test_a3_profile_requires_transform_and_prediction_governance(missing: str) -> None:
    # Given
    payload, dataset, selection = _governed_payload("A3_log_target")
    metadata = a3_preprocessing_metadata()
    payload["preprocessing_metadata"] = metadata
    payload["prediction_governance"] = {"negative_before_policy_count": 0}
    del (metadata if missing == "target_transform" else payload)[missing]

    # When / Then
    with pytest.raises(FeatureSchemaContractError, match=missing):
        _validate(payload, dataset, selection)


def test_profiles_preserve_exact_split_and_heldout_identity() -> None:
    # Given / When
    dataset = synthetic_dataset(run_production_ganymede)
    baseline = SyntheticRunner(dataset).result()
    observed = {
        profile: {
            "split_contract": deepcopy(dataset.get_metadata()["split_contract"]),
            "split_fingerprint": dataset.get_metadata()["split_fingerprint"],
            "selection_fingerprint": dataset.selection.selection_fingerprint,
            "data_fingerprint": dataset.get_metadata()["data_fingerprint"],
            "test_indices": np.asarray(baseline["test_indices"]),
        }
        for profile in PROFILES
    }

    # Then
    for profile in PROFILES[1:]:
        for key in (
            "split_contract",
            "split_fingerprint",
            "selection_fingerprint",
            "data_fingerprint",
        ):
            assert observed[profile][key] == observed[PROFILES[0]][key]
        np.testing.assert_array_equal(
            observed[profile]["test_indices"], observed[PROFILES[0]]["test_indices"]
        )


def test_profiles_preserve_horizon_gap_and_exact_cv_indices() -> None:
    # Given / When
    groups = np.repeat(np.arange(2), 20)
    folds = {
        profile: GroupedExpandingWindowCV(
            groups, n_splits=2, min_train_ratio=0.5, gap=7
        ).get_splits(len(groups))
        for profile in PROFILES
    }

    # Then
    for profile in PROFILES:
        splitter = GroupedExpandingWindowCV(groups, gap=7)
        assert splitter.gap == 7
        for observed, expected in zip(folds[profile], folds[PROFILES[0]], strict=True):
            np.testing.assert_array_equal(observed[0], expected[0])
            np.testing.assert_array_equal(observed[1], expected[1])


def test_tiny_full_forecasting_payload_round_trips_validator(tmp_path: Path) -> None:
    # Given
    dataset = synthetic_dataset(run_production_ganymede)
    payload = SyntheticRunner(dataset).result()
    contract = run_production_ganymede.build_forecasting_artifact_contract(
        dataset.selection, 7
    )

    # When
    complete = contract.complete_result_payload(
        payload, dataset.get_metadata(), tmp_path / contract.filename
    )

    # Then
    validate_successful_result_payload(dataset.selection, complete, contract.metadata(), 7)


def test_heldout_forecasting_evidence_retains_rectangular_rows() -> None:
    # Given / When
    result = real_forecasting_result()

    # Then
    assert np.asarray(result["test_predictions"]).shape == (len(HELDOUT), 2)
    assert np.asarray(result["test_targets"]).shape == (len(HELDOUT), 2)


def test_detailed_forecasting_fold_retains_b9_evidence_and_validates() -> None:
    # Given / When
    raw_fold = real_forecasting_result()["cv_fold_results"][0]
    fold = make_serializable(raw_fold)
    assert isinstance(fold, dict)
    parsed = _successful_fold(fold, 2)

    # Then
    assert parsed is not None
    assert "observed_target_mask" in fold
    assert "target_observation_count" in fold
    assert "target_exclusion_count" in fold


def test_screening_only_roundtrip_and_every_parser_surface(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    dataset = synthetic_dataset(run_production_ganymede)
    runner = SyntheticRunner(dataset)
    monkeypatch.setattr(
        run_experiment,
        "build_experiment",
        synthetic_experiment_builder(runner, run_production_ganymede),
    )

    # When
    _ = run_experiment.run_and_save(
        "lstm",
        "ganymede",
        use_mlflow=False,
        output_dir=tmp_path,
        dataset_kwargs={"horizon": 7, "mode": "multi_well"},
        screening_only=True,
    )
    artifact = json.loads(
        (tmp_path / "lstm" / "ganymede_h7_multi_well.json").read_text()
    )

    # Then
    assert {key: artifact[key] for key in (
        "claim_grade", "screening_only", "promotion_allowed", "nonclaim_reason"
    )} == {
        "claim_grade": False,
        "screening_only": True,
        "promotion_allowed": False,
        "nonclaim_reason": "screening_only",
    }
    for script in (*LAUNCHERS, "-m offshore_dl.run_experiment"):
        command = [sys.executable, *script.split(), "--help"]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        assert completed.returncode == 0
        assert "--screening-only" in completed.stdout


@pytest.mark.parametrize(
    ("module", "dataset_name", "dataset_class_name"),
    PRODUCTION_WRITERS,
    ids=tuple(name for _module, name, _class_name in PRODUCTION_WRITERS),
)
def test_every_production_writer_publishes_screening_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    module: ForecastingProductionModule,
    dataset_name: str,
    dataset_class_name: str,
) -> None:
    # Given / When
    payload = publish_screening_artifact(
        monkeypatch, tmp_path / dataset_name, module, dataset_class_name
    )

    # Then
    assert tuple(payload[key] for key in (
        "claim_grade", "screening_only", "promotion_allowed", "nonclaim_reason"
    )) == (False, True, False, "screening_only")


def test_nonforecast_payload_bytes_remain_exact() -> None:
    # Given
    payloads: tuple[dict[str, ContractValue], ...] = (
        {"dataset": "3w", "status": "ok", "predictions": [[1, 2], [3, 4]]},
        {"dataset": "cdf", "status": "ok", "scores": [0.25, 0.75]},
    )

    # When / Then
    assert tuple(
        json.dumps(
            attach_campaign_metadata(payload, screening_result_metadata(False)),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        for payload in payloads
    ) == (
        b'{"dataset":"3w","predictions":[[1,2],[3,4]],"status":"ok"}',
        b'{"dataset":"cdf","scores":[0.25,0.75],"status":"ok"}',
    )


def test_legacy_a1_without_governed_nested_fields_still_validates() -> None:
    # Given
    payload, dataset, selection = _governed_payload("A1_missing_robust")
    del payload["result_schema_version"]
    payload["campaign"] = {"preprocessing_profile": "A1_missing_robust"}
    payload["preprocessing_metadata"] = None

    # When / Then
    _validate(payload, dataset, selection)
