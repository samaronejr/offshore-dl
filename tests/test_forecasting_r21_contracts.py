from __future__ import annotations

import json
from pathlib import Path

import pytest

from offshore_dl.analysis import compare
from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_artifact_consumer import (
    load_forecasting_artifact_for_consumer,
)
from offshore_dl.data.forecasting_split_identity import (
    ContractValue,
    digest_contract_payload,
)
from offshore_dl.data.forecasting_well_selection import (
    build_forecasting_artifact_contract,
)
from offshore_dl.evaluation.scalar_metric import is_json_object
from scripts import run_production_ganymede
from tests.forecasting_final_result_r15_support import (
    SyntheticRunner,
    synthetic_ganymede_dataset,
)


def _complete_payload(path: Path) -> dict[str, ContractValue]:
    dataset = synthetic_ganymede_dataset(run_production_ganymede)
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    return contract.complete_result_payload(
        SyntheticRunner(dataset).result(), dataset.get_metadata(), path
    )


def _forecast_rows(count: int, horizon: int) -> list[ContractValue]:
    rows: list[ContractValue] = []
    for _ in range(count):
        row: list[ContractValue] = [3.0 for _ in range(horizon)]
        rows.append(row)
    return rows


@pytest.mark.parametrize(
    "status", ("__missing__", None, True, 1, "OK", "unknown")
)
def test_shared_consumer_rejects_every_noncanonical_status(
    tmp_path: Path,
    status: ContractValue,
) -> None:
    dataset = synthetic_ganymede_dataset(run_production_ganymede)
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    path = tmp_path / contract.filename
    payload = _complete_payload(path)
    if status == "__missing__":
        del payload["status"]
    else:
        payload["status"] = status
    _ = path.write_text(json.dumps(payload, allow_nan=False))

    with pytest.raises(FeatureSchemaContractError):
        _ = load_forecasting_artifact_for_consumer(
            run_production_ganymede.DATASET_CONFIG, path
        )


@pytest.mark.parametrize(
    "mutation",
    ("count", "duplicate", "rows", "horizon", "partial"),
)
def test_success_rejects_inexact_heldout_population(
    tmp_path: Path,
    mutation: str,
) -> None:
    dataset = synthetic_ganymede_dataset(run_production_ganymede)
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    path = tmp_path / contract.filename
    payload = _complete_payload(path)
    if mutation == "count":
        payload["n_test"] = 2
    elif mutation == "duplicate":
        payload["n_test"] = 2
        payload["test_indices"] = [3, 3]
        payload["test_predictions"] = _forecast_rows(2, 7)
        payload["test_targets"] = _forecast_rows(2, 7)
    elif mutation == "rows":
        payload["test_targets"] = _forecast_rows(2, 7)
    elif mutation == "horizon":
        payload["test_predictions"] = _forecast_rows(1, 6)
    else:
        del payload["test_targets"]

    with pytest.raises(FeatureSchemaContractError):
        _ = contract.validate_existing(payload, path)


@pytest.mark.parametrize("boundary", ("producer", "validator"))
@pytest.mark.parametrize("evidence_shape", ("cv", "alternate"))
def test_status_ok_requires_nonempty_heldout_evidence(
    tmp_path: Path,
    boundary: str,
    evidence_shape: str,
) -> None:
    dataset = synthetic_ganymede_dataset(run_production_ganymede)
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    path = tmp_path / contract.filename
    payload = _complete_payload(path)
    for key in ("test_indices", "test_predictions", "test_targets"):
        del payload[key]
    if evidence_shape == "alternate":
        payload["n_cv_folds"] = 0
        payload["cv_fold_results"] = []
        payload["result_evidence"] = {
            "kind": "chronos_finetune",
            "checkpoint_directory": "/synthetic/checkpoint",
        }

    with pytest.raises(FeatureSchemaContractError):
        if boundary == "producer":
            _ = contract.complete_result_payload(
                payload,
                dataset.get_metadata(),
                path,
            )
        else:
            _ = contract.validate_existing(payload, path)


@pytest.mark.parametrize("instance_ids", (None, [0, 0], [1, 0]))
def test_claim_grade_detailed_fold_requires_exact_instance_identity(
    tmp_path: Path,
    instance_ids: ContractValue,
) -> None:
    dataset = synthetic_ganymede_dataset(run_production_ganymede)
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    path = tmp_path / contract.filename
    payload = _complete_payload(path)
    folds = payload["cv_fold_results"]
    assert isinstance(folds, list)
    fold = folds[0]
    assert isinstance(fold, dict)
    fold["instance_ids"] = instance_ids

    with pytest.raises(FeatureSchemaContractError):
        _ = contract.complete_result_payload(
            payload,
            dataset.get_metadata(),
            path,
        )


@pytest.mark.parametrize("mutation", ("missing", "extra", "wrong_type"))
def test_split_contract_requires_exact_canonical_payload(
    tmp_path: Path,
    mutation: str,
) -> None:
    dataset = synthetic_ganymede_dataset(run_production_ganymede)
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    path = tmp_path / contract.filename
    payload = _complete_payload(path)
    split_value = payload["split_contract"]
    assert is_json_object(split_value)
    split = dict(split_value)
    if mutation == "missing":
        del split["input_window"]
    elif mutation == "extra":
        split["unexpected"] = "value"
    else:
        split["filter_shutdowns"] = 0
    payload["split_contract"] = split
    payload["split_fingerprint"] = digest_contract_payload(split)

    with pytest.raises(FeatureSchemaContractError):
        _ = contract.validate_existing(payload, path)


def test_generic_compare_excludes_raw_legacy_forecasting_json(tmp_path: Path) -> None:
    path = tmp_path / "lstm" / "ganymede.json"
    path.parent.mkdir(parents=True)
    _ = path.write_text(
        json.dumps({"status": "ok", "test_metrics": {"mae": 1.0}})
    )

    assert "ganymede" not in compare.load_all_results(tmp_path)["lstm"]
