from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Final

import optuna
import pytest
from optuna.trial import TrialState

from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.training import stage1_claim_contract as claim
from offshore_dl.training import stage1_trial_accounting as accounting

CONFIG_DIGEST: Final = "sha256:" + "a" * 64


@pytest.fixture
def synthetic_identity() -> JsonObject:
    # Synthetic pins are not approvals of repository, image, or data content.
    return {
        "logical_campaign_id": "synthetic-campaign",
        "study_name": "synthetic-segmented-study",
        "model": "deeponet",
        "global_target": 30,
        "trial_folds": 5,
        "final_folds": 5,
        "seed": 42,
        "final_evaluation": True,
        "config_sha256": CONFIG_DIGEST,
        "search_space_sha256": "sha256:" + "b" * 64,
        "model_sha256": "sha256:" + "c" * 64,
        "training_sha256": "sha256:" + "d" * 64,
        "numeric_sha256": "sha256:" + "e" * 64,
        "final_evaluation_sha256": "sha256:" + "f" * 64,
        "source_commit": "1" * 40,
        "source_tree": "2" * 40,
        "sif_sha256": "sha256:" + "3" * 64,
        "environment_sha256": "sha256:" + "4" * 64,
        "data_sha256": "sha256:" + "5" * 64,
        "split_sha256": "sha256:" + "6" * 64,
        "preprocessing_sha256": "sha256:" + "7" * 64,
        "rng_sha256": "sha256:" + "8" * 64,
    }


@pytest.fixture
def trusted_caller_authority(synthetic_identity: JsonObject) -> JsonObject:
    # Supplied by the trusted caller, never extracted from the payload.
    # This models local authority input, not authenticated storage or a launch.
    return {
        "schema": "offshore_dl.stage1_segment_authority",
        "schema_version": 1,
        "identity": deepcopy(synthetic_identity),
        "study_origin": "new",
        "validated_checkpoint": None,
        "validated_active_trial": None,
        "writer": {
            "segment_id": "synthetic-segment-1",
            "scheduler_job_id": "synthetic-job-1",
        },
        "physical_budget": {
            "limit_seconds": 7200,
            "spent_seconds": 0,
            "reserved_seconds": 3600,
            "segment_count": 1,
            "max_segments": 2,
        },
        "segment_walltime_seconds": 3600,
        "flush_reserve_seconds": 900,
        "checkpoint_boundary": "fold",
    }


@pytest.fixture
def synthetic_segment_payload(synthetic_identity: JsonObject) -> JsonObject:
    return {
        "schema": "offshore_dl.stage1_segment_contract",
        "schema_version": 1,
        "execution_kind": "segmented",
        "identity": deepcopy(synthetic_identity),
        "checkpoint": {
            "sequence": 0,
            "phase": "READY_TO_SUGGEST",
            # No active-phase cursor exists before the first suggestion.
            "cursor": None,
            "terminal_trial_numbers": [],
            "active_trial": None,
            "components": [],
        },
        "segment": {
            "segment_id": "synthetic-segment-1",
            "scheduler_job_id": "synthetic-job-1",
            "disposition": "RUNNING",
            "checkpoint_boundary": "fold",
            "walltime_seconds": 3600,
            "flush_reserve_seconds": 900,
            "pause_reason": None,
            "failure": None,
        },
        "physical_budget": {
            "limit_seconds": 7200,
            "spent_seconds": 0,
            "reserved_seconds": 3600,
            "segment_count": 1,
            "max_segments": 2,
        },
    }


def _object(payload: JsonObject, name: str) -> JsonObject:
    value = payload[name]
    assert isinstance(value, dict)
    return value


def test_baseline_empty_study_has_zero_terminal_and_remaining30() -> None:
    study = optuna.create_study(study_name="stage1-empty")
    contract = claim.Stage1StudyContract.create(study.study_name, CONFIG_DIGEST)
    assert study.get_trials() == []

    plan = accounting.inspect_stage1_study(study, contract)

    assert plan.terminal_global_count == 0
    assert plan.remaining == 30
    assert plan.initialized is False
    assert study.get_trials() == []
    assert study.user_attrs == {}


def test_baseline_ordinary_resume_rejects_resume_route_unavailable(
    tmp_path: Path,
) -> None:
    storage_path = tmp_path / "ordinary-resume.db"
    study = optuna.create_study(
        study_name="stage1-ordinary-resume",
        storage=f"sqlite:///{storage_path}",
    )
    contract = claim.Stage1StudyContract.create(study.study_name, CONFIG_DIGEST)
    run = accounting.Stage1ClaimRun(
        storage_path=storage_path,
        requested_global_target=30,
        resume=True,
        contract=contract,
    )

    def objective(trial: optuna.Trial) -> float:
        return float(trial.number)

    with pytest.raises(claim.Stage1ClaimError) as caught:
        _ = accounting.run_stage1_optimization(study, objective, run)

    assert caught.value.code == "resume_route_unavailable"
    assert study.get_trials() == []
    assert study.user_attrs == {}


def test_baseline_arbitrary_running_rejects_transient_trial() -> None:
    study = optuna.create_study(study_name="stage1-arbitrary-running")
    contract = claim.Stage1StudyContract.create(study.study_name, CONFIG_DIGEST)
    trial = study.ask()
    assert trial.number == 0
    assert [row.state for row in study.get_trials()] == [TrialState.RUNNING]

    with pytest.raises(claim.Stage1ClaimError) as caught:
        _ = accounting.inspect_stage1_study(study, contract)

    assert caught.value.code == "transient_trial"
    assert [row.number for row in study.get_trials()] == [0]
    assert [row.state for row in study.get_trials()] == [TrialState.RUNNING]
    assert study.user_attrs == {}


def test_segment_contract_rejects_absent_independent_authority() -> None:
    with pytest.raises(claim.Stage1ClaimError) as caught:
        _ = claim.parse_stage1_segment_contract({}, authority=None)

    assert caught.value.code == "segment_authority_required"


def test_segment_contract_accepts_fresh_fold_checkpoint(
    synthetic_identity: JsonObject,
    trusted_caller_authority: JsonObject,
    synthetic_segment_payload: JsonObject,
) -> None:
    expected_payload = deepcopy(synthetic_segment_payload)
    expected_authority = deepcopy(trusted_caller_authority)
    expected_identity_sha256 = claim.stage1_contract_payload_sha256(synthetic_identity)

    contract = claim.parse_stage1_segment_contract(
        synthetic_segment_payload,
        authority=trusted_caller_authority,
    )

    assert contract.identity_sha256 == expected_identity_sha256
    assert contract.payload() == expected_payload
    assert contract.terminal_global_count == 0
    assert contract.active_count == 0
    assert contract.remaining == 30
    assert contract.initialized is False
    assert contract.cluster_execution_granted is False
    assert synthetic_segment_payload == expected_payload
    assert trusted_caller_authority == expected_authority
    with pytest.raises(FrozenInstanceError):
        # Exercise public setattr refusal; object.__setattr__ bypasses freezing.
        setattr(contract, "identity_sha256", CONFIG_DIGEST)  # noqa: B010

    payload_identity = synthetic_segment_payload["identity"]
    assert isinstance(payload_identity, dict)
    payload_identity["seed"] = 43
    assert contract.identity_sha256 == expected_identity_sha256
    assert contract.payload() == expected_payload

    authority_identity = trusted_caller_authority["identity"]
    assert isinstance(authority_identity, dict)
    authority_identity["seed"] = 44
    assert contract.identity_sha256 == expected_identity_sha256
    assert contract.payload() == expected_payload

    serialized = contract.payload()
    serialized_identity = serialized["identity"]
    assert isinstance(serialized_identity, dict)
    serialized_identity["seed"] = 45
    assert contract.identity_sha256 == expected_identity_sha256
    assert contract.payload() == expected_payload


def test_segment_contract_rejects_epoch_boundary(
    synthetic_segment_payload: JsonObject,
    trusted_caller_authority: JsonObject,
) -> None:
    _object(synthetic_segment_payload, "segment")["checkpoint_boundary"] = "epoch"
    trusted_caller_authority["checkpoint_boundary"] = "epoch"

    with pytest.raises(claim.Stage1ClaimError) as caught:
        _ = claim.parse_stage1_segment_contract(
            synthetic_segment_payload, authority=trusted_caller_authority
        )

    assert caught.value.code == "segment_boundary"


def test_segment_contract_rejects_unknown_writer_field(
    synthetic_segment_payload: JsonObject,
    trusted_caller_authority: JsonObject,
) -> None:
    _object(synthetic_segment_payload, "segment")["fencing_token"] = 1

    with pytest.raises(claim.Stage1ClaimError) as caught:
        _ = claim.parse_stage1_segment_contract(
            synthetic_segment_payload, authority=trusted_caller_authority
        )

    assert caught.value.code == "segment_schema"


def test_segment_contract_rejects_missing_checkpoint_boundary(
    synthetic_segment_payload: JsonObject,
    trusted_caller_authority: JsonObject,
) -> None:
    del _object(synthetic_segment_payload, "segment")["checkpoint_boundary"]

    with pytest.raises(claim.Stage1ClaimError) as caught:
        _ = claim.parse_stage1_segment_contract(
            synthetic_segment_payload, authority=trusted_caller_authority
        )

    assert caught.value.code == "segment_schema"


def test_segment_contract_accepts_trial_boundary(
    synthetic_segment_payload: JsonObject,
    trusted_caller_authority: JsonObject,
) -> None:
    _object(synthetic_segment_payload, "segment")["checkpoint_boundary"] = "trial"
    trusted_caller_authority["checkpoint_boundary"] = "trial"

    contract = claim.parse_stage1_segment_contract(
        synthetic_segment_payload, authority=trusted_caller_authority
    )

    assert _object(contract.payload(), "segment")["checkpoint_boundary"] == "trial"


def test_segment_contract_rejects_nonfresh_checkpoint_for_new_study(
    synthetic_segment_payload: JsonObject,
    trusted_caller_authority: JsonObject,
) -> None:
    _object(synthetic_segment_payload, "checkpoint")["sequence"] = 1

    with pytest.raises(claim.Stage1ClaimError) as caught:
        _ = claim.parse_stage1_segment_contract(
            synthetic_segment_payload, authority=trusted_caller_authority
        )

    assert caught.value.code == "segment_fresh_required"


def test_segment_contract_rejects_changed_seed(
    synthetic_segment_payload: JsonObject,
    trusted_caller_authority: JsonObject,
) -> None:
    _object(synthetic_segment_payload, "identity")["seed"] = 43

    with pytest.raises(claim.Stage1ClaimError) as caught:
        _ = claim.parse_stage1_segment_contract(
            synthetic_segment_payload, authority=trusted_caller_authority
        )

    assert caught.value.code == "segment_protocol"
