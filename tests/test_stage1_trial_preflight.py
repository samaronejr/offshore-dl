from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import optuna
import pytest

from offshore_dl.training import stage1_trial_accounting as accounting
from offshore_dl.training.stage1_claim_contract import (
    STAGE1_CONTRACT_ATTR,
    STAGE1_CONTRACT_SHA256_ATTR,
    STAGE1_TRIAL_CONTRACT_ATTR,
    Stage1ClaimError,
    Stage1StudyContract,
)

DIGEST_A = "sha256:" + "a" * 64
DIGEST_B = "sha256:" + "b" * 64
def _contract(
    study_name: str = "stage1-study",
) -> Stage1StudyContract:
    return Stage1StudyContract.create(study_name, DIGEST_A)


def _stamp_contract(
    study: optuna.Study,
    contract: Stage1StudyContract,
) -> None:
    study.set_user_attr(STAGE1_CONTRACT_ATTR, contract.payload())
    study.set_user_attr(STAGE1_CONTRACT_SHA256_ATTR, contract.sha256)


def _add_terminal_trials(
    study: optuna.Study,
    contract: Stage1StudyContract,
    count: int,
) -> None:
    def objective(trial: optuna.Trial) -> float:
        trial.set_user_attr(STAGE1_TRIAL_CONTRACT_ATTR, contract.sha256)
        return float(trial.number)

    study.optimize(objective, n_trials=count)


def test_preflight_computes_remaining_from_global_terminal_count() -> None:
    # Given: 29 identity-bound terminal trials from one Stage-1 study.
    study = optuna.create_study()
    contract = _contract()
    _stamp_contract(study, contract)
    _add_terminal_trials(study, contract, 29)

    # When: the study is inspected before any new suggestion.
    plan = accounting.inspect_stage1_study(study, contract)

    # Then: the only legal additional allocation is the global remainder.
    assert plan.terminal_global_count == 29
    assert plan.remaining == 1


def test_preflight_rejects_over_budget_terminal_study() -> None:
    # Given: 31 otherwise identity-bound terminal trials.
    study = optuna.create_study()
    contract = _contract()
    _stamp_contract(study, contract)
    _add_terminal_trials(study, contract, 31)

    # When/Then: global accounting rejects the study before another suggestion.
    with pytest.raises(Stage1ClaimError) as raised:
        _ = accounting.inspect_stage1_study(study, contract)
    assert raised.value.code == "over_budget"


def _add_running(study: optuna.Study, contract: Stage1StudyContract) -> None:
    trial = study.ask()
    trial.set_user_attr(STAGE1_TRIAL_CONTRACT_ATTR, contract.sha256)


def _add_waiting(study: optuna.Study, contract: Stage1StudyContract) -> None:
    study.enqueue_trial(
        {},
        user_attrs={STAGE1_TRIAL_CONTRACT_ATTR: contract.sha256},
    )


@pytest.mark.parametrize("setup", [_add_running, _add_waiting])
def test_preflight_rejects_transient_trial_state(
    setup: Callable[[optuna.Study, Stage1StudyContract], None],
) -> None:
    # Given: a study containing one nonterminal trial.
    study = optuna.create_study()
    contract = _contract()
    _stamp_contract(study, contract)
    setup(study, contract)

    # When/Then: transient state is rejected before allocation.
    with pytest.raises(Stage1ClaimError) as raised:
        _ = accounting.inspect_stage1_study(study, contract)
    assert raised.value.code == "transient_trial"


def test_preflight_rejects_foreign_terminal_trial() -> None:
    # Given: a terminal trial without the governed contract digest.
    study = optuna.create_study()
    contract = _contract()
    _stamp_contract(study, contract)
    study.optimize(lambda _trial: 1.0, n_trials=1)

    # When/Then: missing ownership is foreign rather than accepted by location.
    with pytest.raises(Stage1ClaimError) as raised:
        _ = accounting.inspect_stage1_study(study, contract)
    assert raised.value.code == "foreign_trial"


def _identity_drift(_expected: Stage1StudyContract) -> Stage1StudyContract:
    return _contract("other-study")


def _rng_drift(expected: Stage1StudyContract) -> Stage1StudyContract:
    return replace(expected, rng_sha256=DIGEST_B)


def _environment_drift(expected: Stage1StudyContract) -> Stage1StudyContract:
    return replace(expected, environment_sha256=DIGEST_B)


@pytest.mark.parametrize(
    ("drift", "expected_code"),
    [
        pytest.param(_identity_drift, "identity_drift", id="identity"),
        pytest.param(_rng_drift, "rng_drift", id="rng"),
        pytest.param(_environment_drift, "environment_drift", id="environment"),
    ],
)
def test_preflight_rejects_contract_drift(
    drift: Callable[[Stage1StudyContract], Stage1StudyContract],
    expected_code: str,
) -> None:
    # Given: a complete, internally hashed contract from a different identity.
    study = optuna.create_study()
    expected = _contract()
    stored = drift(expected)
    _stamp_contract(study, stored)
    _add_terminal_trials(study, stored, 1)

    # When/Then: the changed identity class is reported before allocation.
    with pytest.raises(Stage1ClaimError) as raised:
        _ = accounting.inspect_stage1_study(study, expected)
    assert raised.value.code == expected_code


def test_contract_rejects_optuna_version_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the runtime Optuna version differs from the frozen Stage-1 identity.
    monkeypatch.setattr(optuna, "__version__", "4.8.0")

    # When/Then: contract creation refuses the drift before study allocation.
    with pytest.raises(Stage1ClaimError) as raised:
        _ = Stage1StudyContract.create("stage1-study", DIGEST_A)
    assert raised.value.code == "environment_drift"


def test_preflight_rejects_torn_or_hash_drifted_contract() -> None:
    # Given: one study with only half the contract and one with a false digest.
    contract = _contract()
    torn = optuna.create_study()
    torn.set_user_attr(STAGE1_CONTRACT_ATTR, contract.payload())
    drifted = optuna.create_study()
    drifted.set_user_attr(STAGE1_CONTRACT_ATTR, contract.payload())
    drifted.set_user_attr(STAGE1_CONTRACT_SHA256_ATTR, DIGEST_B)

    # When/Then: both persistence failures reject before trial allocation.
    with pytest.raises(Stage1ClaimError) as torn_error:
        _ = accounting.inspect_stage1_study(torn, contract)
    with pytest.raises(Stage1ClaimError) as hash_error:
        _ = accounting.inspect_stage1_study(drifted, contract)
    assert torn_error.value.code == "torn_state"
    assert hash_error.value.code == "hash_drift"
