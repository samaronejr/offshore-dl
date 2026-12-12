from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from offshore_dl.training.stage1_claim_contract import (
    Stage1ClaimError,
    Stage1ProtocolRequest,
)
from scripts import run_optuna_hpo


class _AllocationReached(AssertionError):
    pass


def _run_neural(protocol: Stage1ProtocolRequest, storage_dir: Path) -> None:
    _ = run_optuna_hpo.run_3w_hpo(
        "lstm",
        protocol.requested_global_target,
        "cpu",
        campaign_id="stage1-invalid",
        storage_dir=storage_dir,
        resume=protocol.resume,
        force=protocol.force,
        trial_folds=protocol.trial_folds,
        final_eval=protocol.final_evaluation,
        stage1_claim=True,
    )


def _run_random_forest(protocol: Stage1ProtocolRequest, storage_dir: Path) -> None:
    _ = run_optuna_hpo.run_3w_rf_hpo(
        protocol.requested_global_target,
        "cpu",
        campaign_id="stage1-invalid",
        storage_dir=storage_dir,
        resume=protocol.resume,
        force=protocol.force,
        trial_folds=protocol.trial_folds,
        final_eval=protocol.final_evaluation,
        stage1_claim=True,
    )


@pytest.mark.parametrize("producer", [_run_neural, _run_random_forest])
@pytest.mark.parametrize(
    ("protocol", "expected_code"),
    [
        pytest.param(
            Stage1ProtocolRequest(29, 5, True, False, False),
            "global_target",
            id="budget-29",
        ),
        pytest.param(
            Stage1ProtocolRequest(31, 5, True, False, False),
            "global_target",
            id="budget-31",
        ),
        pytest.param(
            Stage1ProtocolRequest(30, 4, True, False, False),
            "trial_folds",
            id="four-folds",
        ),
        pytest.param(
            Stage1ProtocolRequest(30, 6, True, False, False),
            "trial_folds",
            id="six-folds",
        ),
        pytest.param(
            Stage1ProtocolRequest(30, 5, False, False, False),
            "final_evaluation",
            id="no-final",
        ),
        pytest.param(
            Stage1ProtocolRequest(30, 5, True, True, False),
            "resume_route_unavailable",
            id="resume",
        ),
        pytest.param(
            Stage1ProtocolRequest(30, 5, True, True, True),
            "force_resume",
            id="force-resume",
        ),
        pytest.param(
            Stage1ProtocolRequest(30, 5, True, False, True),
            "force_forbidden",
            id="force",
        ),
    ],
)
def test_stage1_producer_rejects_protocol_drift_before_dataset_allocation(
    producer: Callable[[Stage1ProtocolRequest, Path], None],
    protocol: Stage1ProtocolRequest,
    expected_code: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a direct producer request with one governed field changed.
    def forbidden_dataset(*, prediction_only: bool = False) -> None:
        del prediction_only
        raise _AllocationReached

    monkeypatch.setattr(
        run_optuna_hpo,
        "_load_3w_feature_dataset_for_hpo",
        forbidden_dataset,
    )
    # When: the product API parses the explicit Stage-1 request.
    with pytest.raises(Stage1ClaimError) as raised:
        producer(protocol, tmp_path / "storage")

    # Then: the typed reason is stable and data allocation never begins.
    assert raised.value.code == expected_code
