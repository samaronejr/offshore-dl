from __future__ import annotations

import sys
from pathlib import Path

import pytest

from offshore_dl.evaluation.scalar_metric import JsonObject
from scripts import run_optuna_hpo
from tests.test_hpo_artifact_pipeline import valid_v2_artifact


def test_stage1_claim_mode_reaches_3w_producer_with_exact_protocol(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: one fresh 3W model invocation using the exact Stage-1 protocol.
    captured: dict[str, bool | int | None] = {}

    def successful_result(
        _model_name: str,
        n_trials: int,
        _device: str,
        *,
        trial_folds: int | None = None,
        final_eval: bool = True,
        stage1_claim: bool = False,
        **_kwargs: str | Path | bool | None,
    ) -> JsonObject:
        captured.update(
            n_trials=n_trials,
            trial_folds=trial_folds,
            final_eval=final_eval,
            stage1_claim=stage1_claim,
        )
        return valid_v2_artifact()

    monkeypatch.setattr(run_optuna_hpo, "run_3w_hpo", successful_result)
    monkeypatch.setattr(run_optuna_hpo, "REQUIRED_MEMBER_NAMES", ())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "lstm",
            "--campaign-id",
            "stage1-fresh",
            "--output-dir",
            str(tmp_path),
            "--storage-dir",
            str(tmp_path / "storage"),
            "--n-trials",
            "30",
            "--stage1-claim",
            "--no-summary",
        ],
    )

    # When: the real CLI dispatches the explicit mode.
    run_optuna_hpo.main()

    # Then: the producer receives the exact protocol and explicit claim marker.
    assert captured == {
        "n_trials": 30,
        "trial_folds": 5,
        "final_eval": True,
        "stage1_claim": True,
    }


@pytest.mark.parametrize(
    "bad_args",
    [
        pytest.param(["--n-trials", "29"], id="budget-29"),
        pytest.param(["--n-trials", "31"], id="budget-31"),
        pytest.param(["--trial-folds", "4"], id="four-folds"),
        pytest.param(["--trial-folds", "6"], id="six-folds"),
        pytest.param(["--no-final-eval"], id="no-final-evaluation"),
        pytest.param(["--resume"], id="unauthorized-resume-route"),
        pytest.param(["--force", "--resume"], id="force-with-resume"),
        pytest.param(["--force"], id="force-cannot-replace-study"),
        pytest.param(["--models", "lstm", "deeponet"], id="multiple-writers"),
        pytest.param(["--dataset", "ganymede"], id="non-3w-dataset"),
    ],
)
def test_stage1_claim_rejects_protocol_drift_before_producer_allocation(
    bad_args: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a Stage-1 invocation with one governed field changed.
    producer_calls: list[str] = []

    def forbidden_result(
        model_name: str,
        _n_trials: int,
        _device: str,
        **_kwargs: str | Path | bool | int | None,
    ) -> JsonObject:
        producer_calls.append(model_name)
        return valid_v2_artifact()

    monkeypatch.setattr(run_optuna_hpo, "run_3w_hpo", forbidden_result)
    monkeypatch.setattr(run_optuna_hpo, "REQUIRED_MEMBER_NAMES", ())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "lstm",
            "--campaign-id",
            "stage1-invalid",
            "--output-dir",
            str(tmp_path / "results"),
            "--storage-dir",
            str(tmp_path / "storage"),
            "--stage1-claim",
            *bad_args,
        ],
    )

    # When: the real CLI validates the request.
    with pytest.raises(SystemExit) as raised:
        run_optuna_hpo.main()

    # Then: argument validation rejects before the producer can allocate a trial.
    assert raised.value.code == 2
    assert producer_calls == []
    assert not (tmp_path / "storage").exists()
