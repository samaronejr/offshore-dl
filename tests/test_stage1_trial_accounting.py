from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import optuna
import pytest
from omegaconf import OmegaConf

from offshore_dl.evaluation.scalar_metric import JsonValue
from offshore_dl.training import optuna_utils
from offshore_dl.training import stage1_trial_accounting as stage1
from offshore_dl.training.optuna_trial_metrics import (
    AggregateStage,
    TrialMetricContext,
    store_trial_metric_snapshot,
)
from offshore_dl.training.stage1_claim_contract import (
    STAGE1_CONTRACT_ATTR,
    STAGE1_CONTRACT_SHA256_ATTR,
    STAGE1_SEED,
    STAGE1_TRIAL_CONTRACT_ATTR,
    Stage1ClaimError,
    Stage1StudyContract,
)


class _TinyModel:
    pass


CONFIG_DIGEST = "sha256:" + "a" * 64


def _contract() -> Stage1StudyContract:
    return Stage1StudyContract.create("stage1-study", CONFIG_DIGEST)


def _claim_run(
    tmp_path: Path,
    *,
    target: int = 30,
    resume: bool = False,
) -> stage1.Stage1ClaimRun:
    return stage1.Stage1ClaimRun(
        tmp_path / "stage1.db",
        target,
        resume,
        _contract(),
    )


def _stamp_partial(study: optuna.Study, count: int) -> None:
    contract = _contract()
    study.set_user_attr(STAGE1_CONTRACT_ATTR, contract.payload())
    study.set_user_attr(STAGE1_CONTRACT_SHA256_ATTR, contract.sha256)

    def objective(trial: optuna.Trial) -> float:
        trial.set_user_attr(STAGE1_TRIAL_CONTRACT_ATTR, contract.sha256)
        return float(trial.number)

    study.optimize(objective, n_trials=count)


def _complete_objective(trial: optuna.Trial) -> float:
    value = trial.suggest_float("value", 0.0, 1.0)
    _ = store_trial_metric_snapshot(
        trial,
        [{"metrics": {"val_loss": value}} for _fold in range(5)],
        TrialMetricContext(
            primary_metric="val_loss",
            planned_fold_count=5,
            aggregate_stage=AggregateStage.COMPLETE,
        ),
    )
    return value


def _objective_factory(
    **_kwargs: JsonValue,
) -> Callable[[optuna.Trial], float]:
    return _complete_objective


@pytest.mark.parametrize("generic_request", [30, 31])
def test_stage1_claim_runs_exact_global_target_without_convergence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    generic_request: int,
) -> None:
    # Given: a fresh SQLite study whose generic convergence callback would stop early.
    storage = f"sqlite:///{tmp_path / 'stage1.db'}"
    cfg = OmegaConf.create(
        {
            "optuna": {
                "storage": storage,
                "pruner": "nop",
                "convergence_patience": 2,
                "convergence_threshold": 2.0,
            }
        }
    )
    monkeypatch.setattr(optuna_utils, "OptunaObjective", _objective_factory)

    # When: explicit Stage-1 claim mode optimizes the study.
    result = optuna_utils.run_hpo(
        model_class=_TinyModel,
        dataset=(),
        cv_strategy=(),
        cfg=cfg,
        model_kwargs={},
        primary_metric="val_loss",
        n_trials=generic_request,
        study_name="stage1-fresh",
        direction="minimize",
        resume=False,
        stage1_claim=stage1.Stage1OptimizationRequest(
            storage,
            OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True),
            30,
            False,
        ),
    )

    # Then: all 30 global trials are terminal and belong to this sole writer.
    assert result["n_trials_total"] == 30
    assert result["n_trials_started_this_run"] == 30
    assert result["n_trials_foreign_started_during_run"] == 0
    assert result["n_trials_running"] == 0
    assert result["n_trials_waiting"] == 0
    assert len(result["trials"]) == 30
    assert result["n_trials_requested"] == 30
    assert result["converged_early"] is False
    study = result["study"]
    expected_contract = stage1.stage1_claim_run(
        study,
        stage1.Stage1OptimizationRequest(
            storage,
            OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True),
            30,
            False,
        ),
    ).contract
    assert study.user_attrs.get(STAGE1_CONTRACT_ATTR) == expected_contract.payload()
    assert study.user_attrs.get(STAGE1_CONTRACT_SHA256_ATTR) == expected_contract.sha256
    assert expected_contract.payload()["seed"] == STAGE1_SEED == 42
    assert expected_contract.payload()["trial_folds"] == 5
    assert expected_contract.payload()["final_evaluation"] is True
    assert {
        trial.user_attrs[STAGE1_TRIAL_CONTRACT_ATTR]
        for trial in study.get_trials(deepcopy=False)
    } == {expected_contract.sha256}


def test_partial_resume_route_rejects_before_new_objective(
    tmp_path: Path,
) -> None:
    # Given: six valid terminal trials and no authorized segmented route.
    study = optuna.create_study()
    _stamp_partial(study, 6)
    objective_calls: list[int] = []

    def forbidden_objective(trial: optuna.Trial) -> float:
        objective_calls.append(trial.number)
        return 0.0

    # When: continuation is requested through the accounting seam.
    with pytest.raises(Stage1ClaimError) as raised:
        _ = stage1.run_stage1_optimization(
            study,
            forbidden_objective,
            _claim_run(tmp_path, resume=True),
        )

    # Then: route refusal occurs with the original six trials untouched.
    assert raised.value.code == "resume_route_unavailable"
    assert objective_calls == []
    assert len(study.trials) == 6


def test_fresh_mode_rejects_stale_study_before_new_objective(
    tmp_path: Path,
) -> None:
    # Given: one valid terminal trial in a request declared fresh.
    study = optuna.create_study()
    _stamp_partial(study, 1)
    objective_calls: list[int] = []

    def forbidden_objective(trial: optuna.Trial) -> float:
        objective_calls.append(trial.number)
        return 0.0

    # When: fresh Stage-1 accounting inspects the stale study.
    with pytest.raises(Stage1ClaimError) as raised:
        _ = stage1.run_stage1_optimization(
            study,
            forbidden_objective,
            _claim_run(tmp_path),
        )

    # Then: no second trial is allocated.
    assert raised.value.code == "stale_study"
    assert objective_calls == []
    assert len(study.trials) == 1


@pytest.mark.parametrize("target", [29, 31])
def test_direct_stage1_budget_error_rejects_before_objective(
    target: int,
    tmp_path: Path,
) -> None:
    # Given: an empty study and a non-authoritative requested global target.
    study = optuna.create_study()
    objective_calls: list[int] = []

    def forbidden_objective(trial: optuna.Trial) -> float:
        objective_calls.append(trial.number)
        return 0.0

    # When/Then: target parsing rejects without a trial allocation.
    with pytest.raises(Stage1ClaimError) as raised:
        _ = stage1.run_stage1_optimization(
            study,
            forbidden_objective,
            _claim_run(tmp_path, target=target),
        )
    assert raised.value.code == "global_target"
    assert objective_calls == []
    assert study.trials == []


def test_run_hpo_rejects_legacy_stale_study_before_objective(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a preexisting study with one unowned terminal trial.
    storage = f"sqlite:///{tmp_path / 'legacy.db'}"
    stale = optuna.create_study(
        storage=storage,
        study_name="stage1-stale",
        direction="minimize",
    )
    stale.optimize(lambda _trial: 1.0, n_trials=1)
    objective_calls: list[int] = []

    def forbidden_factory(
        **_kwargs: JsonValue,
    ) -> Callable[[optuna.Trial], float]:
        def forbidden_objective(trial: optuna.Trial) -> float:
            objective_calls.append(trial.number)
            return 0.0

        return forbidden_objective

    monkeypatch.setattr(optuna_utils, "OptunaObjective", forbidden_factory)
    cfg = OmegaConf.create(
        {
            "optuna": {
                "storage": storage,
                "pruner": "nop",
                "convergence_patience": 20,
                "convergence_threshold": 0.005,
            }
        }
    )

    # When: a fresh direct Stage-1 producer reaches the persisted study.
    with pytest.raises(Stage1ClaimError) as raised:
        _ = optuna_utils.run_hpo(
            model_class=_TinyModel,
            dataset=(),
            cv_strategy=(),
            cfg=cfg,
            model_kwargs={},
            n_trials=30,
            study_name="stage1-stale",
            resume=False,
            stage1_claim=stage1.Stage1OptimizationRequest(
                storage,
                OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True),
                30,
                False,
            ),
        )

    # Then: stale ownership rejects before the objective is entered.
    assert raised.value.code == "torn_state"
    assert objective_calls == []
    assert len(stale.trials) == 1


def test_second_writer_rejects_before_objective(
    tmp_path: Path,
) -> None:
    # Given: an empty study while its exact writer lease is already held.
    study = optuna.create_study()
    run = _claim_run(tmp_path)
    objective_calls: list[int] = []

    def forbidden_objective(trial: optuna.Trial) -> float:
        objective_calls.append(trial.number)
        return 0.0

    # When: a second writer attempts to enter the same storage lease.
    with stage1.stage1_writer_lease(run), pytest.raises(
        Stage1ClaimError
    ) as raised:
        _ = stage1.run_stage1_optimization(study, forbidden_objective, run)

    # Then: nonblocking lease acquisition refuses it before allocation.
    assert raised.value.code == "writer_exists"
    assert objective_calls == []
    assert study.trials == []
