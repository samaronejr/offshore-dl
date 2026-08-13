from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import optuna
import pytest
from omegaconf import OmegaConf

import offshore_dl.training.optuna_utils as optuna_utils
from offshore_dl.evaluation.scalar_metric import JsonValue
from offshore_dl.training.hpo_claim_parser import HpoClaimContractError
from tests.test_optuna_state_accounting import (
    TinyModel,
    constant_objective_factory,
    typed_optuna_utils,
)


def _legacy_objective(_trial: optuna.Trial) -> float:
    return 0.5


def _legacy_objective_factory(
    **_kwargs: JsonValue,
) -> Callable[[optuna.Trial], float]:
    return _legacy_objective


def _install_best_selection_spy(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, int]:
    accesses = {"best_trial": 0, "best_value": 0}
    original_best_trial = optuna.study.Study.best_trial
    original_best_value = optuna.study.Study.best_value

    def best_trial(study: optuna.Study) -> optuna.trial.FrozenTrial:
        accesses["best_trial"] += 1
        return original_best_trial.__get__(study, optuna.study.Study)

    def best_value(study: optuna.Study) -> float:
        accesses["best_value"] += 1
        return original_best_value.__get__(study, optuna.study.Study)

    monkeypatch.setattr(optuna.study.Study, "best_trial", property(best_trial))
    monkeypatch.setattr(optuna.study.Study, "best_value", property(best_value))
    return accesses


def _cfg(storage: str | None = None):
    return OmegaConf.create(
        {
            "optuna": {
                "storage": storage,
                "pruner": "nop",
                "convergence_patience": 20,
                "convergence_threshold": 0.005,
            }
        }
    )


def test_generic_hpo_baseline_preserves_trial_summary_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        optuna_utils,
        "OptunaObjective",
        constant_objective_factory,
    )

    result = typed_optuna_utils.run_hpo(
        model_class=TinyModel,
        dataset=object(),
        cv_strategy=object(),
        cfg=_cfg(),
        model_kwargs={},
        n_trials=2,
        study_name="baseline-generic-accounting",
        resume=False,
    )

    assert len(result["trials"]) == 2
    assert [trial["number"] for trial in result["trials"]] == [0, 1]


def test_generic_hpo_rejects_fake_complete_trial_before_best_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(optuna_utils, "OptunaObjective", _legacy_objective_factory)
    accesses = _install_best_selection_spy(monkeypatch)

    with pytest.raises(HpoClaimContractError) as raised:
        _ = typed_optuna_utils.run_hpo(
            model_class=TinyModel,
            dataset=object(),
            cv_strategy=object(),
            cfg=_cfg(),
            model_kwargs={},
            n_trials=1,
            study_name="fake-complete-without-evidence",
            resume=False,
        )

    assert raised.value.code == "invalid_type"
    assert raised.value.field == "hpo.trials[0].planned_fold_count"
    assert accesses == {"best_trial": 0, "best_value": 0}


@pytest.mark.parametrize("current_trial_count", [0, 1], ids=["fixed-only", "mixed-resume"])
def test_generic_hpo_rejects_fixed_legacy_resume_before_best_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    current_trial_count: int,
) -> None:
    storage = f"sqlite:///{tmp_path / 'legacy-fixed.db'}"
    study_name = f"legacy-fixed-{current_trial_count}"
    prior = optuna.create_study(
        storage=storage,
        study_name=study_name,
        direction="minimize",
        load_if_exists=True,
    )
    prior.enqueue_trial({"learning_rate": 0.25})

    def fixed_objective(trial: optuna.Trial) -> float:
        return trial.suggest_float("learning_rate", 0.1, 1.0)

    prior.optimize(fixed_objective, n_trials=1)
    monkeypatch.setattr(optuna_utils, "OptunaObjective", constant_objective_factory)
    accesses = _install_best_selection_spy(monkeypatch)

    with pytest.raises(HpoClaimContractError) as raised:
        _ = typed_optuna_utils.run_hpo(
            model_class=TinyModel,
            dataset=object(),
            cv_strategy=object(),
            cfg=_cfg(storage),
            model_kwargs={},
            n_trials=current_trial_count,
            study_name=study_name,
            resume=True,
        )

    assert raised.value.code == "invalid_type"
    assert raised.value.field == "hpo.trials[0].planned_fold_count"
    assert accesses == {"best_trial": 0, "best_value": 0}
