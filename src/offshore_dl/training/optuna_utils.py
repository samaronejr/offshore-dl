from __future__ import annotations

import logging
from typing import Any

from optuna import Study
from omegaconf import DictConfig

from offshore_dl.training.optuna_invocation import (
    HpoTrialStateFields,
    OptunaInvocation,
    TrialStateAccounting,
    attribute_objective_to_invocation,
    copy_trial_state_fields,
    start_optuna_invocation,
    trial_state_accounting,
)
from offshore_dl.training.optuna_objective import OptunaObjective
from offshore_dl.training.optuna_trial_metrics import (
    TrialMetricSummary,
    aggregate_cv_fold_metrics,
    store_trial_cv_aggregate,
    trial_metric_summaries,
)

logger = logging.getLogger(__name__)

__all__ = [
    "HpoTrialStateFields",
    "OptunaObjective",
    "OptunaInvocation",
    "TrialStateAccounting",
    "aggregate_cv_fold_metrics",
    "attribute_objective_to_invocation",
    "convergence_callback",
    "copy_trial_state_fields",
    "create_study",
    "run_hpo",
    "start_optuna_invocation",
    "store_trial_cv_aggregate",
    "trial_state_accounting",
    "trial_metric_summaries",
]


class HpoResult(HpoTrialStateFields):
    best_trial: int
    best_params: dict[str, Any]
    best_value: float
    trials: list[TrialMetricSummary]
    study: Any


def create_study(
    cfg: DictConfig,
    study_name: str,
    direction: str = "minimize",
    load_if_exists: bool = True,
) -> Any:
    import optuna

    storage = cfg.optuna.storage if hasattr(cfg, "optuna") else None
    if storage and storage.startswith("sqlite:///"):
        db_path = storage.replace("sqlite:///", "")
        import os

        db_dir = os.path.dirname(db_path) or "."
        if not os.access(db_dir, os.W_OK):
            logger.warning(
                "Optuna storage dir not writable (%s), using in-memory", db_dir
            )
            storage = None
    pruner_type = cfg.optuna.pruner if hasattr(cfg, "optuna") else "median"

    if pruner_type == "median":
        pruner = optuna.pruners.MedianPruner()
    else:
        pruner = optuna.pruners.NopPruner()

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction=direction,
        pruner=pruner,
        load_if_exists=load_if_exists,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    logger.info(
        "Optuna study created: %s (storage: %s, load_if_exists=%s)",
        study_name,
        storage,
        load_if_exists,
    )
    return study


def convergence_callback(patience: int = 20, threshold: float = 0.005) -> Any:
    def callback(study, trial) -> None:
        if len(study.trials) < patience:
            return

        best_values = []
        for t in study.trials[-patience:]:
            if t.value is not None:
                best_values.append(t.value)

        if len(best_values) < 2:
            return

        improvement = abs(max(best_values) - min(best_values))
        if improvement < threshold:
            logger.info(
                "Convergence callback: stopping after %d trials "
                "(improvement=%.6f < threshold=%.6f)",
                len(study.trials),
                improvement,
                threshold,
            )
            study.stop()

    return callback


def run_hpo(
    model_class: type,
    dataset: Any,
    cv_strategy: Any,
    cfg: DictConfig,
    model_kwargs: dict,
    primary_metric: str = "val_loss",
    search_space: dict | None = None,
    n_trials: int | None = None,
    study_name: str | None = None,
    direction: str = "minimize",
    resume: bool = True,
    forecasting_preprocessing_profile: str | None = None,
    classification_preprocessing_profile: str | None = None,
) -> HpoResult:
    if study_name is None:
        study_name = f"{model_class.__name__}_{type(dataset).__name__}"

    if n_trials is None:
        n_trials = cfg.optuna.n_trials_min if hasattr(cfg, "optuna") else 10
    patience = cfg.optuna.convergence_patience if hasattr(cfg, "optuna") else 20
    threshold = cfg.optuna.convergence_threshold if hasattr(cfg, "optuna") else 0.005

    study = create_study(
        cfg,
        study_name,
        direction=direction,
        load_if_exists=resume,
    )
    objective = OptunaObjective(
        model_class=model_class,
        dataset=dataset,
        cv_strategy=cv_strategy,
        base_cfg=cfg,
        model_kwargs=model_kwargs,
        primary_metric=primary_metric,
        search_space=search_space,
        forecasting_preprocessing_profile=forecasting_preprocessing_profile,
        classification_preprocessing_profile=classification_preprocessing_profile,
    )

    def run_attributed_optimization() -> HpoTrialStateFields:
        if not isinstance(study, Study):
            msg = "create_study must return an Optuna Study"
            raise TypeError(msg)
        invocation = start_optuna_invocation(study)
        study.optimize(
            attribute_objective_to_invocation(objective, invocation),
            n_trials=n_trials,
            callbacks=[convergence_callback(patience, threshold)],
        )
        return trial_state_accounting(study, invocation).serialized_fields()

    state_fields = run_attributed_optimization()

    return {
        **state_fields,
        "best_trial": study.best_trial.number,
        "best_params": study.best_trial.params,
        "best_value": study.best_value,
        "trials": trial_metric_summaries(study),
        "study": study,
    }
