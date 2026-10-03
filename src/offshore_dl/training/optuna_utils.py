from __future__ import annotations

import json
import logging
from time import perf_counter
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

from omegaconf import DictConfig
from optuna import Study
from optuna.samplers import BaseSampler

from offshore_dl.campaigns.pin_conventions import digest_of_text
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
)
from offshore_dl.training.forecasting_hpo_subset import ForecastingTrainPoolSubset
from offshore_dl.training.hpo_claim_parser import (
    HpoClaimContractError,
    parse_complete_trial_evidence,
)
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
from offshore_dl.training.optuna_sampler import TrialNumberTPESampler
from offshore_dl.training.optuna_trial_metrics import (
    TrialMetricSummary,
    aggregate_cv_fold_metrics,
    store_trial_cv_aggregate,
    trial_metric_summaries,
)
from offshore_dl.training.stage1_claim_contract import (
    Stage1ClaimError,
    Stage1StudyContract,
)

if TYPE_CHECKING:
    from offshore_dl.training.stage1_segments import SegmentRequest, SegmentResult

from offshore_dl.training.stage1_trial_accounting import (
    Stage1ClaimRun,
    Stage1OptimizationRequest,
    run_segmented_stage1_optimization,
    run_stage1_optimization,
    stage1_claim_run,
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
    "run_stage1_optimization",
    "start_optuna_invocation",
    "store_trial_cv_aggregate",
    "trial_state_accounting",
    "trial_metric_summaries",
]


class HpoTiming(TypedDict):
    setup_s: float
    dataset_build_s: float
    trial_fit_s: list[float]
    final_eval_s: float
    total_s: float


class HpoResult(HpoTrialStateFields):
    n_trials_requested: int
    converged_early: bool
    timing: HpoTiming
    best_trial: NotRequired[int]
    best_params: JsonObject
    best_value: float
    trials: list[TrialMetricSummary]
    study: Study


def create_study(
    cfg: DictConfig,
    study_name: str,
    direction: str = "minimize",
    load_if_exists: bool = True,
    *,
    sampler: BaseSampler | None = None,
) -> Study:
    import optuna

    storage = cfg.optuna.storage if hasattr(cfg, "optuna") else None
    if storage and storage.startswith("sqlite:///"):
        db_path = storage.replace("sqlite:///", "")
        import os

        db_dir = os.path.dirname(db_path) or "."
        if not os.access(db_dir, os.W_OK):
            if os.environ.get("FHPO_BATCH_WORKER"):
                raise OSError("Batch SQLite directory is not writable: " + db_dir)
            logger.warning(
                "Optuna storage dir not writable (%s), using in-memory", db_dir
            )
            storage = None
        if storage and os.environ.get("FHPO_BATCH_WORKER"):
            storage = optuna.storages.RDBStorage(
                storage, engine_kwargs={"connect_args": {"timeout": 60}}
            )
    pruner_type = cfg.optuna.pruner if hasattr(cfg, "optuna") else "median"

    if pruner_type == "median":
        pruner = optuna.pruners.MedianPruner()
    else:
        pruner = optuna.pruners.NopPruner()

    selected_sampler = sampler if sampler is not None else optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction=direction,
        pruner=pruner,
        load_if_exists=load_if_exists,
        sampler=selected_sampler,
    )
    if (
        isinstance(selected_sampler, TrialNumberTPESampler)
        and study.user_attrs.get("sampler_provenance") != selected_sampler.provenance
    ):
        study.set_user_attr("sampler_provenance", selected_sampler.provenance)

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
    model_kwargs: dict[str, JsonValue],
    primary_metric: str = "val_loss",
    search_space: dict[str, JsonValue] | None = None,
    n_trials: int | None = None,
    study_name: str | None = None,
    direction: str = "minimize",
    resume: bool = True,
    stage1_claim: Stage1OptimizationRequest | None = None,
    forecasting_preprocessing_profile: str | None = None,
    classification_preprocessing_profile: str | None = None,
    convergence_stop: bool = True,
    segment: SegmentRequest | None = None,
) -> HpoResult:
    started = perf_counter()
    trial_fit_s: list[float] = []
    if study_name is None:
        study_name = f"{model_class.__name__}_{type(dataset).__name__}"

    if n_trials is None:
        n_trials = int(cfg.optuna.n_trials_min) if hasattr(cfg, "optuna") else 10
    patience = cfg.optuna.convergence_patience if hasattr(cfg, "optuna") else 20
    threshold = cfg.optuna.convergence_threshold if hasattr(cfg, "optuna") else 0.005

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
        trial_fit_s=trial_fit_s,
    )
    setup_s = perf_counter() - started

    segmented_result: SegmentResult | None = None
    if segment is not None:
        from offshore_dl.training.stage1_segments import SegmentOutcome

        if stage1_claim is None:
            raise Stage1ClaimError('segment_claim', 'Segmented HPO requires a Stage-1 claim')
        contract = Stage1StudyContract.create(study_name, digest_of_text(stage1_claim.config_yaml))
        segmented_result = run_segmented_stage1_optimization(
            None, objective, Stage1ClaimRun.parse(stage1_claim, contract), segment,
            direction=direction,
        )
        if segmented_result.outcome == SegmentOutcome.PAUSED:
            if segmented_result.pause is None:
                raise Stage1ClaimError('segment_outcome', 'Paused segment has no boundary')
            raise segmented_result.pause
        if segmented_result.outcome == SegmentOutcome.FAILED:
            raise Stage1ClaimError('claim_failed', 'Segment failed; FAILED.json records the cause')
        study = segmented_result.study
    else:
        study = create_study(
            cfg,
            study_name,
            direction=direction,
            load_if_exists=resume or stage1_claim is not None,
            sampler=(
                TrialNumberTPESampler(seed=42)
                if isinstance(dataset, ForecastingTrainPoolSubset) and stage1_claim is None
                else None
            ),
        )
        if isinstance(dataset, ForecastingTrainPoolSubset):
            dataset.begin_hpo_invocation(study)
        setup_s = perf_counter() - started

    def run_attributed_optimization() -> HpoTrialStateFields:
        invocation = start_optuna_invocation(study)
        study.optimize(
            attribute_objective_to_invocation(objective, invocation),
            n_trials=n_trials,
            callbacks=[convergence_callback(patience, threshold)] if convergence_stop else [],
            catch=(RuntimeError,),
        )
        return trial_state_accounting(study, invocation).serialized_fields()

    if segmented_result is not None:
        state_fields = segmented_result.state_fields
    elif stage1_claim is not None:
        state_fields = run_stage1_optimization(
            study,
            objective,
            stage1_claim_run(study, stage1_claim),
        )
    else:
        state_fields = run_attributed_optimization()
    trial_summaries = trial_metric_summaries(study)
    _ = parse_complete_trial_evidence(
        parse_json_value(json.dumps(trial_summaries, allow_nan=False)),
        primary_metric,
    )
    best_trial = study.best_trial
    if segmented_result is not None:
        winner = segmented_result.cursor
        if (best_trial.number != winner.best_trial_number
                or best_trial.params != winner.best_params or best_trial.value != winner.best_value):
            raise Stage1ClaimError("best_trial_mismatch", "Returned winner differs from durable HPO_DONE")
    best_value = best_trial.value
    if best_value is None:
        raise HpoClaimContractError(
            "missing_best_trial_value",
            "study.best_trial.value",
            "claim-grade COMPLETE trial must have a finite value",
        )
    best_params_value = parse_json_value(
        json.dumps(best_trial.params, allow_nan=False)
    )
    if not is_json_object(best_params_value):
        raise HpoClaimContractError(
            "invalid_best_trial_params",
            "study.best_trial.params",
            "claim-grade COMPLETE trial params must be a JSON object",
        )

    return {
        **state_fields,
        "n_trials_requested": (
            stage1_claim.requested_global_target if stage1_claim is not None else n_trials
        ),
        # Pruned and failed trials consume attempts too; COMPLETE count is not a budget.
        "converged_early": (
            stage1_claim is None
            and convergence_stop
            and state_fields["n_trials_started_this_run"] < n_trials
        ),
        "timing": {
            "setup_s": setup_s,
            # These stages occur outside run_hpo and are measured by its CLI callers.
            "dataset_build_s": 0.0,
            "trial_fit_s": trial_fit_s,
            "final_eval_s": 0.0,
            "total_s": perf_counter() - started,
        },
        "best_trial": best_trial.number,
        "best_params": best_params_value,
        "best_value": best_value,
        "trials": trial_summaries,
        "study": study,
    }
