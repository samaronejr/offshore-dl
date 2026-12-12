from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence, Sized
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol, TypedDict, runtime_checkable

from omegaconf import DictConfig, OmegaConf

import offshore_dl.training.optuna_objective_metric as objective_metric
from offshore_dl.evaluation.aggregation import CvAggregate, FoldResult
from offshore_dl.training.optuna_trial_metrics import (
    AggregateStage,
    TrialMetricContext,
    TrialWithCvAttrs,
    reset_trial_metric_attrs,
    set_trial_aggregate_stage,
    store_trial_cv_aggregate,
    store_trial_metric_snapshot,
)
from offshore_dl.training.trial_metric_provenance import CvMetricProvenance


class ObjectiveTrial(TrialWithCvAttrs, Protocol):
    def report(self, value: float, step: int) -> None: ...

    def should_prune(self) -> bool: ...


@runtime_checkable
class CvWithPlannedSplits(Protocol):
    def get_splits(self, n_samples: int, /) -> Sized: ...


class ObjectiveRunResult(TypedDict, total=False):
    aggregate: CvAggregate
    cv_metric_provenance: CvMetricProvenance
    fold_results: list[FoldResult]
    n_folds: int
    observed_fold_count: int
    planned_fold_count: int


@dataclass(frozen=True)
class TrialResumeContext:
    """Saved fold prefix and the post-report checkpoint hook for a live trial."""

    completed_fold_results: Sequence[FoldResult]
    fold_checkpoint: Callable[[int, list[FoldResult]], None] | None


@runtime_checkable
class ObjectiveRunner(Protocol):
    def run(
        self,
        experiment_name: str | None = None,
        use_mlflow: bool = True,
        fold_callback: Callable[[int, list[FoldResult]], None] | None = None,
        *,
        completed_fold_results: Sequence[FoldResult] | None = None,
        fold_checkpoint: Callable[[int, list[FoldResult]], None] | None = None,
    ) -> ObjectiveRunResult: ...


class ObjectiveRunnerAdapter:
    def __init__(self, candidate: object) -> None:
        if not isinstance(candidate, ObjectiveRunner):
            msg = "Experiment runner does not satisfy the objective run contract"
            raise TypeError(msg)
        self._runner: ObjectiveRunner = candidate

    def run(
        self,
        *,
        use_mlflow: bool,
    ) -> ObjectiveRunResult:
        return self._runner.run(use_mlflow=use_mlflow)

    def run_with_callback(
        self,
        *,
        use_mlflow: bool,
        fold_callback: Callable[[int, list[FoldResult]], None],
        completed_fold_results: Sequence[FoldResult] | None = None,
        fold_checkpoint: Callable[[int, list[FoldResult]], None] | None = None,
    ) -> ObjectiveRunResult:
        if completed_fold_results is None and fold_checkpoint is None:
            return self._runner.run(use_mlflow=use_mlflow, fold_callback=fold_callback)
        return self._runner.run(
            use_mlflow=use_mlflow,
            fold_callback=fold_callback,
            completed_fold_results=completed_fold_results,
            fold_checkpoint=fold_checkpoint,
        )


class OptunaObjective:
    def __init__(
        self,
        model_class: type,
        dataset: object,
        cv_strategy: object,
        base_cfg: DictConfig,
        model_kwargs: dict,
        primary_metric: str = "val_loss",
        search_space: dict | None = None,
        forecasting_preprocessing_profile: str | None = None,
        classification_preprocessing_profile: str | None = None,
        trial_fit_s: list[float] | None = None,
    ) -> None:
        objective_metric.validate_declared_objective_metric(primary_metric)
        self.model_class = model_class
        self.dataset = dataset
        self.cv_strategy = cv_strategy
        self.base_cfg = base_cfg
        self.model_kwargs = model_kwargs
        self.primary_metric = primary_metric
        self.search_space = search_space or {}
        self.forecasting_preprocessing_profile = forecasting_preprocessing_profile
        self.classification_preprocessing_profile = classification_preprocessing_profile
        self.trial_fit_s = trial_fit_s

    OPTIMIZER_PARAMS = {"lr", "weight_decay"}
    TRAINING_PARAMS = {"batch_size", "max_epochs", "scheduler", "gradient_clip_val"}

    def __call__(
        self, trial: ObjectiveTrial, *, resume: TrialResumeContext | None = None,
    ) -> float:
        if resume is None:
            reset_trial_metric_attrs(trial)
        kwargs = dict(self.model_kwargs)
        created_cfg = OmegaConf.create(OmegaConf.to_container(self.base_cfg, resolve=True))
        if not isinstance(created_cfg, DictConfig):
            msg = "Objective configuration must be a mapping"
            raise TypeError(msg)
        cfg = created_cfg

        for param_name, spec in self.search_space.items():
            value = self._suggest(trial, param_name, spec)
            if param_name in self.OPTIMIZER_PARAMS:
                kwargs[param_name] = value
                OmegaConf.update(cfg, f"training.{param_name}", value, merge=True)
                OmegaConf.update(cfg, f"model.training.{param_name}", value, merge=True)
            elif param_name in self.TRAINING_PARAMS:
                OmegaConf.update(cfg, f"training.{param_name}", value, merge=True)
                if param_name == "scheduler":
                    OmegaConf.update(cfg, "model.training.scheduler", value, merge=True)
            else:
                kwargs[param_name] = value

        if "branch_width" in kwargs:
            w = kwargs.pop("branch_width")
            kwargs["branch_hidden"] = [w, w]

        from offshore_dl.training.experiment import ExperimentRunner
        from offshore_dl.training.forecasting_hpo_subset import (
            ForecastingTrainPoolSubset,
        )
        from offshore_dl.training.hpo_batch_admission import admit_batch_trial

        if isinstance(self.dataset, ForecastingTrainPoolSubset):
            self.dataset.begin_hpo_trial(trial)
            admit_batch_trial(trial, cfg)

        runner_candidate = ExperimentRunner(
            model_class=self.model_class,
            dataset=self.dataset,
            cv_strategy=self.cv_strategy,
            cfg=cfg,
            model_kwargs=kwargs,
            forecasting_preprocessing_profile=self.forecasting_preprocessing_profile,
            classification_preprocessing_profile=self.classification_preprocessing_profile,
        )
        supports_fold_callback = (
            "fold_callback" in inspect.signature(runner_candidate.run).parameters
        )
        runner = ObjectiveRunnerAdapter(runner_candidate)

        planned_fold_count = None
        if supports_fold_callback:
            if not isinstance(self.dataset, Sized):
                msg = "Objective dataset must expose its sample count"
                raise TypeError(msg)
            if not isinstance(self.cv_strategy, CvWithPlannedSplits):
                msg = "Objective CV strategy must expose planned splits"
                raise TypeError(msg)
            planned_fold_count = len(self.cv_strategy.get_splits(len(self.dataset)))
            if resume is not None:
                saved_planned_fold_count = getattr(trial, "user_attrs", {}).get("planned_fold_count")
                if saved_planned_fold_count is not None and saved_planned_fold_count != planned_fold_count:
                    raise ValueError("Saved planned fold count does not match CV splits")
            fold_callback = self._make_fold_callback(trial, planned_fold_count)
            fold_started = perf_counter()

            def timed_fold_callback(fold_idx: int, folds: list[FoldResult]) -> None:
                nonlocal fold_started
                # Includes fold preprocessing, fitting and validation, but not Optuna I/O.
                if self.trial_fit_s is not None:
                    self.trial_fit_s.append(perf_counter() - fold_started)
                fold_callback(fold_idx, folds)
                fold_started = perf_counter()

            results: ObjectiveRunResult = runner.run_with_callback(
                use_mlflow=False,
                fold_callback=timed_fold_callback,
                completed_fold_results=None if resume is None else resume.completed_fold_results,
                fold_checkpoint=None if resume is None else resume.fold_checkpoint,
            )
        else:
            if resume is not None:
                raise TypeError("Trial resume requires runner fold-callback support")
            results = runner.run(use_mlflow=False)
        fold_results = results.get("fold_results")
        if fold_results is not None:
            fold_results = objective_metric.canonicalize_objective_folds(fold_results)
            results["fold_results"] = fold_results
            observed_fold_count = len(fold_results)
            coverage = objective_metric.complete_fold_coverage(
                planned_fold_count,
                results.get("planned_fold_count"),
                observed_fold_count,
            )
            aggregate = store_trial_metric_snapshot(
                trial,
                fold_results,
                TrialMetricContext(
                    primary_metric=self.primary_metric,
                    planned_fold_count=coverage.planned_fold_count,
                    aggregate_stage=AggregateStage.COMPLETE,
                ),
            )
        else:
            try:
                snapshot = objective_metric.aggregate_objective_snapshot(
                    objective_metric.AggregateObjectiveInput(
                        aggregate=results.get("aggregate"),
                        planned_fold_count=results.get("planned_fold_count"),
                        observed_fold_count=results.get("observed_fold_count"),
                        metric_provenance=results.get("cv_metric_provenance"),
                    ),
                    self.primary_metric,
                )
            except objective_metric.ObjectiveMetricUnavailable as error:
                trial.set_user_attr("planned_fold_count", error.coverage.planned_fold_count)
                trial.set_user_attr("observed_fold_count", error.coverage.observed_fold_count)
                trial.set_user_attr("objective_unavailable_reason", str(error))
                set_trial_aggregate_stage(trial, AggregateStage.PRUNED)
                raise
            aggregate = snapshot.aggregate
            coverage = snapshot.coverage
            trial.set_user_attr("planned_fold_count", coverage.planned_fold_count)
            trial.set_user_attr("observed_fold_count", coverage.observed_fold_count)
            set_trial_aggregate_stage(trial, AggregateStage.COMPLETE)
            if snapshot.metric_provenance is not None:
                trial.set_user_attr("cv_metric_provenance", snapshot.metric_provenance)
            store_trial_cv_aggregate(trial, aggregate)

        import optuna

        try:
            return self._objective_value(aggregate, coverage)
        except optuna.TrialPruned as error:
            trial.set_user_attr("objective_unavailable_reason", str(error))
            set_trial_aggregate_stage(trial, AggregateStage.PRUNED)
            raise

    def _make_fold_callback(
        self,
        trial: ObjectiveTrial,
        planned_fold_count: int | None = None,
    ) -> Callable[[int, list[FoldResult]], None]:
        def callback(fold_idx: int, fold_results: list[FoldResult]) -> None:
            if not fold_results:
                return

            complete_coverage = objective_metric.complete_fold_coverage(
                planned_fold_count, None, len(fold_results)
            )
            fold_results = objective_metric.canonicalize_objective_folds(fold_results)
            aggregate = store_trial_metric_snapshot(
                trial,
                fold_results,
                TrialMetricContext(
                    primary_metric=self.primary_metric,
                    planned_fold_count=complete_coverage.planned_fold_count,
                    aggregate_stage=AggregateStage.PARTIAL,
                ),
            )
            import optuna

            try:
                value = self._objective_value(
                    aggregate,
                    objective_metric.ObjectiveMetricCoverage(
                        complete_coverage.planned_fold_count,
                        complete_coverage.observed_fold_count,
                        False,
                    ),
                )
            except optuna.TrialPruned as error:
                trial.set_user_attr("objective_unavailable_reason", str(error))
                set_trial_aggregate_stage(trial, AggregateStage.PRUNED)
                raise

            trial.report(value, step=fold_idx)
            if trial.should_prune():
                set_trial_aggregate_stage(trial, AggregateStage.PRUNED)
                msg = (
                    f"Trial pruned after fold {fold_idx + 1} "
                    f"({self.primary_metric}={value:.6f})"
                )
                raise optuna.TrialPruned(msg)

        return callback

    def _objective_value(
        self,
        aggregate: CvAggregate | None,
        coverage: objective_metric.ObjectiveMetricCoverage,
    ) -> float:
        return objective_metric.declared_objective_value(
            self.primary_metric, aggregate, coverage
        )

    @staticmethod
    def _suggest(trial, name: str, spec: dict) -> Any:
        suggest_type = spec.get("type", "float")

        if suggest_type == "float":
            return trial.suggest_float(
                name,
                spec.get("low", 0.0001),
                spec.get("high", 0.1),
                log=spec.get("log", False),
            )
        elif suggest_type == "int":
            return trial.suggest_int(name, spec.get("low", 1), spec.get("high", 100))
        elif suggest_type == "categorical":
            return trial.suggest_categorical(name, spec.get("choices", []))
        else:
            msg = f"Unknown suggest type: {suggest_type!r}"
            raise ValueError(msg)
