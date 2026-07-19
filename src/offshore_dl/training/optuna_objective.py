from __future__ import annotations

import inspect
import numbers
from collections.abc import Callable, Sized
from typing import Any, Protocol, TypedDict, runtime_checkable

from omegaconf import DictConfig, OmegaConf

from offshore_dl.evaluation.aggregation import CvAggregate, FoldResult
from offshore_dl.training.optuna_trial_metrics import (
    AggregateStage,
    TrialWithCvAttrs,
    TrialMetricContext,
    set_trial_aggregate_stage,
    store_trial_cv_aggregate,
    store_trial_metric_snapshot,
)


class ObjectiveTrial(TrialWithCvAttrs, Protocol):
    def report(self, value: float, step: int) -> None: ...

    def should_prune(self) -> bool: ...


@runtime_checkable
class CvWithPlannedSplits(Protocol):
    def get_splits(self, n_samples: int, /) -> Sized: ...


class ObjectiveRunResult(TypedDict, total=False):
    aggregate: CvAggregate
    fold_results: list[FoldResult]
    n_folds: int


@runtime_checkable
class ObjectiveRunner(Protocol):
    def run(
        self,
        experiment_name: str | None = None,
        use_mlflow: bool = True,
        fold_callback: Callable[[int, list[FoldResult]], None] | None = None,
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
    ) -> ObjectiveRunResult:
        return self._runner.run(use_mlflow=use_mlflow, fold_callback=fold_callback)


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
    ) -> None:
        self.model_class = model_class
        self.dataset = dataset
        self.cv_strategy = cv_strategy
        self.base_cfg = base_cfg
        self.model_kwargs = model_kwargs
        self.primary_metric = primary_metric
        self.search_space = search_space or {}
        self.forecasting_preprocessing_profile = forecasting_preprocessing_profile
        self.classification_preprocessing_profile = classification_preprocessing_profile

    OPTIMIZER_PARAMS = {"lr", "weight_decay"}
    TRAINING_PARAMS = {"batch_size", "max_epochs", "scheduler", "gradient_clip_val"}

    def __call__(self, trial: ObjectiveTrial) -> float:
        kwargs = dict(self.model_kwargs)
        created_cfg = OmegaConf.create(
            OmegaConf.to_container(self.base_cfg, resolve=True)
        )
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
            planned_fold_count = len(
                self.cv_strategy.get_splits(len(self.dataset))
            )
            results: ObjectiveRunResult = runner.run_with_callback(
                use_mlflow=False,
                fold_callback=self._make_fold_callback(
                    trial,
                    planned_fold_count,
                ),
            )
        else:
            results = runner.run(use_mlflow=False)
        fold_results = results.get("fold_results")
        if fold_results is not None:
            observed_fold_count = len(fold_results)
            reported_fold_count = results.get("n_folds")
            complete_planned_count = (
                planned_fold_count
                if planned_fold_count is not None
                else (
                    reported_fold_count
                    if isinstance(reported_fold_count, int)
                    and not isinstance(reported_fold_count, bool)
                    else observed_fold_count
                )
            )
            aggregate = store_trial_metric_snapshot(
                trial,
                fold_results,
                TrialMetricContext(
                    primary_metric=self.primary_metric,
                    planned_fold_count=complete_planned_count,
                    aggregate_stage=AggregateStage.COMPLETE,
                ),
            )
        else:
            aggregate = results.get("aggregate", {})
            store_trial_cv_aggregate(trial, aggregate)

        return self._objective_value(results, aggregate)

    def _make_fold_callback(
        self,
        trial: ObjectiveTrial,
        planned_fold_count: int | None = None,
    ) -> Callable[[int, list[FoldResult]], None]:
        def callback(fold_idx: int, fold_results: list[FoldResult]) -> None:
            if not fold_results:
                return

            aggregate = store_trial_metric_snapshot(
                trial,
                fold_results,
                TrialMetricContext(
                    primary_metric=self.primary_metric,
                    planned_fold_count=(
                        planned_fold_count
                        if planned_fold_count is not None
                        else len(fold_results)
                    ),
                    aggregate_stage=AggregateStage.PARTIAL,
                ),
            )
            value = self._objective_value({"fold_results": fold_results}, aggregate)
            if value is None:
                return

            import optuna

            trial.report(float(value), step=fold_idx)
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
        results: ObjectiveRunResult,
        aggregate: CvAggregate | None = None,
    ) -> float:
        aggregate = aggregate or {}

        metric_key = f"{self.primary_metric}_mean"
        if metric_key in aggregate:
            metric_value = aggregate[metric_key]
            if isinstance(metric_value, (int, float)) and not isinstance(
                metric_value, bool
            ):
                return float(metric_value)
            msg = f"Aggregate metric {metric_key!r} must be numeric"
            raise TypeError(msg)

        val_losses: list[float] = []
        for fold in results.get("fold_results", []):
            history = fold.get("history")
            if history is None:
                continue
            value = history.get("final_val_loss")
            if isinstance(value, bool):
                continue
            if isinstance(value, numbers.Real):
                val_losses.append(float(value))

        return float(sum(val_losses) / max(len(val_losses), 1))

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
