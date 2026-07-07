from __future__ import annotations

import inspect
from typing import Any

from omegaconf import DictConfig, OmegaConf

from offshore_dl.training.optuna_trial_metrics import (
    aggregate_cv_fold_metrics,
    store_trial_cv_aggregate,
)


class OptunaObjective:
    def __init__(
        self,
        model_class: type,
        dataset: Any,
        cv_strategy: Any,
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

    def __call__(self, trial) -> float:
        kwargs = dict(self.model_kwargs)
        cfg = OmegaConf.create(OmegaConf.to_container(self.base_cfg, resolve=True))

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

        runner = ExperimentRunner(
            model_class=self.model_class,
            dataset=self.dataset,
            cv_strategy=self.cv_strategy,
            cfg=cfg,
            model_kwargs=kwargs,
            forecasting_preprocessing_profile=self.forecasting_preprocessing_profile,
            classification_preprocessing_profile=self.classification_preprocessing_profile,
        )

        run_kwargs = {"use_mlflow": False}
        if "fold_callback" in inspect.signature(runner.run).parameters:
            run_kwargs["fold_callback"] = self._make_fold_callback(trial)
        results = runner.run(**run_kwargs)
        aggregate = results.get("aggregate", {})
        store_trial_cv_aggregate(trial, aggregate)

        return self._objective_value(results, aggregate)

    def _make_fold_callback(self, trial):
        def callback(fold_idx: int, fold_results: list[dict]) -> None:
            if not fold_results:
                return

            aggregate = aggregate_cv_fold_metrics(fold_results)
            store_trial_cv_aggregate(trial, aggregate)
            value = self._objective_value({"fold_results": fold_results}, aggregate)
            if value is None:
                return

            import optuna

            trial.report(float(value), step=fold_idx)
            if trial.should_prune():
                msg = (
                    f"Trial pruned after fold {fold_idx + 1} "
                    f"({self.primary_metric}={value:.6f})"
                )
                raise optuna.TrialPruned(msg)

        return callback

    def _objective_value(self, results: dict, aggregate: dict | None = None) -> float:
        aggregate = aggregate or {}

        metric_key = f"{self.primary_metric}_mean"
        if metric_key in aggregate:
            return float(aggregate[metric_key])

        val_losses = []
        for fr in results.get("fold_results", []):
            vl = fr.get("history", {}).get("final_val_loss")
            if vl is not None:
                val_losses.append(vl)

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
