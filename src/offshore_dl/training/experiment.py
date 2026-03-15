"""Experiment orchestration: CV folds × Trainer × MLflow × Optuna.

``ExperimentRunner.run()`` is the single entry point downstream model
slices call. Wires model + dataset + CV + metrics + Trainer + MLflow.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset

from offshore_dl.evaluation.cv import FoldNormalizer
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.models.base import model_summary
from offshore_dl.training.trainer import Trainer

logger = logging.getLogger(__name__)


def _setup_mlflow(cfg: DictConfig) -> bool:
    """Configure MLflow tracking. Returns True if available."""
    try:
        import mlflow

        tracking_uri = cfg.mlflow.tracking_uri if hasattr(cfg, "mlflow") else "mlruns"
        mlflow.set_tracking_uri(tracking_uri)
        return True
    except ImportError:
        logger.warning("mlflow not installed — runs will not be tracked")
        return False


class ExperimentRunner:
    """Orchestrates model training across CV folds with tracking.

    Usage::

        runner = ExperimentRunner(
            model_class=LSTMModel,
            dataset=my_dataset,
            cv_strategy=my_cv,
            cfg=cfg,
        )
        results = runner.run()

    Args:
        model_class: BaseModel subclass (not instance).
        dataset: Dataset instance.
        cv_strategy: BaseCVStrategy instance.
        cfg: Merged OmegaConf config.
        model_kwargs: Extra kwargs passed to model_class constructor.
    """

    def __init__(
        self,
        model_class: type,
        dataset: Any,
        cv_strategy: Any,
        cfg: DictConfig,
        model_kwargs: dict | None = None,
    ) -> None:
        self.model_class = model_class
        self.dataset = dataset
        self.cv_strategy = cv_strategy
        self.cfg = cfg
        self.model_kwargs = model_kwargs or {}

    def run(
        self,
        experiment_name: str | None = None,
        use_mlflow: bool = True,
    ) -> dict:
        """Run the full experiment across CV folds.

        Args:
            experiment_name: MLflow experiment name override.
            use_mlflow: Enable/disable MLflow logging.

        Returns:
            Dict with 'fold_results' (list of per-fold dicts),
            'aggregate' (mean±std metrics), and 'cost' (aggregated costs).
        """
        mlflow_available = False
        if use_mlflow:
            mlflow_available = _setup_mlflow(self.cfg)

        splits = self.cv_strategy.get_splits(len(self.dataset))
        task = self.model_kwargs.get("task", "classification")

        # Determine experiment name
        if experiment_name is None:
            prefix = self.cfg.mlflow.experiment_prefix if hasattr(self.cfg, "mlflow") else "offshore-dl"
            model_name = self.model_class.__name__
            ds_name = type(self.dataset).__name__
            experiment_name = f"{prefix}/{model_name}/{ds_name}"

        fold_results = []
        all_costs = []

        parent_run = None
        mlflow = None
        if mlflow_available:
            import mlflow as _mlflow
            mlflow = _mlflow
            mlflow.set_experiment(experiment_name)
            parent_run = mlflow.start_run(run_name="experiment")

        try:
            for fold_idx, (train_idx, val_idx) in enumerate(splits):
                logger.info("═══ Fold %d/%d ═══", fold_idx + 1, len(splits))

                fold_result = self._run_fold(
                    fold_idx, train_idx, val_idx, task,
                    mlflow=mlflow, parent_run=parent_run,
                )
                fold_results.append(fold_result)
                if "cost" in fold_result:
                    all_costs.append(fold_result["cost"])

        finally:
            if parent_run and mlflow:
                # Log aggregate metrics to parent
                agg = self._aggregate_folds(fold_results)
                if mlflow:
                    for key, val in agg.items():
                        try:
                            mlflow.log_metric(key, val)
                        except Exception:
                            pass
                mlflow.end_run()

        aggregate = self._aggregate_folds(fold_results)

        return {
            "fold_results": fold_results,
            "aggregate": aggregate,
            "cost": self._aggregate_costs(all_costs),
            "experiment_name": experiment_name,
            "n_folds": len(splits),
        }

    def _run_fold(
        self,
        fold_idx: int,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        task: str,
        mlflow: Any = None,
        parent_run: Any = None,
    ) -> dict:
        """Train and evaluate on a single fold."""
        # Create DataLoaders
        train_subset = Subset(self.dataset, train_idx.tolist())
        val_subset = Subset(self.dataset, val_idx.tolist())

        batch_size = self.cfg.training.batch_size if hasattr(self.cfg, "training") else 32
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)

        # Create model
        model = self.model_class(**self.model_kwargs)

        # Start MLflow child run
        child_run = None
        if mlflow and parent_run:
            child_run = mlflow.start_run(
                run_name=f"fold_{fold_idx}",
                nested=True,
            )
            # Log params
            try:
                flat = OmegaConf.to_container(self.cfg, resolve=True)
                flat_params = _flatten_dict(flat)
                # MLflow has a param length limit — truncate keys
                for k, v in list(flat_params.items())[:100]:
                    try:
                        mlflow.log_param(k[:250], str(v)[:250])
                    except Exception:
                        pass
            except Exception:
                pass
            mlflow.log_param("fold_idx", fold_idx)
            summary = model_summary(model)
            for k, v in summary.items():
                mlflow.log_param(f"model_{k}", v)

        try:
            # Train
            trainer = Trainer(cfg=self.cfg, device="cpu")
            history = trainer.fit(
                model, train_loader, val_loader,
                max_epochs=self.cfg.training.max_epochs if hasattr(self.cfg, "training") else 5,
            )

            # Log per-epoch metrics to MLflow
            if mlflow and child_run:
                for epoch, (tl, vl) in enumerate(zip(history["train_loss"], history["val_loss"])):
                    mlflow.log_metrics({"train_loss": tl, "val_loss": vl}, step=epoch)

            # Collect predictions on val set
            model.eval()
            all_preds = []
            all_targets = []
            for batch in val_loader:
                preds = model.predict(batch)
                all_preds.append(preds.cpu())
                _, targets, _ = batch
                if isinstance(targets, torch.Tensor):
                    all_targets.append(targets.cpu())
                else:
                    all_targets.append(torch.tensor(targets))

            predictions = torch.cat(all_preds).numpy()
            targets = torch.cat(all_targets).numpy()

            # Compute metrics
            metrics = MetricRegistry.compute(task, predictions, targets)

            # Log fold metrics to MLflow
            if mlflow and child_run:
                for k, v in metrics.items():
                    try:
                        mlflow.log_metric(f"val_{k}", v)
                    except Exception:
                        pass

            fold_result = {
                "fold_idx": fold_idx,
                "metrics": metrics,
                "history": {
                    "epochs_run": history["epochs_run"],
                    "best_epoch": history["best_epoch"],
                    "stopped_early": history["stopped_early"],
                    "final_train_loss": history["train_loss"][-1] if history["train_loss"] else None,
                    "final_val_loss": history["val_loss"][-1] if history["val_loss"] else None,
                },
                "cost": history.get("cost", {}),
            }

        finally:
            if mlflow and child_run:
                mlflow.end_run()

        return fold_result

    @staticmethod
    def _aggregate_folds(fold_results: list[dict]) -> dict:
        """Aggregate per-fold metrics into mean±std."""
        if not fold_results:
            return {}

        all_keys = set()
        for fr in fold_results:
            if "metrics" in fr:
                all_keys.update(fr["metrics"].keys())

        agg = {}
        for key in sorted(all_keys):
            values = []
            for fr in fold_results:
                v = fr.get("metrics", {}).get(key)
                if v is not None and np.isfinite(v):
                    values.append(v)
            if values:
                agg[f"{key}_mean"] = float(np.mean(values))
                agg[f"{key}_std"] = float(np.std(values))

        return agg

    @staticmethod
    def _aggregate_costs(costs: list[dict]) -> dict:
        """Aggregate cost tracker results."""
        if not costs:
            return {}
        agg = {}
        for key in costs[0]:
            values = [c.get(key, 0) for c in costs]
            if isinstance(values[0], (int, float)):
                agg[f"{key}_total"] = sum(values)
                agg[f"{key}_mean"] = float(np.mean(values))
        return agg


def _flatten_dict(d: dict, prefix: str = "") -> dict:
    """Flatten a nested dict for MLflow param logging."""
    items = {}
    for k, v in d.items():
        new_key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            items.update(_flatten_dict(v, new_key))
        else:
            items[new_key] = v
    return items
