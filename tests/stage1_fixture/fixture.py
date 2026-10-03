"""Small deterministic inputs; no replacement training or pruning algorithms."""
from __future__ import annotations

import os
import random
from contextvars import ContextVar
from fnmatch import fnmatchcase
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import Dataset

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue
from offshore_dl.models.base import BaseModel
from offshore_dl.training.optuna_objective import OptunaObjective

# This is the entire scientific projection allowlist. Paths are normalized by
# the CLI, not discarded. In particular seeds, metrics and RNG state are kept.
SCIENTIFIC_PROJECTION_EXCLUDED_KEYS = (
    "datetime*", "timestamp*", "*_utc", "wall_time*", "elapsed*", "cost*",
    "segment*", "scheduler_job_id", "invocation*",
)
SEARCH_SPACE: JsonObject = {
    "lr": {"type": "float", "low": 1e-3, "high": 1e-1, "log": True},
    "hidden": {"type": "int", "low": 4, "high": 16},
    "dropout": {"type": "float", "low": 0.0, "high": 0.5},
}
ACTIVE_TRIAL: ContextVar[Any] = ContextVar("stage1_fixture_trial", default=None)


class TinyClassificationDataset(Dataset[tuple[torch.Tensor, int]]):
    # __len__ is required by OptunaObjective's Sized check and Subset/CV.
    # __getitem__ supplies float32 features for torch.stack in _feature_stats,
    # and integer targets for class weights / classification metrics.
    # labels and groups feed HoldoutSplitter, then pool-local labels/groups feed
    # StratifiedGroupKFoldSKLearn; run_nested maps those local splits to globals.
    # n_vars/window_size mirror the real script's runtime-shape attributes.
    n_vars = 4
    window_size = 16

    def __init__(self) -> None:
        rng = np.random.RandomState(42)
        self.groups = np.repeat(np.arange(24), 10)
        self.labels = (np.arange(240) % 3).astype(np.int64)
        features = rng.normal(0, 0.2, (240, 16, 4)).astype(np.float32)
        features[:, :, :3] += np.eye(3, dtype=np.float32)[self.labels, None, :]
        self.features = torch.from_numpy(features)

    def __len__(self) -> int:
        return 240

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.features[index], int(self.labels[index])


class RunnerDataset(Dataset[tuple[torch.Tensor, int, dict[str, str]]]):
    # NormalizedSubset.__getitem__, compute_stats and _compute_class_weights
    # unpack THREE values, not the toy dataset's public pair. The real 3W script
    # reads metadata['instance_id']; this adapter supplies it without altering
    # either the requested pair contract or any production code.
    # No imputation/feature_schema/prediction_item hooks are required on this
    # ordinary, finite classification path (they are optional runner hooks).
    def __init__(self, dataset: TinyClassificationDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        features, target = self.dataset[index]
        return features, target, {"instance_id": str(self.dataset.groups[index])}


class TrialContextObjective(OptunaObjective):
    """Bind identity only; suggestions, folding, metrics and pruning stay real."""

    def __call__(self, trial, *, resume=None):
        token = ACTIVE_TRIAL.set(trial)
        try:
            return super().__call__(trial, resume=resume)
        finally:
            ACTIVE_TRIAL.reset(token)


class TinyModel(BaseModel):
    fail_closed_numeric_health = True

    def __init__(
        self, hidden: int = 8, dropout: float = 0.1, lr: float = 0.01,
        n_vars: int = 4, n_classes: int = 3, task: str = "classification",
    ) -> None:
        # _construct_model requires an actual BaseModel, and n_classes must be
        # explicit in model_kwargs for _classification_class_labels. BaseModel
        # supplies weighted CE, AdamW and the fail-closed training boundary.
        super().__init__(task=task, n_vars=n_vars)
        self.lr = lr
        self.hidden = nn.Linear(n_vars, hidden)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden, n_classes)
        # Both non-Torch RNG streams affect relative logits, not a common shift
        # that softmax would cancel. Torch affects initialization and dropout.
        self.register_buffer("rng_scale", torch.tensor([
            0.5 + random.random(), 0.5 + float(np.random.random()), 1.0,
        ]))
        # Read the live trial number on EVERY model construction. Context is
        # cleared before final CV/full-pool fitting, so neither bias nor NaN
        # injection can leak from a selected trial into the final phase.
        trial = ACTIVE_TRIAL.get()
        self.trial_number = None if trial is None else trial.number
        nan_trial = os.environ.get("STAGE1_FIXTURE_NAN_TRIAL")
        self.emit_nan = nan_trial is not None and self.trial_number == int(nan_trial)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.hidden(x.mean(dim=1)))
        outputs = self.output(self.dropout(hidden)) * self.rng_scale
        if self.trial_number == 5:
            # Collapse predictions to class 0 through the real forward path.
            # Training/backprop still run normally, but the finite bias dwarfs
            # what this trial can learn in three epochs. Actual F1 is therefore
            # poor, allowing the unchanged maximizing MedianPruner to prune it.
            outputs = outputs + outputs.new_tensor([100.0, 0.0, 0.0])
        return outputs * float("nan") if self.emit_nan else outputs


def make_cfg(storage: str | None = None) -> DictConfig:
    return OmegaConf.create({
        "device": "cpu",
        "training": {
            "max_epochs": 3, "batch_size": 16, "scheduler": "cosine",
            "checkpoint_metric": "f1_macro", "checkpoint_mode": "max",
            "early_stopping_patience": 10, "gradient_clip_val": 1.0,
            "lr": 0.01, "weight_decay": 1e-4,
        },
        "model": {"training": {}},
        "optuna": {
            "storage": storage, "pruner": "median", "n_trials_min": 30,
            "convergence_patience": 20, "convergence_threshold": 0.005,
        },
    })


def scientific_projection(value: JsonValue, stripped: set[str]) -> JsonValue:
    if isinstance(value, dict):
        projected: JsonObject = {}
        for key, item in value.items():
            if any(fnmatchcase(key, pattern) for pattern in SCIENTIFIC_PROJECTION_EXCLUDED_KEYS):
                stripped.add(key)
            else:
                projected[key] = scientific_projection(item, stripped)
        return projected
    if isinstance(value, list):
        return [scientific_projection(item, stripped) for item in value]
    return value
