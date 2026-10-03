"""Small real training input for final-phase checkpoint tests and subprocess QA."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset
from typing_extensions import override

from offshore_dl.evaluation.cv import StratifiedGroupKFoldSKLearn
from offshore_dl.models.base import BaseModel
from offshore_dl.training.experiment import ExperimentRunner


class TinyDataset(Dataset[tuple[torch.Tensor, int, dict[str, str]]]):
    def __init__(self):
        self._input_imputer = None
        self.imputation_metadata = []
        self.fit_calls = 0

    def fit_input_imputer_for_samples(self, indices):
        self.fit_calls += 1
        self._input_imputer = float(np.mean(indices))
        self.imputation_metadata = [{"fill_value": self._input_imputer}]

    def __len__(self):
        return 60

    @override
    def __getitem__(self, index):
        fill = self._input_imputer or 0.0
        x = torch.tensor([[index % 2 + fill / 100], [index % 3 + 0.1]])
        return x, index % 2, {"instance_id": str(index)}


class TinyModel(BaseModel):
    def __init__(self, task="classification", n_vars=1, n_classes=2, **kwargs):
        super().__init__(task=task, n_vars=n_vars)
        self.n_classes = n_classes
        self.linear = torch.nn.Linear(n_vars, n_classes)

    def forward(self, x):
        output = self.linear(x.mean(dim=1))
        # Deliberately stochastic in eval: makes incorrect restore ordering observable.
        if not self.training:
            output = (
                output + torch.rand_like(output) + random.random() + np.random.random()
            )
        return output


def config():
    return OmegaConf.create(
        {
            "device": "cpu",
            "model": {"training": {}},
            "training": {
                "batch_size": 64,
                "max_epochs": 50,
                "early_stopping_patience": 1,
                "gradient_clip_val": 0.0,
                "scheduler": "cosine",
                "lr": 0.001,
                "checkpoint_metric": "f1_macro",
                "checkpoint_mode": "max",
            },
        }
    )


def runner():
    return ExperimentRunner(
        model_class=TinyModel,
        dataset=TinyDataset(),
        cv_strategy=StratifiedGroupKFoldSKLearn(
            n_folds=5, labels=np.arange(50) % 2, groups=np.arange(50), seed=42
        ),
        cfg=config(),
        model_kwargs={"task": "classification", "n_vars": 1, "n_classes": 2},
    )


def final_input(root: Path, *, publish=True):
    from offshore_dl.training.stage1_final_phase import (
        FinalEvaluationInput,
        FinalPhaseInput,
        FinalPhasePublication,
    )
    from tests.fkmad_canonical_fixtures import canonical_hpo_result, hpo_section

    root.mkdir(parents=True, exist_ok=True)
    cfg_path = root / "tiny.yaml"
    if not cfg_path.exists():
        OmegaConf.save(config(), cfg_path)
    hpo = hpo_section(canonical_hpo_result(
        "f1_macro",
        trial_values=(0.7,) * 5,
        final_cv_values=(0.7,) * 5,
        best_params={"lr": 0.001},
        test_metrics={"f1_macro": 0.7},
        n_train=50,
        n_test=10,
    ))
    return FinalPhaseInput(
        evaluation=FinalEvaluationInput(
            model_name="tiny",
            model_class=TinyModel,
            dataset=TinyDataset(),
            config_paths=(str(cfg_path),),
            base_model_kwargs={"task": "classification", "n_vars": 1, "n_classes": 2},
            hpo_result=hpo,
            trial_state={
                k: v
                for k, v in hpo.items()
                if k not in ("best_params", "best_value", "best_trial", "trials")
            },
            train_pool=np.arange(50),
            test_indices=np.arange(50, 60),
            pool_labels=np.arange(50) % 2,
            pool_groups=np.arange(50),
            device="cpu",
            n_trial_folds=5,
            use_mlflow=False,
        ),
        publication=FinalPhasePublication(
            output_path=root / "result.json",
            model_name="tiny",
            dataset="3w",
            campaign_summary_path=root / "summary.json",
            campaign_metadata={},
        )
        if publish
        else None,
    )


def seed():
    torch.set_num_threads(1)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
