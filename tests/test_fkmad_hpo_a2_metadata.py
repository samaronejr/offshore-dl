from __future__ import annotations

import numpy as np
import pytest

import scripts.run_optuna_hpo as run_optuna_hpo


A2_PROFILE = "a2_dual_branch_raw_plus_preprocessed"


def test_fkmad_hpo_a2_routes_profile_and_records_effective_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hpo_call = {}
    runner_calls = []

    class TinyDataset:
        def __len__(self) -> int:
            return 4

        def __getitem__(self, index: int) -> tuple[np.ndarray, int, dict[str, int]]:
            return np.zeros((2, 3), dtype=np.float32), index % 2, {"instance_id": index}

    class TinyHoldoutSplitter:
        def __init__(
            self,
            *,
            test_ratio: float,
            mode: str,
            labels: np.ndarray,
            groups: np.ndarray,
        ) -> None:
            self.test_ratio = test_ratio
            self.mode = mode
            self.labels = labels
            self.groups = groups

        def split(self, _n_samples: int) -> tuple[np.ndarray, np.ndarray]:
            return np.array([0, 1, 2]), np.array([3])

    class TinyCv:
        def __init__(
            self,
            *,
            n_folds: int,
            labels: np.ndarray,
            groups: np.ndarray,
            seed: int,
        ) -> None:
            self.n_folds = n_folds
            self.labels = labels
            self.groups = groups
            self.seed = seed

    class TinyRunner:
        def __init__(self, **kwargs) -> None:
            runner_calls.append(kwargs)

        def run_nested(
            self,
            *,
            train_pool: np.ndarray,
            test_indices: np.ndarray,
            use_mlflow: bool,
        ):
            return {
                "test_metrics": {"f1_macro": 0.962, "accuracy": 0.966},
                "cv_aggregate": {"f1_macro_mean": 0.958, "f1_macro_std": 0.01},
                "retrain_history": {},
                "preprocessing_metadata": {
                    "branch_mode": "raw_plus_preprocessed",
                },
                "model_shape_metadata": {
                    "branch_mode": "raw_plus_preprocessed",
                    "n_vars": 54,
                    "raw_n_vars": 27,
                    "profile_n_vars": 27,
                    "profile_name": "robust_clip_scale",
                },
            }

    def fake_run_hpo(**kwargs: object) -> dict[str, object]:
        hpo_call.update(kwargs)
        return {
            "best_params": {"d_model": 128},
            "best_value": 0.92,
            "invocation_id": "00000000-0000-4000-8000-000000000001",
            "n_trials": 2,
            "n_trials_total": 2,
            "n_trials_complete": 2,
            "n_trials_pruned": 0,
            "n_trials_failed": 0,
            "n_trials_running": 0,
            "n_trials_waiting": 0,
            "n_trials_existing_before_run": 0,
            "n_trials_started_this_run": 2,
            "n_trials_foreign_started_during_run": 0,
            "n_trials_complete_this_run": 2,
            "n_trials_pruned_this_run": 0,
            "n_trials_failed_this_run": 0,
            "n_trials_running_this_run": 0,
            "n_trials_waiting_this_run": 0,
        }

    monkeypatch.setattr(
        run_optuna_hpo,
        "_get_3w_models",
        lambda: {
            "fkmad": {
                "class": type("TinyModel", (), {}),
                "config": "configs/models/fkmad.yaml",
                "kwargs": {"task": "classification", "n_vars": 27, "window_size": 14},
            }
        },
    )
    monkeypatch.setattr(run_optuna_hpo, "_load_3w_feature_dataset_for_hpo", TinyDataset)
    monkeypatch.setattr(run_optuna_hpo, "HoldoutSplitter", TinyHoldoutSplitter)
    monkeypatch.setattr(run_optuna_hpo, "StratifiedGroupKFoldSKLearn", TinyCv)
    monkeypatch.setattr("offshore_dl.training.optuna_utils.run_hpo", fake_run_hpo)
    monkeypatch.setattr("offshore_dl.training.experiment.ExperimentRunner", TinyRunner)

    result = run_optuna_hpo.run_3w_hpo(
        "fkmad",
        n_trials=2,
        device="cpu",
        trial_folds=2,
        preprocessing_profile=A2_PROFILE,
    )

    assert hpo_call["classification_preprocessing_profile"] == A2_PROFILE
    assert runner_calls[0]["classification_preprocessing_profile"] == A2_PROFILE
    assert result["hpo"]["best_params"]["input_norm_mode"] == "instance"
    assert result["hpo"]["best_params"]["branch_mode"] == "raw_plus_preprocessed"
    assert "best_trial" not in result["hpo"]
    assert result["best_kwargs"]["branch_mode"] == "raw_plus_preprocessed"
    assert result["best_kwargs"]["n_vars"] == 54
    assert result["best_kwargs"]["raw_n_vars"] == 27
    assert result["best_kwargs"]["profile_n_vars"] == 27
    assert result["best_kwargs"]["profile_name"] == "robust_clip_scale"
    assert result["preprocessing_metadata"]["branch_mode"] == "raw_plus_preprocessed"
    assert result["model_shape_metadata"]["branch_mode"] == "raw_plus_preprocessed"
    assert result["model_shape_metadata"]["n_vars"] == 54
