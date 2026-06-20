from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_fkmad_fixed_params_eval  # noqa: E402
import run_optuna_hpo  # noqa: E402


def _fkmad_search_space(path: str) -> DictConfig:
    search_space = OmegaConf.load(path).model.optuna_search_space
    if not isinstance(search_space, DictConfig):
        message = f"expected DictConfig search space in {path}"
        raise AssertionError(message)
    return search_space


def test_fkmad_hpo_search_includes_input_norm_mode_choices() -> None:
    for path in ("configs/models/fkmad.yaml", "configs/models/fkmad_hpo.yaml"):
        cfg = OmegaConf.load(path)
        search = _fkmad_search_space(path)

        assert cfg.model.architecture.input_norm_mode == "instance"
        assert "input_norm_mode" in search, f"{Path(path).name} missing input_norm_mode"
        assert set(search.input_norm_mode.choices) == {"instance", "off", "gated"}
        assert "loss_type" not in search
        assert "focal_gamma" not in search


def test_fkmad_best_params_route_input_norm_mode_to_final_kwargs() -> None:
    cfg = OmegaConf.load("configs/models/fkmad.yaml")
    best_kwargs = run_optuna_hpo._apply_best_params_to_final_eval(
        best_params={"input_norm_mode": "gated"},
        base_kwargs={"task": "classification", "n_vars": 27, "window_size": 14},
        cfg=cfg,
    )

    assert best_kwargs["input_norm_mode"] == "gated"


def test_fkmad_missing_trial_norm_mode_is_recorded_from_effective_default() -> None:
    cfg = OmegaConf.load("configs/models/fkmad.yaml")
    best_kwargs = run_optuna_hpo._apply_best_params_to_final_eval(
        best_params={"d_model": 128},
        base_kwargs={"task": "classification", "n_vars": 27, "window_size": 14},
        cfg=cfg,
    )

    result_params = run_optuna_hpo._best_params_for_result(
        best_params={"d_model": 128},
        best_kwargs=best_kwargs,
        required_params=("input_norm_mode",),
    )

    assert best_kwargs["input_norm_mode"] == "instance"
    assert result_params["input_norm_mode"] == "instance"


def test_3w_profile_result_path_uses_profile_segment_without_forecasting_track() -> (
    None
):
    path = run_optuna_hpo._result_path(
        Path("results/hpo"),
        "3w",
        "fkmad-a2-dual-branch-smoke-20260620",
        "fkmad",
        preprocessing_profile="a2_dual_branch_raw_plus_preprocessed",
    )

    assert path == Path(
        "results/hpo/3w/fkmad-a2-dual-branch-smoke-20260620/"
        "a2_dual_branch_raw_plus_preprocessed/fkmad.json"
    )


def test_fkmad_a2_profile_requires_branch_mode_in_result_params() -> None:
    params = run_optuna_hpo._required_result_params(
        "fkmad",
        preprocessing_profile="a2_dual_branch_raw_plus_preprocessed",
    )

    assert params == ("input_norm_mode", "branch_mode")


def test_fkmad_run_3w_hpo_records_effective_norm_mode_when_trial_omits_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
            self.kwargs = kwargs

        def run_nested(
            self,
            *,
            train_pool: np.ndarray,
            test_indices: np.ndarray,
            use_mlflow: bool,
        ) -> dict[str, dict[str, float]]:
            return {
                "test_metrics": {"f1_macro": 0.958, "accuracy": 0.964},
                "cv_aggregate": {"f1_macro_mean": 0.952, "f1_macro_std": 0.01},
                "retrain_history": {},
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
    monkeypatch.setattr(
        "offshore_dl.training.optuna_utils.run_hpo",
        lambda **_kwargs: {
            "best_params": {"d_model": 128},
            "best_value": 0.91,
            "n_trials_completed": 2,
        },
    )
    monkeypatch.setattr("offshore_dl.training.experiment.ExperimentRunner", TinyRunner)

    result = run_optuna_hpo.run_3w_hpo(
        "fkmad",
        n_trials=2,
        device="cpu",
        trial_folds=2,
    )

    assert result["hpo"]["best_params"]["input_norm_mode"] == "instance"
    assert result["best_kwargs"]["input_norm_mode"] == "instance"


def test_fkmad_run_3w_hpo_routes_a2_profile_to_trials_and_final_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = "a2_dual_branch_raw_plus_preprocessed"
    hpo_call: dict[str, object] = {}
    runner_calls: list[dict[str, object]] = []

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
        ) -> dict[str, dict[str, float]]:
            return {
                "test_metrics": {"f1_macro": 0.962, "accuracy": 0.966},
                "cv_aggregate": {"f1_macro_mean": 0.958, "f1_macro_std": 0.01},
                "retrain_history": {},
            }

    def fake_run_hpo(**kwargs) -> dict[str, object]:
        hpo_call.update(kwargs)
        return {
            "best_params": {"d_model": 128},
            "best_value": 0.92,
            "n_trials_completed": 2,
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
        preprocessing_profile=profile,
    )

    assert hpo_call["classification_preprocessing_profile"] == profile
    assert runner_calls[0]["classification_preprocessing_profile"] == profile
    assert result["hpo"]["best_params"]["input_norm_mode"] == "instance"
    assert result["hpo"]["best_params"]["branch_mode"] == "raw_plus_preprocessed"
    assert result["best_kwargs"]["branch_mode"] == "raw_plus_preprocessed"


def test_fkmad_fixed_params_prepare_preserves_input_norm_mode_in_best_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
            seed: int,
        ) -> None:
            self.test_ratio = test_ratio
            self.mode = mode
            self.labels = labels
            self.groups = groups
            self.seed = seed

        def split(self, _n_samples: int) -> tuple[np.ndarray, np.ndarray]:
            return np.array([0, 1, 2]), np.array([3])

    monkeypatch.setattr(
        run_fkmad_fixed_params_eval,
        "_get_3w_models",
        lambda: {
            "fkmad": {
                "class": type("TinyModel", (), {}),
                "config": "configs/models/fkmad.yaml",
                "kwargs": {"task": "classification", "n_vars": 27, "window_size": 14},
            }
        },
    )
    monkeypatch.setattr(
        run_fkmad_fixed_params_eval,
        "_load_3w_feature_dataset_for_hpo",
        TinyDataset,
    )
    monkeypatch.setattr(
        run_fkmad_fixed_params_eval,
        "HoldoutSplitter",
        TinyHoldoutSplitter,
    )

    prepared = run_fkmad_fixed_params_eval._prepare_fixed_eval(
        source_result={"hpo": {"best_params": {"input_norm_mode": "gated"}}},
        device="cpu",
        split_seed=42,
    )

    assert prepared["best_kwargs"]["input_norm_mode"] == "gated"
