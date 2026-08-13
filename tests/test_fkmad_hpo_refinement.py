from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_fkmad_fixed_params_eval  # noqa: E402
import run_optuna_hpo  # noqa: E402
from offshore_dl.models.base import instance_normalize  # noqa: E402
from offshore_dl.models.fkmad_gating import apply_input_norm_mode  # noqa: E402


def _fkmad_search_space(path: str) -> DictConfig:
    search_space = OmegaConf.load(path).model.optuna_search_space
    if not isinstance(search_space, DictConfig):
        message = f"expected DictConfig search space in {path}"
        raise AssertionError(message)
    return search_space


def test_fkmad_input_norm_keeps_short_feature_matrix_unchanged() -> None:
    features = torch.linspace(-3.0, 5.0, steps=2 * 14 * 4).reshape(2, 14, 4)

    normalized = apply_input_norm_mode(features, "instance", None)

    assert torch.equal(normalized, features)


def test_fkmad_input_norm_still_normalizes_long_raw_window() -> None:
    raw_window = torch.linspace(-300.0, 800.0, steps=2 * 720 * 4).reshape(2, 720, 4)

    normalized = apply_input_norm_mode(raw_window, "instance", None)

    assert torch.allclose(normalized, instance_normalize(raw_window))
    assert not torch.equal(normalized, raw_window)


def test_fkmad_gated_norm_clamps_bypass_branch_but_off_stays_exact() -> None:
    features = torch.tensor(
        [[[1000.0, -1000.0], [500.0, -500.0], [250.0, -250.0]]],
        dtype=torch.float32,
    )
    gate_logit = torch.tensor(-20.0)

    gated = apply_input_norm_mode(features, "gated", gate_logit)
    off = apply_input_norm_mode(features, "off", gate_logit)

    assert torch.equal(off, features)
    assert gated.max() <= 10.0
    assert gated.min() >= -10.0


def test_fkmad_hpo_search_includes_input_norm_mode_choices() -> None:
    for path in ("configs/models/fkmad.yaml", "configs/models/fkmad_hpo.yaml"):
        cfg = OmegaConf.load(path)
        search = _fkmad_search_space(path)

        assert cfg.model.architecture.input_norm_mode == "instance"
        assert "input_norm_mode" in search, f"{Path(path).name} missing input_norm_mode"
        assert list(search.input_norm_mode.choices) == ["instance", "gated"]
        assert list(search.d_model.choices) == [128, 256]
        assert list(search.d_state.choices) == [16, 32]
        assert search.n_fourier_freqs.low == 8
        assert search.n_fourier_freqs.high == 16
        assert list(search.fourier_rank.choices) == [32, 64]
        assert search.n_mamba_layers.low == 2
        assert search.n_mamba_layers.high == 3
        assert search.gamma_z_init.low == 1.5
        assert search.gamma_z_init.high == 3.5
        assert search.dropout.low == 0.2
        assert search.dropout.high == 0.4
        assert search.lr.low == 0.0008
        assert search.lr.high == 0.0025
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


def test_fkmad_a3_campaign_requires_single_branch_result_param() -> None:
    params = run_optuna_hpo._required_result_params(
        "fkmad",
        campaign_id="fkmad-a3-single-branch-smoke-20260620",
    )

    assert params == ("input_norm_mode", "branch_mode")


def test_fkmad_a0_omitted_and_explicit_single_branch_remain_compatible() -> None:
    assert run_optuna_hpo._required_result_params("fkmad") == ("input_norm_mode",)

    omitted = run_optuna_hpo._best_params_for_result(
        best_params={"input_norm_mode": "instance"},
        best_kwargs={"branch_mode": "single"},
        required_params=run_optuna_hpo._required_result_params("fkmad"),
    )
    explicit = run_optuna_hpo._best_params_for_result(
        best_params={"input_norm_mode": "instance", "branch_mode": "single"},
        best_kwargs={},
        required_params=run_optuna_hpo._required_result_params("fkmad"),
    )

    assert omitted == {"input_norm_mode": "instance"}
    assert explicit == {"input_norm_mode": "instance", "branch_mode": "single"}


def test_fkmad_a3_result_params_record_single_branch_from_best_kwargs() -> None:
    result_params = run_optuna_hpo._best_params_for_result(
        best_params={"d_model": 128},
        best_kwargs={"input_norm_mode": "instance", "branch_mode": "single"},
        required_params=run_optuna_hpo._required_result_params(
            "fkmad",
            campaign_id="fkmad-a3-single-branch-smoke-20260620",
        ),
    )

    assert result_params["input_norm_mode"] == "instance"
    assert result_params["branch_mode"] == "single"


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

    def fake_run_hpo(**_kwargs: object) -> dict[str, object]:
        return {
            "best_params": {"d_model": 128},
            "best_value": 0.91,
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
    monkeypatch.setattr(
        "offshore_dl.training.optuna_utils.run_hpo",
        fake_run_hpo,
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
    assert "best_trial" not in result["hpo"]
    assert "branch_mode" not in result["hpo"]["best_params"]
    assert "branch_mode" not in result["best_kwargs"]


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
