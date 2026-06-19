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
