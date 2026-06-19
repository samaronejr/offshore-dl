from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from omegaconf import OmegaConf

from offshore_dl.analysis.fkmad_hpo_refinement import build_report, render_markdown

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_fkmad_fixed_params_eval  # noqa: E402
import run_optuna_hpo  # noqa: E402


def _fkmad_search_space(path: str):
    return OmegaConf.load(path).model.optuna_search_space


def test_fkmad_hpo_search_includes_stability_and_regularization_controls() -> None:
    for path in ("configs/models/fkmad.yaml", "configs/models/fkmad_hpo.yaml"):
        search = _fkmad_search_space(path)

        for key in (
            "lr",
            "weight_decay",
            "dropout",
            "gamma_z_init",
            "n_fourier_freqs",
            "fourier_rank",
            "label_smoothing",
            "gradient_clip_val",
            "input_norm_mode",
        ):
            assert key in search, f"{Path(path).name} missing {key}"

        assert search.label_smoothing.low == 0.0
        assert search.label_smoothing.high <= 0.1
        assert set(search.gradient_clip_val.choices) == {0.5, 1.0, 2.0}
        assert set(search.input_norm_mode.choices) == {"instance", "off", "gated"}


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
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def split(self, _n_samples: int) -> tuple[np.ndarray, np.ndarray]:
            return np.array([0, 1, 2]), np.array([3])

    monkeypatch.setattr(
        run_fkmad_fixed_params_eval,
        "_get_3w_models",
        lambda: {
            "fkmad": {
                "class": object,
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


def test_fkmad_hpo_does_not_default_to_focal_loss() -> None:
    cfg = OmegaConf.load("configs/models/fkmad.yaml")
    search = cfg.model.optuna_search_space

    assert not hasattr(cfg.model, "loss_type")
    assert "loss_type" not in search
    assert "focal_gamma" not in search


def test_fkmad_refinement_report_orders_stability_before_capacity() -> None:
    report = build_report("configs/models/fkmad.yaml")

    stages = [stage["stage"] for stage in report["stages"]]
    assert stages.index("S1_optimizer_and_stability") < stages.index(
        "S3_fourier_mamba_capacity"
    )
    assert report["avoid_focal_default"] is True
    assert "gradient_clip_val" in report["search_space"]
    assert "label_smoothing" in report["search_space"]


def test_fkmad_refinement_markdown_records_validation_guard() -> None:
    markdown = render_markdown(build_report("configs/models/fkmad.yaml"))

    assert "Do not promote any tuning result before held-out validation" in markdown
    assert "classification_preprocessing_profile" in markdown
