"""Tests for the forecasting HPO search-space sanitizer.

Covers ``offshore_dl.training.forecasting_search_space`` and its wiring into
the three forecasting flows of ``scripts/run_optuna_hpo.py``. GPU-free and
deterministic: the wiring tests stub the dataset, ``run_hpo``, and
``ExperimentRunner`` so no study or training ever runs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from offshore_dl.training.forecasting_search_space import (
    forecasting_search_space,
    search_space_sha256,
)
from offshore_dl.training.hpo_result_schema import ResultContractError
from offshore_dl.training.trainer import (
    FinalFitConfigurationError,
    Trainer,
)
from scripts import run_optuna_hpo

ROOT = Path(__file__).resolve().parents[1]

MODEL_CONFIGS: dict[str, str] = {
    "lstm": "configs/models/lstm.yaml",
    "patchtst": "configs/models/patchtst.yaml",
    "deeponet": "configs/models/deeponet.yaml",
    "tcn": "configs/models/tcn.yaml",
}

# The campaign datasets (ganymede, volve, spe_berg) all use input_window 90.
CAMPAIGN_WINDOW = 90


def _space(model_name: str, window_size: int = CAMPAIGN_WINDOW) -> dict:
    return forecasting_search_space(
        MODEL_CONFIGS[model_name], model_name, window_size=window_size
    )


# ── (a) crash dimension removed ──────────────────────────────────────────


@pytest.mark.parametrize("model_name", ["lstm", "deeponet"])
def test_no_reduce_on_plateau_in_scheduler_choices(model_name: str) -> None:
    space = _space(model_name)
    scheduler = space.get("scheduler")
    assert scheduler is not None, f"{model_name} lost its scheduler dimension"
    choices = scheduler["choices"]
    assert "reduce_on_plateau" not in choices
    assert "reduceonplateau" not in choices
    assert "ReduceLROnPlateau" not in choices
    assert len(choices) >= 2


# ── (b) deeponet dead dimensions at the campaign window ──────────────────


def test_deeponet_window_90_drops_dead_dimensions() -> None:
    space = _space("deeponet", window_size=90)
    for dead in ("branch_width", "branch_type", "loss_type", "focal_gamma"):
        assert dead not in space
    assert set(space) == {"rank", "lr", "dropout", "batch_size", "scheduler"}


# ── (c) deeponet short window keeps the branch dimensions ────────────────


def test_deeponet_window_30_keeps_branch_dimensions() -> None:
    space = _space("deeponet", window_size=30)
    assert "branch_width" in space
    assert "branch_type" in space
    # Classification-only dims stay dead even at short windows.
    assert "loss_type" not in space
    assert "focal_gamma" not in space


# ── (d) patchtst / tcn spaces unchanged from their YAML ──────────────────


@pytest.mark.parametrize("model_name", ["patchtst", "tcn"])
def test_space_unchanged_from_yaml(model_name: str) -> None:
    expected = run_optuna_hpo.model_search_space(MODEL_CONFIGS[model_name])
    assert _space(model_name) == expected


# ── (e) unrecognized keys fail closed ────────────────────────────────────


def _write_model_yaml(tmp_path: Path, extra_space: dict) -> str:
    doc = {
        "model": {
            "name": "lstm",
            "optuna_search_space": {
                "lr": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
                **extra_space,
            },
        }
    }
    path = tmp_path / "model.yaml"
    path.write_text(OmegaConf.to_yaml(OmegaConf.create(doc)))
    return str(path)


def test_unknown_key_raises(tmp_path: Path) -> None:
    config = _write_model_yaml(tmp_path, {"lerning_rate": {"type": "float"}})
    with pytest.raises(ResultContractError):
        forecasting_search_space(config, "lstm", window_size=CAMPAIGN_WINDOW)


def test_foreign_model_key_raises(tmp_path: Path) -> None:
    # ``hidden_size`` is a real lstm dimension but unrecognized for tcn —
    # a misspaced config must fail, not silently drop the dimension.
    config = _write_model_yaml(
        tmp_path, {"hidden_size": {"type": "int", "low": 1, "high": 3}}
    )
    with pytest.raises(ResultContractError):
        forecasting_search_space(config, "tcn", window_size=CAMPAIGN_WINDOW)


def test_unknown_model_raises() -> None:
    with pytest.raises(ResultContractError):
        forecasting_search_space(
            MODEL_CONFIGS["lstm"], "unknown_model", window_size=CAMPAIGN_WINDOW
        )


def test_empty_sanitized_space_raises(tmp_path: Path) -> None:
    # A space whose only dimension is a single surviving scheduler choice
    # sanitizes to nothing and must fail closed.
    config = _write_model_yaml(
        tmp_path,
        {
            "scheduler": {
                "type": "categorical",
                "choices": ["cosine", "reduce_on_plateau"],
            }
        },
    )
    # ``lr`` keeps the space non-empty, so remove it: build a scheduler-only doc.
    doc = {
        "model": {
            "name": "lstm",
            "optuna_search_space": {
                "scheduler": {
                    "type": "categorical",
                    "choices": ["cosine", "reduce_on_plateau"],
                }
            },
        }
    }
    path = tmp_path / "scheduler_only.yaml"
    path.write_text(OmegaConf.to_yaml(OmegaConf.create(doc)))
    with pytest.raises(ResultContractError):
        forecasting_search_space(str(path), "lstm", window_size=CAMPAIGN_WINDOW)


def test_single_remaining_scheduler_choice_drops_dimension(tmp_path: Path) -> None:
    config = _write_model_yaml(
        tmp_path,
        {
            "scheduler": {
                "type": "categorical",
                "choices": ["cosine", "reduce_on_plateau"],
            }
        },
    )
    space = forecasting_search_space(config, "lstm", window_size=CAMPAIGN_WINDOW)
    assert "scheduler" not in space
    assert set(space) == {"lr"}


# ── (f) sha256 is ordering-stable ─────────────────────────────────────────


def test_search_space_sha256_stable_across_ordering() -> None:
    space_a = _space("lstm")
    space_b = json.loads(json.dumps(space_a))  # deep copy
    reversed_space = dict(reversed(list(space_b.items())))
    assert search_space_sha256(space_a) == search_space_sha256(reversed_space)

    expected = hashlib.sha256(
        json.dumps(space_a, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert search_space_sha256(space_a) == expected

    mutated = dict(space_a)
    mutated["lr"] = {"type": "float", "low": 1e-4, "high": 1e-2, "log": True}
    assert search_space_sha256(mutated) != search_space_sha256(space_a)


# ── (g) every surviving scheduler choice survives the final refit ─────────


def _scheduler_choices() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = []
    for model_name in MODEL_CONFIGS:
        space = _space(model_name)
        scheduler = space.get("scheduler")
        if scheduler is None:
            continue
        for choice in scheduler["choices"]:
            cases.append((model_name, str(choice)))
    return cases


@pytest.mark.parametrize(
    ("model_name", "scheduler_choice"),
    _scheduler_choices(),
    ids=[f"{m}-{c}" for m, c in _scheduler_choices()],
)
def test_scheduler_choice_passes_fixed_epoch_metadata(
    model_name: str, scheduler_choice: str
) -> None:
    del model_name  # the choice set is already per-model sanitized
    cfg = OmegaConf.create({"training": {"scheduler": scheduler_choice}})
    trainer = Trainer(cfg, device="cpu")
    identity, policy = trainer.fixed_epoch_scheduler_metadata()
    assert isinstance(identity, str) and identity
    assert isinstance(policy, str) and policy


def test_fixed_epoch_metadata_still_rejects_plateau() -> None:
    # Guard: the check above is only meaningful if the trainer still raises.
    cfg = OmegaConf.create({"training": {"scheduler": "reduce_on_plateau"}})
    trainer = Trainer(cfg, device="cpu")
    with pytest.raises(FinalFitConfigurationError):
        trainer.fixed_epoch_scheduler_metadata()


# ── (h) the three flows emit the sanitized space in the payload ───────────


class _FakeForecastingDataset:
    """Minimal stand-in for the forecasting datasets used by the flows."""

    def __init__(self, *args, **kwargs) -> None:
        del args, kwargs
        self.input_window = CAMPAIGN_WINDOW
        self.horizon = 7
        self.gap = 0
        self._target_col_idx = 1
        # Two wells x 40 samples: enough for holdout + 3-fold expanding CV
        # under the causal_horizon gap of 7.
        self._samples = [(well, t) for well in range(2) for t in range(40)]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int):
        features = torch.zeros(self.input_window, 4, dtype=torch.float32)
        target = torch.zeros(self.horizon, dtype=torch.float32)
        return features, target, {}


def _stub_hpo_result(best_params: dict) -> dict:
    return {
        "invocation_id": "test-invocation",
        "n_trials": 1,
        "n_trials_total": 1,
        "n_trials_complete": 1,
        "n_trials_pruned": 0,
        "n_trials_failed": 0,
        "n_trials_running": 0,
        "n_trials_waiting": 0,
        "n_trials_existing_before_run": 0,
        "n_trials_started_this_run": 1,
        "n_trials_foreign_started_during_run": 0,
        "n_trials_complete_this_run": 1,
        "n_trials_pruned_this_run": 0,
        "n_trials_failed_this_run": 0,
        "n_trials_running_this_run": 0,
        "n_trials_waiting_this_run": 0,
        "best_trial": 0,
        "best_params": best_params,
        "best_value": 0.5,
        "trials": [],
    }


class _FakeExperimentRunner:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def run_nested(self, **kwargs) -> dict:
        del kwargs
        return {
            "test_metrics": {"mae": 1.0},
            "cv_aggregate": {"mae": {"mean": 1.0, "std": 0.0}},
            "n_cv_folds": 3,
        }


@pytest.mark.parametrize(
    ("flow_name", "dataset_attr", "model_name"),
    [
        ("run_ganymede_hpo", "GanymedeDataset", "lstm"),
        # ganymede deeponet kwargs carry a stale window_size=30 while the
        # dataset config uses input_window=90 — the flow must sanitize at
        # the config window, dropping the dead branch dimensions.
        ("run_ganymede_hpo", "GanymedeDataset", "deeponet"),
        ("run_spe_berg_hpo", "SPEBergDataset", "lstm"),
        ("run_volve_hpo", "VolveDataset", "lstm"),
    ],
)
def test_flow_emits_sanitized_search_space(
    monkeypatch: pytest.MonkeyPatch,
    flow_name: str,
    dataset_attr: str,
    model_name: str,
) -> None:
    import offshore_dl.training.experiment as experiment_mod
    import offshore_dl.training.optuna_utils as optuna_utils_mod

    captured: dict[str, object] = {}

    def fake_run_hpo(**kwargs):
        captured["search_space"] = kwargs["search_space"]
        return _stub_hpo_result({"lr": 0.001, "scheduler": "cosine"})

    monkeypatch.setattr(run_optuna_hpo, dataset_attr, _FakeForecastingDataset)
    monkeypatch.setattr(optuna_utils_mod, "run_hpo", fake_run_hpo)
    monkeypatch.setattr(experiment_mod, "ExperimentRunner", _FakeExperimentRunner)

    flow = getattr(run_optuna_hpo, flow_name)
    result = flow(model_name, "h7", 1, "cpu")

    expected_space = forecasting_search_space(
        MODEL_CONFIGS[model_name], model_name, window_size=CAMPAIGN_WINDOW
    )

    # The producer emitted the sanitized space, not a recomputation.
    assert captured["search_space"] == expected_space
    assert result["hpo"]["search_space"] == expected_space
    assert result["hpo"]["search_space_sha256"] == search_space_sha256(
        expected_space
    )
    scheduler = result["hpo"]["search_space"].get("scheduler")
    assert scheduler is None or "reduce_on_plateau" not in scheduler["choices"]
    if model_name == "deeponet":
        assert "branch_width" not in result["hpo"]["search_space"]
        assert "branch_type" not in result["hpo"]["search_space"]
