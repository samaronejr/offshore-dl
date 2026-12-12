"""ConvTran suggestions must reach their real model or training consumer."""
from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path

import numpy as np
import optuna
import pytest
import torch
from omegaconf import OmegaConf

from offshore_dl.models.convtran import ConvTranModel
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.optuna_objective import OptunaObjective
from offshore_dl.training.trainer import Trainer
from scripts import run_optuna_hpo as driver
from tests.subprocess_isolation import isolated_in_subprocess

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/models/convtran.yaml"
ROUTES = {
    "d_model": "architecture",
    "n_heads": "architecture",
    "n_layers": "architecture",
    "dropout": "architecture",
    "dim_feedforward": "architecture",
    "lr": "optimizer",
    "batch_size": "training",
}
EXPECTED_SPACE = {
    "d_model": {"type": "categorical", "choices": [32, 64, 128]},
    "n_heads": {"type": "categorical", "choices": [4, 8]},
    "n_layers": {"type": "int", "low": 2, "high": 4},
    "dropout": {"type": "float", "low": 0.05, "high": 0.3},
    "dim_feedforward": {"type": "categorical", "choices": [128, 256, 512]},
    "lr": {"type": "float", "low": 1e-5, "high": 5e-3, "log": True},
    "batch_size": {"type": "categorical", "choices": [32, 64, 128]},
}


class _ProbeComplete(Exception):
    """Stop at the training boundary, after real model and loader construction."""


class _FeatureDataset:
    def __len__(self):
        return 256

    def __getitem__(self, index):
        return (
            torch.arange(14 * 27, dtype=torch.float32).reshape(14, 27) + index,
            torch.tensor(index % 10),
            {"instance_id": str(index)},
        )


class _OneFold:
    def get_splits(self, n_samples):
        assert n_samples == 256
        return [(np.arange(128), np.arange(128, 256))]


def test_search_space_and_non_hpo_defaults():
    assert driver.model_search_space(str(CONFIG)) == EXPECTED_SPACE
    cfg = OmegaConf.load(CONFIG).model
    assert dict(cfg.architecture) == {
        "d_model": 64, "n_heads": 8, "n_layers": 3,
        "dropout": 0.1, "dim_feedforward": 256,
    }
    assert cfg.training.lr == 1e-4
    assert cfg.training.batch_size == 128


def test_every_head_choice_divides_every_model_width():
    space = driver.model_search_space(str(CONFIG))
    width_spec, head_spec = space["d_model"], space["n_heads"]
    assert isinstance(width_spec, dict) and isinstance(head_spec, dict)
    widths, head_counts = width_spec["choices"], head_spec["choices"]
    assert isinstance(widths, list) and isinstance(head_counts, list)
    for width in widths:
        assert isinstance(width, int)
        for heads in head_counts:
            assert isinstance(heads, int)
            assert width % heads == 0


# Real model construction + trainer entry initializes torch CUDA/autograd
# state; keep it out of the pytest process so forked children (m4 smoke) stay
# clean. See tests/subprocess_isolation.py.
@isolated_in_subprocess
@pytest.mark.parametrize("end", ["low", "high"])
def test_each_sampled_parameter_reaches_its_real_consumer(monkeypatch, end):
    # Read the YAML directly: the reachability proof must not rely on the
    # driver's unknown-key validation to detect a dead search dimension.
    space = OmegaConf.to_container(OmegaConf.load(CONFIG).model.optuna_search_space)
    assert isinstance(space, dict)
    assert set(space) == set(ROUTES), "unclassified search parameter"
    signature = inspect.signature(ConvTranModel.__init__).parameters
    for key, route in ROUTES.items():
        actual = (
            "optimizer" if key in OptunaObjective.OPTIMIZER_PARAMS else
            "training" if key in OptunaObjective.TRAINING_PARAMS else "architecture"
        )
        assert actual == route, f"wrong routing class for {key}"
        if route != "training":
            assert key in signature, f"{key} is not an explicit constructor parameter"
        else:
            assert key not in signature
    sampled: dict[str, int | float] = {}
    for key, spec in space.items():
        assert isinstance(key, str) and isinstance(spec, dict)
        value = (
            spec["choices"][0 if end == "low" else -1]
            if spec["type"] == "categorical" else spec[end]
        )
        assert isinstance(value, (int, float))
        sampled[key] = value
    entry = driver._get_3w_models()["convtran"]
    assert entry["class"] is ConvTranModel
    assert Path(entry["config"]).resolve() == CONFIG
    cfg = driver._load_3w_trial_config(
        ("configs/base.yaml", "configs/data/3w.yaml", entry["config"]),
        "cpu", governed=False,
    )
    captured = {}
    original_init = ExperimentRunner.__init__

    def capture_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        captured["runner"] = self

    def inspect_consumers(self, model, train_loader, val_loader, **kwargs):
        runner = captured["runner"]
        readback = {
            "d_model": model.input_projection.out_channels,
            "n_heads": model.encoder_layers[0].attn.n_heads,
            "n_layers": len(model.encoder_layers),
            "dropout": model.input_dropout.p,
            "dim_feedforward": model.encoder_layers[0].ffn[0].out_features,
            "lr": model.lr,
        }
        for key, route in ROUTES.items():
            if route in {"architecture", "optimizer"}:
                assert runner.model_kwargs[key] == sampled[key]
                assert readback[key] == sampled[key]
            if route == "optimizer":
                assert runner.cfg.training[key] == sampled[key]
                assert runner.cfg.model.training[key] == sampled[key]
            if route == "training":
                assert key not in runner.model_kwargs
                assert runner.cfg.training[key] == sampled[key]
                assert train_loader.batch_size == sampled[key]
                assert val_loader.batch_size == sampled[key]
                assert next(iter(train_loader))[0].shape[0] == sampled[key]
                assert next(iter(val_loader))[0].shape[0] == sampled[key]
        captured["consumers_checked"] = True
        raise _ProbeComplete

    monkeypatch.setattr(ExperimentRunner, "__init__", capture_init)
    monkeypatch.setattr(Trainer, "fit", inspect_consumers)
    objective = OptunaObjective(
        model_class=entry["class"], dataset=_FeatureDataset(), cv_strategy=_OneFold(),
        base_cfg=cfg, model_kwargs=entry["kwargs"], search_space=space,
    )
    with pytest.raises(_ProbeComplete):
        objective(optuna.trial.FixedTrial(sampled))
    assert captured["consumers_checked"]


@pytest.mark.parametrize("key", ["branch_width", "typo_parameter"])
def test_unknown_search_parameter_is_rejected(tmp_path, key):
    cfg = OmegaConf.load(CONFIG)
    OmegaConf.update(cfg, f"model.optuna_search_space.{key}",
                     {"type": "categorical", "choices": [64]}, merge=True)
    scratch = tmp_path / "convtran.yaml"
    OmegaConf.save(cfg, scratch)
    with pytest.raises(ValueError, match=key):
        driver.model_search_space(str(scratch))


def test_existing_model_spaces_and_convtran_defaults_are_unchanged():
    # Compare machine-consumed config against main's pre-consolidation baseline
    # (byte-identical configs/models/ tree to the original task start commit).
    baseline = "3d2cee59ae8a06e1f4630c8508cd36174d55f03e"
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", baseline, "configs/models"],
        cwd=ROOT, text=True,
    ).splitlines()
    for relative in paths:
        before = subprocess.check_output(["git", "show", f"{baseline}:{relative}"], cwd=ROOT)
        after = (ROOT / relative).read_bytes()
        if relative == "configs/models/convtran.yaml":
            cfg = OmegaConf.load(CONFIG)
            del cfg.model.optuna_search_space
            assert OmegaConf.to_container(cfg, resolve=True) == OmegaConf.to_container(
                OmegaConf.create(before.decode()), resolve=True,
            )
        else:
            assert after == before, relative
            before_space = OmegaConf.select(OmegaConf.create(before.decode()), "model.optuna_search_space")
            after_space = OmegaConf.select(OmegaConf.create(after.decode()), "model.optuna_search_space")
            if before_space is not None:
                assert json.dumps(OmegaConf.to_container(before_space, resolve=True), sort_keys=True) == json.dumps(
                    OmegaConf.to_container(after_space, resolve=True), sort_keys=True,
                )
    changed = subprocess.check_output(
        ["git", "diff", baseline, "--name-only", "--", "configs/models/"], cwd=ROOT, text=True,
    ).splitlines()
    assert changed == ["configs/models/convtran.yaml"]
