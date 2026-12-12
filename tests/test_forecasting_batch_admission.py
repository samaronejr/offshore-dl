from __future__ import annotations

import json
import os
import socket
from io import BytesIO
from pathlib import Path
from typing import NoReturn, Self

import optuna
import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.models.dummy import DummyModel
from offshore_dl.training import experiment, hpo_batch_admission
from offshore_dl.training.forecasting_hpo_subset import ForecastingTrainPoolSubset
from offshore_dl.training.optuna_objective import OptunaObjective
from offshore_dl.training.optuna_sampler import TrialNumberTPESampler
from offshore_dl.training.optuna_utils import create_study
from tests.test_forecasting_hpo_subset import _RecordingDataset


class _Connection:
    def __init__(self, reply: bytes) -> None:
        self.reply = reply
        self.sent = b""
        self.timeout: float | None = None
        self.path: str | None = None
        self.closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.closed = True

    def settimeout(self, timeout: float) -> None:
        self.timeout = timeout

    def connect(self, path: str) -> None:
        self.path = path

    def sendall(self, content: bytes) -> None:
        self.sent = content

    def makefile(self, mode: str) -> BytesIO:
        assert mode == "rb"
        return BytesIO(self.reply)


def _batch_socket(monkeypatch: pytest.MonkeyPatch, reply: bytes) -> _Connection:
    connection = _Connection(reply)

    def connect(family: int) -> _Connection:
        assert family == socket.AF_UNIX
        return connection

    monkeypatch.setattr(hpo_batch_admission.socket, "socket", connect)
    monkeypatch.setenv("FHPO_BATCH_SOCKET", "/synthetic/admission.sock")
    monkeypatch.setenv("FHPO_BATCH_GPU_UUID", "GPU-synthetic")
    monkeypatch.setenv("FHPO_BATCH_WORKER", "0")
    return connection


def _trial() -> optuna.Trial:
    study = optuna.create_study(sampler=TrialNumberTPESampler(seed=42))
    trial = study.ask()
    trial.set_user_attr("invocation_id", "synthetic-invocation")
    return trial


def _objective(dataset: object, cfg: DictConfig) -> OptunaObjective:
    return OptunaObjective(
        model_class=DummyModel, dataset=dataset, cv_strategy=(), base_cfg=cfg,
        model_kwargs={}, primary_metric="mae",
        search_space={"lr": {"type": "float", "low": 0.01, "high": 0.1}},
    )


class _RunnerReached(RuntimeError):
    pass


def test_no_socket_does_not_require_trial_or_mutate_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FHPO_BATCH_SOCKET", raising=False)
    monkeypatch.setenv("FHPO_QUALIFY", "1")
    cfg = OmegaConf.create({"training": {"max_epochs": 50}})
    hpo_batch_admission.admit_batch_trial(object(), cfg)
    assert cfg.training.max_epochs == 50


def test_batch_requires_real_optuna_trial(monkeypatch: pytest.MonkeyPatch) -> None:
    connection = _batch_socket(monkeypatch, b"GO\n")
    with pytest.raises(TypeError, match="^Batch admission requires an Optuna trial$"):
        hpo_batch_admission.admit_batch_trial(object(), OmegaConf.create({}))
    assert connection.path is None


@pytest.mark.parametrize("reply", [b"GO\n", b"NO\n", b"", b"GO"])
def test_admission_reads_persisted_seed_and_requires_exact_ack(
    monkeypatch: pytest.MonkeyPatch, reply: bytes,
) -> None:
    connection = _batch_socket(monkeypatch, reply)
    monkeypatch.setenv("FHPO_QUALIFY", "0")
    trial = _trial()
    _ = trial.suggest_float("x", 0, 1)
    cfg = OmegaConf.create({"training": {"max_epochs": 50}})
    if reply == b"GO\n":
        hpo_batch_admission.admit_batch_trial(trial, cfg)
    else:
        with pytest.raises(RuntimeError, match="^Batch admission not durably acknowledged$"):
            hpo_batch_admission.admit_batch_trial(trial, cfg)
    assert json.loads(connection.sent) == {
        "worker_index": 0, "trial_number": trial.number, "seed": 42,
        "gpu_uuid": "GPU-synthetic", "params": trial.params,
        "invocation_id": "synthetic-invocation",
    }
    assert connection.path == "/synthetic/admission.sock"
    assert connection.timeout == 900
    assert connection.closed
    assert cfg.training.max_epochs == 50
    assert trial.user_attrs["batch_params_admitted"] is True
    assert "qualification" not in trial.user_attrs


@pytest.mark.parametrize("reply", [b"GO\n", b"NO\n"])
def test_objective_owns_fit_and_admits_before_runner_on_copied_config(
    monkeypatch: pytest.MonkeyPatch, reply: bytes,
) -> None:
    connection = _batch_socket(monkeypatch, reply)
    monkeypatch.setenv("FHPO_QUALIFY", "1")
    trial = _trial()
    source = _RecordingDataset()
    subset = ForecastingTrainPoolSubset(source, [10, 20, 30])
    subset.begin_hpo_invocation(trial.study)
    cfg = OmegaConf.create({"training": {"max_epochs": 50}})

    def runner(*, cfg: DictConfig, **_kwargs: object) -> NoReturn:
        assert connection.closed
        assert json.loads(connection.sent)["params"] == trial.params
        assert "lr" in trial.params
        assert cfg.training.max_epochs == 1
        subset.fit_input_imputer_for_samples([0])
        raise _RunnerReached

    monkeypatch.setattr(experiment, "ExperimentRunner", runner)
    if reply == b"GO\n":
        with pytest.raises(_RunnerReached):
            _ = _objective(subset, cfg)(trial)
        assert source.fit_scopes == [[10]]
        assert trial.user_attrs["imputer_fit_calls"] == 1
    else:
        with pytest.raises(RuntimeError, match="Batch admission not durably acknowledged"):
            _ = _objective(subset, cfg)(trial)
        assert source.fit_scopes == []
        assert "imputer_fit_calls" not in trial.user_attrs
    assert cfg.training.max_epochs == 50
    assert trial.user_attrs["qualification"] == {"max_epochs": 1, "trial_folds": 2}


def test_classification_objective_ignores_leaked_batch_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = _batch_socket(monkeypatch, b"NO\n")
    monkeypatch.setenv("FHPO_QUALIFY", "1")
    cfg = OmegaConf.create({"training": {"max_epochs": 50}})
    trial = _trial()

    def runner(*, cfg: DictConfig, **_kwargs: object) -> NoReturn:
        assert cfg.training.max_epochs == 50
        raise _RunnerReached

    monkeypatch.setattr(experiment, "ExperimentRunner", runner)
    with pytest.raises(_RunnerReached):
        _ = _objective((), cfg)(trial)
    assert connection.path is None
    assert "batch_params_admitted" not in trial.user_attrs
    assert "qualification" not in trial.user_attrs


@pytest.mark.parametrize("batch", [False, True])
def test_unwritable_sqlite_falls_back_only_outside_batch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, batch: bool,
) -> None:
    monkeypatch.delenv("FHPO_BATCH_WORKER", raising=False)
    if batch:
        monkeypatch.setenv("FHPO_BATCH_WORKER", "0")
    monkeypatch.setattr(os, "access", lambda _path, _mode: False)
    cfg = OmegaConf.create({"optuna": {
        "storage": f"sqlite:///{tmp_path / 'readonly.db'}", "pruner": "nop",
    }})
    if batch:
        with pytest.raises(OSError, match="Batch SQLite directory is not writable:"):
            _ = create_study(cfg, "readonly")
    else:
        study = create_study(cfg, "readonly")
        assert type(study.sampler) is optuna.samplers.TPESampler
        assert "sampler_provenance" not in study.user_attrs
    assert not (tmp_path / "readonly.db").exists()


@pytest.mark.parametrize("batch", [False, True])
def test_sqlite_timeout_is_batch_only_and_preserves_supplied_sampler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, batch: bool,
) -> None:
    monkeypatch.delenv("FHPO_BATCH_WORKER", raising=False)
    if batch:
        monkeypatch.setenv("FHPO_BATCH_WORKER", "0")
    captured: list[dict[str, dict[str, int]] | None] = []
    class ObservedStorage(optuna.storages.RDBStorage):
        def __init__(
            self, url: str, *, engine_kwargs: dict[str, dict[str, int]] | None = None,
        ) -> None:
            captured.append(engine_kwargs)
            super().__init__(url, engine_kwargs=engine_kwargs)

    monkeypatch.setattr(optuna.storages, "RDBStorage", ObservedStorage)
    cfg = OmegaConf.create({"optuna": {
        "storage": f"sqlite:///{tmp_path / 'timeout.db'}", "pruner": "nop",
    }})
    sampler = optuna.samplers.TPESampler(seed=17)
    study = create_study(cfg, "timeout", sampler=sampler)
    assert study.sampler is sampler
    assert "sampler_provenance" not in study.user_attrs
    assert captured == ([{"connect_args": {"timeout": 60}}] if batch else [None])
