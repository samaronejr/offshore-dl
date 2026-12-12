"""SIF-side imputer integration (Python >=3.11); host-only tests live separately."""
from __future__ import annotations

import json
import multiprocessing
import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

from offshore_dl.training.forecasting_hpo_subset import ForecastingTrainPoolSubset
from offshore_dl.training.optuna_sampler import TrialNumberTPESampler
from offshore_dl.training.optuna_utils import create_study
from tests.test_forecasting_hpo_subset import _RecordingDataset


def count_worker(storage, barrier, runtime_path: Path, expected_executable: str, expected_root: Path):
    assert sys.executable == expected_executable
    paths = {}
    for name in ("offshore_dl", "offshore_dl.training.optuna_utils", "offshore_dl.training.optuna_sampler",
                 "offshore_dl.training.forecasting_hpo_subset", "tests.test_forecasting_hpo_subset"):
        location = sys.modules[name].__file__
        assert isinstance(location, str)
        resolved = Path(location).resolve()
        assert resolved.is_relative_to(expected_root), (name, str(resolved))
        paths[name] = str(resolved)
    _ = runtime_path.write_text(json.dumps({
        "executable": sys.executable, "pid": os.getpid(), "paths": paths,
        "start_method": multiprocessing.get_start_method(),
        "environment": {key: os.environ.get(key) for key in (
            "PATH", "PYTHON", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "CUDA_VISIBLE_DEVICES",
            "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
    }, sort_keys=True) + "\n")
    study = create_study(OmegaConf.create({"optuna": {"storage": storage, "pruner": "nop"}}), "counts",
                         sampler=TrialNumberTPESampler(seed=42))
    subset = ForecastingTrainPoolSubset(_RecordingDataset(), [10, 20, 30])
    subset.begin_hpo_invocation(study)
    trial = study.ask()
    subset.begin_hpo_trial(trial)
    trial.suggest_float("x", 0, 1)
    barrier.wait(timeout=60)
    for _ in range(3):
        subset.fit_input_imputer_for_samples([0, 1])
    barrier.wait(timeout=60)
    study.tell(trial, 1.0)


def test_concurrent_trial_evidence_has_no_lost_updates(tmp_path: Path):
    storage = f"sqlite:///{tmp_path / 'counts.db'}"
    study = create_study(OmegaConf.create({"optuna": {"storage": storage, "pruner": "nop"}}), "counts")
    subset = ForecastingTrainPoolSubset(_RecordingDataset(), [10, 20, 30])
    subset.begin_hpo_invocation(study)
    study.set_user_attr("batch_storage", True)
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(3)
    workers = [context.Process(target=count_worker, args=(
        storage, barrier, tmp_path / f"spawn-{index}-runtime.json", sys.executable,
        Path(__file__).resolve().parents[1],
    )) for index in range(3)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=90)
        assert [worker.exitcode for worker in workers] == [0, 0, 0]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
            worker.join(timeout=10)
    subset.begin_hpo_invocation(study)
    assert subset.imputer_fit_metadata()["imputer_fit_calls_cumulative"] == 9
    assert [t.user_attrs["imputer_fit_calls"] for t in study.trials] == [3, 3, 3]
    assert len({json.dumps(t.params, sort_keys=True) for t in study.trials}) == 3
