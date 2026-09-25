"""Opt-in local admission barrier: durable parameters precede expensive training."""
from __future__ import annotations

import json
import os
import socket

from omegaconf import DictConfig
from optuna import Trial


def admit_batch_trial(trial: object, cfg: DictConfig) -> None:
    path = os.environ.get("FHPO_BATCH_SOCKET")
    if not path:
        return
    if not isinstance(trial, Trial):
        raise TypeError("Batch admission requires an Optuna trial")
    gpu_uuid = os.environ["FHPO_BATCH_GPU_UUID"]
    trial.set_user_attr("batch_gpu_uuid", gpu_uuid)
    trial.set_user_attr("batch_params_admitted", True)
    if os.environ.get("FHPO_QUALIFY") == "1":
        cfg.training.max_epochs = 1
        trial.set_user_attr("qualification", {"max_epochs": 1, "trial_folds": 2})
    # before_trial persists through storage, while Trial's initial FrozenTrial
    # cache predates that hook. Read the stamped provenance from storage.
    stored = next(t for t in trial.study.get_trials() if t.number == trial.number)
    row = {"worker_index": int(os.environ["FHPO_BATCH_WORKER"]),
           "trial_number": trial.number,
           "seed": stored.user_attrs["sampler_provenance"]["seed"],
           "gpu_uuid": gpu_uuid, "params": trial.params,
           "invocation_id": trial.user_attrs["invocation_id"]}
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(900)
        connection.connect(path)
        connection.sendall(json.dumps(row).encode() + b"\n")
        with connection.makefile("rb") as stream:
            if stream.readline() != b"GO\n":
                raise RuntimeError("Batch admission not durably acknowledged")
