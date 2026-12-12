"""Sampler and global RNG snapshots for quiescent Stage-1 boundaries.

Pickles must come from the campaign's authenticated checkpoint store. The caller
replaces the working database before opening it, then restores RNG state after
constructing the study/trial and immediately before stochastic work.
"""

from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import optuna
import torch
from numpy.typing import NDArray
from optuna.samplers import BaseSampler, TPESampler
from optuna.study import Study
from optuna.trial import Trial, TrialState

from offshore_dl.training.stage1_claim_contract import (
    STAGE1_OPTUNA_VERSION,
    Stage1ClaimError,
)


class _RngState(TypedDict):
    python: tuple[int, tuple[int, ...], float | None]
    numpy: tuple[str, NDArray[np.uint32], int, int, float]
    torch_cpu: torch.Tensor
    torch_cuda: list[torch.Tensor]
    cuda_device_count: int


def capture_rng_state() -> bytes:
    """Capture Python, NumPy, Torch CPU and every available CUDA generator."""
    return pickle.dumps({
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "cuda_device_count": torch.cuda.device_count(),
    })


def restore_rng_state(blob: bytes) -> None:
    """Restore all streams without reseeding; reject incompatible devices first."""
    try:
        state = cast(_RngState, pickle.loads(blob))
        if state["cuda_device_count"] != torch.cuda.device_count():
            raise Stage1ClaimError("rng_device_mismatch", "CUDA device count differs")
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch_cpu"])
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    except Stage1ClaimError:
        raise
    except Exception as error:
        raise Stage1ClaimError("rng_state", "invalid RNG snapshot") from error


def _require_sampler_version() -> None:
    if optuna.__version__ != STAGE1_OPTUNA_VERSION:
        raise Stage1ClaimError(
            "sampler_state", f"expected Optuna {STAGE1_OPTUNA_VERSION}, got {optuna.__version__}",
        )


def pickle_sampler(sampler: BaseSampler) -> bytes:
    """Serialize the live TPE sampler, including both of its RNG streams."""
    _require_sampler_version()
    if not isinstance(sampler, TPESampler):
        raise Stage1ClaimError("sampler_state", "expected TPESampler")
    try:
        return pickle.dumps(sampler)
    except Exception as error:
        raise Stage1ClaimError("sampler_state", "cannot serialize sampler") from error


def unpickle_sampler(blob: bytes) -> BaseSampler:
    """Load a trusted TPE snapshot only under the pinned Optuna version."""
    _require_sampler_version()
    try:
        sampler = cast(object, pickle.loads(blob))
    except Exception as error:
        raise Stage1ClaimError("sampler_state", "invalid sampler snapshot") from error
    if not isinstance(sampler, TPESampler):
        raise Stage1ClaimError("sampler_state", "expected TPESampler")
    return sampler


def open_study_from_snapshot(
    db_path: str | Path, study_name: str, sampler_blob: bytes,
) -> Study:
    """Open an already-restored database with its sampler and a stateless pruner."""
    return optuna.load_study(
        study_name=study_name,
        storage=f"sqlite:///{db_path}",
        sampler=unpickle_sampler(sampler_blob),
        pruner=optuna.pruners.MedianPruner(),
    )


def reconstruct_running_trial(study: Study, trial_id: int) -> Trial:
    """Reattach to an owned RUNNING row without allocating another trial."""
    for frozen in study.get_trials():
        # FrozenTrial._trial_id is the sole permitted private read: it is the id
        # Trial.__init__ publicly accepts, unlike the study-local trial number.
        if frozen._trial_id == trial_id:
            if frozen.state != TrialState.RUNNING:
                raise Stage1ClaimError("transient_trial", "trial is not RUNNING")
            return Trial(study, trial_id)
    raise Stage1ClaimError("foreign_trial", "trial does not belong to study")
