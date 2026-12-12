"""Dedicated case-d study; the protected repeatability fixture is unchanged.

Real OptunaObjective, ExperimentRunner, Trainer, five folds and 30 ask/tell
trials. Instrumentation delegates to real methods, recording restore and fold
entry rather than replacing the loop, reports, RNG, sampler or pruning.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import optuna
import torch
from omegaconf import OmegaConf

from offshore_dl.campaigns.pin_conventions import digest_of_text
from offshore_dl.evaluation.cv import StratifiedGroupKFoldSKLearn
from offshore_dl.training import stage1_rng_state
from offshore_dl.training import stage1_segments as segments
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.stage1_checkpoints import CheckpointIdentity, read_latest
from offshore_dl.training.stage1_claim_contract import Stage1StudyContract
from offshore_dl.training.stage1_trial_accounting import (
    Stage1ClaimRun,
    run_segmented_stage1_optimization,
)
from offshore_dl.utils.reproducibility import set_global_seed
from tests.stage1_fixture.fixture import (
    ACTIVE_TRIAL,
    SEARCH_SPACE,
    RunnerDataset,
    TinyClassificationDataset,
    TinyModel,
    TrialContextObjective,
    make_cfg,
)
from tests.stage1_fixture.run_fixture import canonical_json, ordered_trials


class LaterPruneModel(TinyModel):
    """Finite validation-loss offsets create a native later-fold prune.

    Startup trials have losses above 1200 for folds 0-1, then ordinary losses.
    Trial 5 stays near 1067: better at its first two reports, worse than the
    startup median (~800) at fold 2. No reports or pruning decisions are mocked.
    The real objective persists observed_fold_count before each next model is
    constructed, so fold identity also survives a restored active trial.
    """

    def loss_from_outputs(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Trainer's classification-validation route consumes this public seam,
        # not validation_step. Training still uses the unmodified CE loss.
        loss = super().loss_from_outputs(outputs, targets)
        trial = ACTIVE_TRIAL.get()
        fold = trial.user_attrs.get('observed_fold_count') or 0
        penalty = 1000.0 if trial.number == 5 else (1200.0 if fold < 2 else 0.0)
        return loss + penalty


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stop', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / 'campaign').mkdir(exist_ok=True)
    # Normal process initialization only. A resumed segment restores all streams
    # after study/trial reconstruction; never seed inside a trial or fold.
    set_global_seed(42, strict=True)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    db = root / 'study.db'
    cfg = make_cfg(f'sqlite:///{db}')
    config_sha = digest_of_text(OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True))
    identity = CheckpointIdentity('later-prune', 'later-prune', config_sha,
        digest_of_text(canonical_json(SEARCH_SPACE).decode()), 'later-prune',
        optuna.__version__, str(torch.__version__), platform.python_version(), 0)
    request = segments.SegmentRequest(root / 'campaign', f'process-{os.getpid()}',
        'local', time.monotonic() + 3600, max_segments=100,
        stop_event=threading.Event(), identity=identity, reserve_seconds=0,
        first_unit_reserve_seconds=0)
    contract = Stage1StudyContract.create('later-prune', config_sha)
    toy = TinyClassificationDataset()
    objective = TrialContextObjective(model_class=LaterPruneModel,
        dataset=RunnerDataset(toy),
        cv_strategy=StratifiedGroupKFoldSKLearn(5, toy.labels, toy.groups, seed=42),
        base_cfg=cfg, model_kwargs={'task': 'classification', 'n_vars': 4, 'n_classes': 3},
        primary_metric='val_loss', search_space=SEARCH_SPACE)
    loaded = read_latest(request.campaign_root, identity)
    reconstructed_trials: list[int] = []
    folds: list[list[int]] = []
    asks: list[int] = []
    receipt: dict[str, object] = {
        'pid': os.getpid(), 'restored_sequence': None if loaded is None else loaded.cursor.sequence,
        'reconstructed_trials': reconstructed_trials, 'folds': folds, 'asks': asks,
    }

    def checkpoint(step, trial_number):
        if step == 'asked':
            asks.append(trial_number)
        if step == 'checkpoint_published' and args.stop:
            latest = read_latest(request.campaign_root, identity)
            assert latest is not None
            if (latest.cursor.kind.value == 'FOLD_DONE'
                    and latest.cursor.trial_number == 5 and latest.cursor.next_fold == 2):
                request.stop_event.set()

    original_fold = ExperimentRunner._run_fold
    def fold(runner, fold_idx, *positional, **kwargs):
        trial = ACTIVE_TRIAL.get()
        folds.append([trial.number, fold_idx])
        return original_fold(runner, fold_idx, *positional, **kwargs)

    original_reconstruct = segments.reconstruct_running_trial
    def reconstruct(study, trial_id):
        trial = original_reconstruct(study, trial_id)
        reconstructed_trials.append(trial.number)
        return trial

    with ExitStack() as stack:
        stack.enter_context(patch.object(segments, '_after_step', checkpoint))
        stack.enter_context(patch.object(ExperimentRunner, '_run_fold', fold))
        stack.enter_context(patch.object(segments, 'reconstruct_running_trial', reconstruct))
        database = stack.enter_context(patch.object(segments, 'restore_working_db', wraps=segments.restore_working_db))
        sampler = stack.enter_context(patch.object(stage1_rng_state, 'unpickle_sampler',
                                                   wraps=stage1_rng_state.unpickle_sampler))
        rng = stack.enter_context(patch.object(segments, 'restore_rng_state', wraps=segments.restore_rng_state))
        result = run_segmented_stage1_optimization(None, objective,
            Stage1ClaimRun(db, 30, False, contract), request)
        receipt.update(database_restores=database.call_count, sampler_restores=sampler.call_count,
                       rng_restores=rng.call_count)
    receipt.update(outcome=result.outcome.value, cursor=result.cursor.to_json(),
                   trials=ordered_trials(result.study))
    (root / 'receipt.json').write_bytes(canonical_json(receipt))
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
