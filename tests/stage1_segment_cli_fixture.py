"""Tiny real training through the production CLI, driver and publication.

Only dataset/model/config inputs are substituted. No optimizer, driver,
checkpoint, signal, receipt or publication behavior is mocked.
"""
from __future__ import annotations

import sys
from contextlib import ExitStack
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from offshore_dl.training import optuna_objective
from offshore_dl.training.experiment import ExperimentRunner
from scripts import run_optuna_hpo as cli
from tests.stage1_fixture.fixture import (
    SEARCH_SPACE,
    RunnerDataset,
    TinyClassificationDataset,
    TinyModel,
    TrialContextObjective,
    make_cfg,
)


class CliDataset(RunnerDataset):
    n_vars = 4
    window_size = 16


class CliModel(TinyModel):
    def __init__(self, *, window_size=16, n_classes=3, **kwargs):
        super().__init__(n_classes=n_classes, **kwargs)


def run(args) -> int:
    torch.set_num_threads(1)
    root = args.campaign_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / 'fixture.yaml'
    if not config_path.exists():
        cfg = make_cfg()
        # Final config merges base.yaml, whose default is a network MLflow
        # server. Keep the real logger, but bind its storage to this QA root.
        OmegaConf.update(cfg, 'mlflow.tracking_uri', (root / 'mlruns').as_uri())
        OmegaConf.update(cfg, 'training.num_workers', 0)
        OmegaConf.save(cfg, config_path)
    dataset = CliDataset(TinyClassificationDataset())
    argv = ['run_optuna_hpo.py', '--dataset', '3w', '--models', 'lstm',
            '--stage1-segmented', '--campaign-root', str(root),
            '--campaign-id', 'stage1-cpu-fixture', '--device', 'cpu', '--final-eval',
            '--output-dir', str(root / 'results'), '--no-summary',
            '--max-segments', str(args.max_segments),
            '--segment-walltime-seconds', str(args.segment_walltime_seconds),
            '--segment-reserve-seconds', '0', '--first-unit-reserve-seconds', '0',
            '--checkpoint-boundary', args.checkpoint_boundary]
    if args.segment_id:
        argv += ['--segment-id', args.segment_id]
    request = None
    original_lifecycle = cli.run_segment_cli_lifecycle
    original_fold = ExperimentRunner._run_fold
    first = True

    def lifecycle(value, action, *, started):
        nonlocal request
        request = value
        return original_lifecycle(value, action, started=started)

    def fold(self, *a, **kw):
        nonlocal first
        if first:
            first = False
            print('STAGE1_SEGMENT_FOLD_START', flush=True)
            if args.signal_barrier:
                assert request is not None
                if not request.stop_event.wait(timeout=30):
                    raise TimeoutError('SIGUSR1/SIGTERM not received at fold barrier')
        return original_fold(self, *a, **kw)

    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, 'argv', argv))
        stack.enter_context(patch.object(cli, 'REQUIRED_MEMBER_NAMES', ()))
        stack.enter_context(patch.object(cli, '_get_3w_models', lambda: {
            'lstm': {'class': CliModel, 'config': str(config_path),
                     'kwargs': {'task': 'classification', 'n_vars': 4, 'n_classes': 3}}}))
        stack.enter_context(patch.object(cli, '_load_3w_trial_config', lambda *a, **kw: make_cfg()))
        stack.enter_context(patch.object(cli, 'model_search_space', lambda path: SEARCH_SPACE))
        stack.enter_context(patch.object(cli, '_load_3w_feature_dataset_for_hpo', lambda: dataset))
        stack.enter_context(patch.object(optuna_objective, 'OptunaObjective', TrialContextObjective))
        stack.enter_context(patch.object(cli, 'run_segment_cli_lifecycle', lifecycle))
        stack.enter_context(patch.object(ExperimentRunner, '_run_fold', fold))
        try:
            cli.main()
        except SystemExit as error:
            code = int(error.code or 0)
        else:
            code = 0
    for receipt in sorted((root / 'receipts').glob('*.json')):
        print('RECEIPT ' + receipt.name + ' ' + receipt.read_text(), flush=True)
    if (root / 'STATE.json').exists():
        print('STATE ' + (root / 'STATE.json').read_text(), flush=True)
    return code
