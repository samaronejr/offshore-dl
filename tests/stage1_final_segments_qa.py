"""Real processes, checkpoint store, HPO training, final training and publication."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol, cast
from unittest.mock import patch

import numpy as np
import optuna
import torch
from omegaconf import OmegaConf
from torch.utils.data import Subset

from offshore_dl.campaigns.pin_conventions import digest_of_text
from offshore_dl.evaluation.cv import HoldoutSplitter, StratifiedGroupKFoldSKLearn
from offshore_dl.training import stage1_segments as segments
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.optuna_trial_metrics import trial_metric_summaries
from offshore_dl.training.stage1_checkpoints import CheckpointIdentity, read_latest
from offshore_dl.training.stage1_claim_contract import Stage1StudyContract
from offshore_dl.training.stage1_trial_accounting import (
    Stage1ClaimRun,
    stage1_writer_lease,
)
from offshore_dl.training.trainer import Trainer
from tests.stage1_final_resume_support import final_input, seed
from tests.stage1_fixture.fixture import (
    SEARCH_SPACE,
    RunnerDataset,
    TinyClassificationDataset,
    TinyModel,
    TrialContextObjective,
    make_cfg,
)
from tests.stage1_fixture.run_fixture import canonical_json, ordered_trials


class Arguments(Protocol):
    root: Path
    stop: str | None
    crash: str | None
    deadline_at: str | None
    raise_at: str | None
    refuse_fit: bool
    compare: Path | None
    object_array_field: str | None
    repair_flow: bool
    repaired_source: bool
    legacy_id_serializer: bool


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stop')
    parser.add_argument('--crash')
    parser.add_argument('--deadline-at')
    parser.add_argument('--raise-at')
    parser.add_argument('--refuse-fit', action='store_true')
    parser.add_argument('--compare', type=Path)
    parser.add_argument('--object-array-field', choices=['test_instance_ids', 'test_probabilities'])
    parser.add_argument('--repair-flow', action='store_true')
    parser.add_argument('--repaired-source', action='store_true')
    parser.add_argument('--legacy-id-serializer', action='store_true')
    args = cast(Arguments, cast(object, parser.parse_args()))
    seed()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    db = root / 'study.db'
    cfg = make_cfg(f'sqlite:///{db}')
    dataset = RunnerDataset(TinyClassificationDataset())
    labels = np.asarray([dataset[i][1] for i in range(len(dataset))])
    groups = np.asarray([dataset[i][2]['instance_id'] for i in range(len(dataset))])
    train, _ = HoldoutSplitter(test_ratio=.2, mode='stratified_group', labels=labels,
                              groups=groups, seed=42).split(len(dataset))
    objective = TrialContextObjective(
        model_class=TinyModel, dataset=Subset(dataset, train.tolist()),
        cv_strategy=StratifiedGroupKFoldSKLearn(5, labels[train], groups[train], seed=42),
        base_cfg=cfg, model_kwargs={'task': 'classification', 'n_vars': 4, 'n_classes': 3},
        primary_metric='f1_macro', search_space=SEARCH_SPACE,
    )
    digest = digest_of_text(OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True))
    identity = CheckpointIdentity('fixture', 'fixture', digest, 'search', 'final-segments',
                                  optuna.__version__, str(torch.__version__), platform.python_version(), 0)
    if args.repair_flow:
        identity = replace(identity,
            source_commit=('c' if args.repaired_source else 'a') * 40,
            source_tree=('d' if args.repaired_source else 'b') * 40,
            search_space_sha256=digest_of_text(json.dumps(SEARCH_SPACE, sort_keys=True)))
    request = segments.SegmentRequest(root, str(os.getpid()), 'local', time.monotonic()+3600,
        max_segments=100, stop_event=threading.Event(), identity=identity,
        reserve_seconds=0, first_unit_reserve_seconds=0)
    contract = Stage1StudyContract.create('final-segments', digest)
    inp = final_input(root)
    seen: list[str] = []
    clock = time.monotonic

    def step(name: str, trial_number: int | None):
        if name != 'checkpoint_published':
            return
        loaded = read_latest(root, identity)
        assert loaded is not None
        cursor = loaded.cursor
        boundary = cursor.kind.value
        if boundary == 'FINAL_CV_FOLD_DONE':
            boundary += ':' + str(cursor.final_next_fold)
        seen.append(boundary)
        print('BOUNDARY ' + boundary, flush=True)
        if args.stop == boundary:
            request.stop_event.set()
        if args.crash == boundary:
            os._exit(86)
        if args.deadline_at == boundary:
            _ = faults.enter_context(patch.object(segments, 'time', SimpleNamespace(monotonic=lambda: clock() + 3601)))
        if args.raise_at == boundary:
            raise RuntimeError('injected_final_failure')

    original_fit = Trainer.fit_fixed_epochs
    original_cv_fit = Trainer.fit
    original_nested = ExperimentRunner.run_nested
    def nested_with_object_array(*a, **kw):
        result = original_nested(*a, **kw)
        field = args.object_array_field
        if field is not None:
            result[field] = result[field].astype(object)
        return result
    fit_calls = []
    def fit(*a, **kw):
        if args.refuse_fit:
            raise AssertionError('REFIT FORBIDDEN')
        fit_calls.append(kw['epoch_budget'])
        return original_fit(*a, **kw)
    def cv_fit(*a, **kw):
        if args.refuse_fit:
            raise AssertionError('CV/HPO FIT FORBIDDEN')
        return original_cv_fit(*a, **kw)

    assert inp.publication is not None
    original_writer = inp.publication.json_writer
    def writer(*a, **kw):
        original_writer(*a, **kw)
        if args.crash == 'RESULT_WRITTEN':
            os._exit(86)
    inp = replace(inp, publication=replace(inp.publication, json_writer=writer))
    if args.repair_flow:
        from offshore_dl.finalization_repair import load_finalization_repair
        from offshore_dl.training.stage1_segment_lineage import build_segment_lineage
        authorized = load_finalization_repair(root, 'fixture-campaign') if args.repaired_source else None
        assert inp.publication is not None
        inp = replace(inp, publication=replace(inp.publication,
            campaign_id='fixture-campaign',
            segmentation=lambda: build_segment_lineage(root, 'fixture-campaign'),
            finalization_repair=None if authorized is None else authorized.provenance))
    def final_inputs(hpo: segments.SegmentResult):
        assert inp.evaluation is not None
        # The fixture's final dataset deliberately has stochastic evaluation.
        # Keep real trial evidence; invocation lineage belongs to Task 11.
        return replace(inp, evaluation=replace(inp.evaluation,
            hpo_result={'trials': trial_metric_summaries(hpo.study)},
            trial_state={'n_trials': len(hpo.study.trials)}))

    before = {str(p): p.stat().st_mtime_ns for p in root.glob('result.json')}
    with ExitStack() as faults, patch.object(segments, '_after_step', step), patch.object(Trainer, 'fit_fixed_epochs', fit):
        faults.enter_context(patch.object(Trainer, 'fit', cv_fit))
        if args.object_array_field is not None:
            faults.enter_context(patch.object(ExperimentRunner, 'run_nested', nested_with_object_array))
        if args.legacy_id_serializer:
            from offshore_dl.evaluation import event_detection
            original_ids = event_detection.canonical_instance_id_array
            faults.enter_context(patch.object(event_detection, 'canonical_instance_id_array',
                lambda value: value if isinstance(value, np.ndarray) and value.dtype.hasobject else original_ids(value)))
        with stage1_writer_lease(Stage1ClaimRun(db, 30, False, contract)):
            if args.repair_flow:
                from scripts.run_optuna_hpo import run_segment_cli_lifecycle
                observed = []
                def execute():
                    result = segments.run_segmented_stage1('final-segments', db, cfg, objective,
                        contract, request, direction='maximize', final_input=final_inputs)
                    observed.append(result)
                    return result
                code = run_segment_cli_lifecycle(request, execute, started=time.monotonic())
                if not observed:
                    raise SystemExit(code)
                actual = observed[0]
            else:
                actual = segments.run_segmented_stage1('final-segments', db, cfg, objective,
                    contract, request, direction='maximize', final_input=final_inputs)
    receipt = {'pid': os.getpid(), 'outcome': actual.outcome.value,
               'kind': actual.cursor.kind.value, 'sequence': actual.sequence,
               'pause_reason': actual.pause.reason if actual.pause else None,
               'fit_calls': fit_calls, 'boundaries': seen,
               'result_exists': (root / 'result.json').exists(), 'mtimes_before': before,
               'mtimes_after': {str(p): p.stat().st_mtime_ns for p in root.glob('result.json')}}
    (root / 'receipt.json').write_bytes(canonical_json(receipt))
    print(json.dumps(receipt), flush=True)
    if actual.outcome.value != 'COMPLETE':
        assert not (root / 'result.json').exists()
        return 0
    loaded = read_latest(root, identity)
    assert loaded is not None
    import pickle
    predicted = pickle.loads((loaded.path / 'predicted.pkl').read_bytes())
    trace = {
        'trials': ordered_trials(actual.study),
        'best_params': actual.cursor.best_params,
        'best_trial': actual.cursor.best_trial_number,
        'best_value': actual.cursor.best_value,
        'final_fit_epoch_budget': predicted.result['retrain_history']['epoch_budget'],
        'heldout_prediction_sha256': hashlib.sha256(predicted.nested_result['test_probabilities'].tobytes()).hexdigest(),
        'test_metrics': predicted.result['test_metrics'],
        'artifact_hashes': {'result.json': hashlib.sha256((root / 'result.json').read_bytes()).hexdigest()},
    }
    content = canonical_json(trace)
    (root / 'trace.json').write_bytes(content)
    print('TRACE_SHA256 ' + hashlib.sha256(content).hexdigest(), flush=True)
    if args.compare and content != args.compare.read_bytes():
        print('TRACE_DIVERGENCE', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
