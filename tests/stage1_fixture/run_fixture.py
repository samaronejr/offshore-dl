"""Run with .venv/bin/python -m tests.stage1_fixture.run_fixture."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

# Permit both direct script invocation and -m without relying on PYTHONPATH.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import optuna
import torch
from omegaconf import OmegaConf
from torch.utils.data import Subset

from offshore_dl.campaigns.pin_conventions import digest_of_text
from offshore_dl.evaluation.cv import HoldoutSplitter, StratifiedGroupKFoldSKLearn
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.training import stage1_segments
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.optuna_utils import run_hpo
from offshore_dl.training.stage1_checkpoints import (
    CheckpointIdentity,
    CheckpointKind,
    read_latest,
)
from offshore_dl.training.stage1_trial_accounting import Stage1OptimizationRequest
from offshore_dl.utils.reproducibility import set_global_seed
from scripts.run_optuna_hpo import _apply_best_params_to_final_eval
from tests.stage1_fixture.fixture import (
    SEARCH_SPACE,
    RunnerDataset,
    TinyClassificationDataset,
    TinyModel,
    TrialContextObjective,
    make_cfg,
    scientific_projection,
)

STUDY_NAME = "stage1-cpu-fixture"


def json_default(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"Unsupported artifact value: {type(value).__name__}")


def canonical_json(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       allow_nan=False, default=json_default) + "\n").encode()


def ordered_trials(study: optuna.Study) -> list[dict[str, object]]:
    return [{
        "number": trial.number,
        "params": trial.params,
        "state": trial.state.name,
        "intermediate_values": trial.intermediate_values,
        "value": trial.value,
    } for trial in study.get_trials()]


def plain(args: argparse.Namespace, *, model_class: type[TinyModel] = TinyModel) -> None:
    set_global_seed(args.seed_override, strict=True)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    args.storage_dir.mkdir(parents=True, exist_ok=True)
    args.campaign_root.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(args.storage_dir / 'study.sqlite3').resolve()}"
    cfg = make_cfg(storage)
    toy = TinyClassificationDataset()
    dataset = RunnerDataset(toy)
    labels = np.asarray([dataset[i][1] for i in range(len(dataset))])
    groups = np.asarray([dataset[i][2]["instance_id"] for i in range(len(dataset))])
    train_pool, test_indices = HoldoutSplitter(
        test_ratio=0.2, mode="stratified_group", labels=labels, groups=groups,
        seed=42,
    ).split(len(dataset))
    pool_labels, pool_groups = labels[train_pool], groups[train_pool]
    train_dataset = Subset(dataset, [int(index) for index in train_pool])
    cv = StratifiedGroupKFoldSKLearn(5, pool_labels, pool_groups, seed=42)
    base_kwargs: JsonObject = {"task": "classification", "n_vars": 4, "n_classes": 3}
    # Match production's F1/maximize objective and checkpoint selection. Trial
    # 5's forward-path bias degrades real predictions, not a surrogate loss.
    # No objective replacement: this subclass only exposes the current trial
    # to model construction; super().__call__ executes the full real objective.
    segment = None
    if args.mode == 'segmented':
        config_digest = digest_of_text(OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True))
        segment = stage1_segments.SegmentRequest(
            args.campaign_root, f'fixture-{os.getpid()}', 'local', time.monotonic() + 3600,
            max_segments=100, stop_event=threading.Event(), reserve_seconds=0,
            first_unit_reserve_seconds=0,
            identity=CheckpointIdentity(
                'stage1-cpu-fixture', 'stage1-cpu-fixture', config_digest,
                digest_of_text(canonical_json(SEARCH_SPACE).decode()), STUDY_NAME,
                optuna.__version__, str(torch.__version__), platform.python_version(), 0,
            ),
        )

    def segment_step(step, trial_number):
        if step == 'told' and os.environ.get('STAGE1_FIXTURE_CRASH_AFTER_TELL') == str(trial_number):
            os._exit(86)
        if step == 'checkpoint_published' and segment is not None:
            loaded = read_latest(segment.campaign_root, segment.identity)
            assert loaded is not None
            cursor = loaded.cursor
            print(f'STAGE1_SEGMENT_CHECKPOINT kind={cursor.kind.value} sequence={cursor.sequence} '
                  f'trial={cursor.trial_number} next_fold={cursor.next_fold}', flush=True)
            if args.stop_after is not None:
                kind, number, fold = args.stop_after
                if (cursor.kind.value == kind and cursor.trial_number == number
                        and (fold is None or cursor.next_fold == fold + 1)):
                    segment.stop_event.set()

    try:
        with ExitStack() as stack:
            stack.enter_context(patch('offshore_dl.training.optuna_utils.OptunaObjective', TrialContextObjective))
            if segment is not None:
                stack.enter_context(stage1_segments.segment_signal_handlers(segment.stop_event))
                stack.enter_context(patch.object(stage1_segments, '_after_step', segment_step))
            hpo = run_hpo(
                model_class=model_class, dataset=train_dataset, cv_strategy=cv,
                cfg=cfg, model_kwargs=base_kwargs, primary_metric="f1_macro",
                search_space=SEARCH_SPACE, n_trials=30, study_name=STUDY_NAME,
                direction="maximize", resume=False,
                stage1_claim=Stage1OptimizationRequest(
                    storage, OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True),
                    30, False,
                ),
                segment=segment,
            )
    except stage1_segments.SegmentPause as pause:
        print(json.dumps({'outcome': 'PAUSED', 'kind': pause.kind.value,
                          'sequence': pause.sequence, 'reason': pause.reason}), flush=True)
        return
    except Exception as error:
        # Record, then re-raise: Optuna has already persisted FAIL. The current
        # production lease context can wrap frozen NumericHealthError in a
        # TypeError when setting __traceback__; preserve that context as well.
        study = optuna.load_study(study_name=STUDY_NAME, storage=storage)
        failure = {"trials": ordered_trials(study), "final_phase": False,
                   "error": str(error), "error_type": type(error).__name__,
                   "error_context": None if error.__context__ is None else {
                       "error": str(error.__context__),
                       "error_type": type(error.__context__).__name__,
                   }}
        args.trace_out.parent.mkdir(parents=True, exist_ok=True)
        args.trace_out.write_bytes(canonical_json(failure))
        print(canonical_json(failure).decode(), end="", flush=True)
        raise

    if segment is not None:
        # Task 7 ends at HPO_DONE. Final-phase continuation is owned by Task 8;
        # this trace is the real HPO trial section, not a published result JSON.
        trace = {'trials': ordered_trials(hpo['study']), 'best_trial': hpo.get('best_trial'),
                 'best_params': hpo['best_params'], 'best_value': hpo['best_value']}
        args.trace_out.parent.mkdir(parents=True, exist_ok=True)
        args.trace_out.write_bytes(canonical_json(trace))
        print(json.dumps({'outcome': 'HPO_DONE', 'trace_sha256':
                          hashlib.sha256(args.trace_out.read_bytes()).hexdigest()}), flush=True)
        return

    # Mirror scripts/run_optuna_hpo.py final evaluation, using a FRESH config.
    best_cfg = make_cfg(storage)
    best_kwargs = _apply_best_params_to_final_eval(
        best_params=hpo["best_params"], base_kwargs=base_kwargs, cfg=best_cfg,
    )
    final_cv = StratifiedGroupKFoldSKLearn(5, pool_labels, pool_groups, seed=42)
    nested = ExperimentRunner(
        model_class=model_class, dataset=dataset, cv_strategy=final_cv,
        cfg=best_cfg, model_kwargs=best_kwargs,
    ).run_nested(train_pool, test_indices, use_mlflow=False)
    trials = ordered_trials(hpo["study"])
    # Persist actual runner returns, including histories, metrics, probabilities,
    # predictions and measured costs. Hash every file, not an empty artifact set.
    (args.campaign_root / "nested_result.json").write_bytes(canonical_json(nested))
    (args.campaign_root / "hpo_trials.json").write_bytes(canonical_json(trials))
    stripped: set[str] = set()
    artifact_hashes = {}
    for artifact in sorted(args.campaign_root.rglob("*")):
        if artifact.is_file():
            payload = json.loads(artifact.read_bytes())
            projected = scientific_projection(payload, stripped)
            artifact_hashes[artifact.relative_to(args.campaign_root).as_posix()] = (
                hashlib.sha256(canonical_json(projected)).hexdigest()
            )
    trace = {
        "objective": {
            "direction": hpo["study"].direction.name,
            "primary_metric_values": hpo["study"].best_trial.user_attrs[
                "cv_metric_provenance"
            ]["primary_metric_values"],
        },
        "trials": trials,
        "best_trial": hpo["study"].best_trial.number,
        "best_epochs": [fold["history"]["best_epoch"] for fold in nested["cv_fold_results"]],
        "final_fit_epoch_budget": nested["retrain_history"]["epoch_budget"],
        "heldout_predictions_sha256": hashlib.sha256(nested["test_predictions"].tobytes()).hexdigest(),
        "test_metrics": nested["test_metrics"],
        "artifact_sha256": artifact_hashes,
        "scientific_projection_stripped_keys": sorted(stripped),
    }
    args.trace_out.parent.mkdir(parents=True, exist_ok=True)
    args.trace_out.write_bytes(canonical_json(trace))
    print(json.dumps({"trace_sha256": hashlib.sha256(args.trace_out.read_bytes()).hexdigest(),
                      "stripped_keys": sorted(stripped)}), flush=True)


def stop_boundary(value: str) -> tuple[str, int, int | None]:
    fields = value.split(':')
    if (len(fields) not in (2, 3) or not all(item.isdecimal() for item in fields[1:])
            or fields[0] not in {kind.value for kind in CheckpointKind}):
        raise argparse.ArgumentTypeError('stop controls not implemented for this syntax; expected KIND:trial[:fold]')
    if (fields[0] == 'FOLD_DONE') != (len(fields) == 3):
        raise argparse.ArgumentTypeError('FOLD_DONE requires KIND:trial:fold; other kinds require KIND:trial')
    return fields[0], int(fields[1]), int(fields[2]) if len(fields) == 3 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-dir", type=Path)
    parser.add_argument("--campaign-root", type=Path)
    parser.add_argument("--mode", choices=("plain", "segmented"), default="plain")
    parser.add_argument("--trace-out", type=Path)
    parser.add_argument("--stop-after", type=stop_boundary)
    parser.add_argument("--seed-override", type=int, default=42)
    # Explicit physical budget selects the full CLI/publication integration;
    # retain the Task 7 trial-only seam and the frozen plain fixture unchanged.
    parser.add_argument('--max-segments', type=int)
    parser.add_argument('--segment-walltime-seconds', type=int, default=3600)
    parser.add_argument('--checkpoint-boundary', choices=('fold', 'trial'), default='fold')
    parser.add_argument('--segment-id')
    parser.add_argument('--signal-barrier', action='store_true',
                        default=os.environ.get('STAGE1_FIXTURE_SIGNAL_BARRIER') == '1')
    # Accept the batch script's exact production argv. The full fixture adapter
    # substitutes only scientific inputs (tiny CPU dataset/model/config), just
    # as on its direct CLI surface; lifecycle and publication remain real.
    parser.add_argument('--stage1-segmented', action='store_const', const='segmented', dest='mode')
    parser.add_argument('--dataset', choices=('3w',))
    parser.add_argument('--models', choices=('deeponet', 'patchtst', 'fkmad'))
    parser.add_argument('--n-trials', type=int, choices=(30,))
    parser.add_argument('--trial-folds', type=int, choices=(5,))
    parser.add_argument('--final-eval', action='store_true')
    parser.add_argument('--device', choices=('cuda',))
    parser.add_argument('--campaign-id')
    parser.add_argument('--preprocessing-profile', choices=('A0_current_baseline',))
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.mode == 'segmented' and args.max_segments is not None:
        if args.campaign_root is None:
            parser.error('--campaign-root is required')
        from tests.stage1_segment_cli_fixture import run
        return run(args)
    if any(value is None for value in (args.storage_dir, args.campaign_root, args.trace_out)):
        parser.error('implicit campaign arguments are not implemented; requires --storage-dir, --campaign-root and --trace-out')
    if args.stop_after is not None and args.mode != 'segmented':
        parser.error('--stop-after requires segmented mode')
    if args.trace_out.resolve().is_relative_to(args.campaign_root.resolve()):
        parser.error("--trace-out must be outside --campaign-root (avoid a self-referential hash)")
    started = time.monotonic()
    try:
        plain(args)
    finally:
        print(json.dumps({"wall_time_seconds": time.monotonic() - started}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
