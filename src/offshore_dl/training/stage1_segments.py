"""Stage-1 ask/tell execution with LATEST-only, deterministic boundary replay.

The accounting entry point owns the writer lease. No database is opened until
that lease is acquired and an authenticated snapshot has replaced working state.
Signal handlers only set the shared event; all persistence happens here.
"""
from __future__ import annotations

import errno
import json
import logging
import math
import os
import pickle
import random
import signal
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
from importlib import import_module
from io import BytesIO
from pathlib import Path
from typing import Literal, Protocol, TypeVar, cast, runtime_checkable

import numpy as np
import optuna
import torch
from omegaconf import DictConfig
from optuna.trial import TrialState

from offshore_dl.evaluation.aggregation import FoldResult
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_json_value,
)
from offshore_dl.training.experiment import FinalFitState
from offshore_dl.training.experiment import FoldResult as FinalFoldResult
from offshore_dl.training.hpo_atomic_writer import atomic_write_json
from offshore_dl.training.optuna_invocation import (
    HpoTrialStateFields,
    attribute_objective_to_invocation,
    start_optuna_invocation,
    trial_state_accounting,
)
from offshore_dl.training.optuna_objective import TrialResumeContext
from offshore_dl.training.optuna_trial_metrics import reset_trial_metric_attrs
from offshore_dl.training.stage1_checkpoints import (
    CheckpointIdentity,
    CheckpointKind,
    Cursor,
    read_latest,
    restore_working_db,
    write_checkpoint,
)
from offshore_dl.training.stage1_claim_contract import (
    STAGE1_CONTRACT_ATTR,
    STAGE1_CONTRACT_SHA256_ATTR,
    STAGE1_GLOBAL_TARGET,
    STAGE1_TRIAL_CONTRACT_ATTR,
    STAGE1_TRIAL_FOLDS,
    Stage1ClaimError,
    Stage1StudyContract,
)
from offshore_dl.training.stage1_final_phase import (
    FinalPhaseHooks,
    FinalPhaseInput,
    FinalPhaseResult,
    FinalPhaseResume,
    run_stage1_final_phase,
)
from offshore_dl.training.stage1_rng_state import (
    capture_rng_state,
    open_study_from_snapshot,
    pickle_sampler,
    reconstruct_running_trial,
    restore_rng_state,
)


@dataclass
class SegmentDisposition:
    """Invocation-local ownership, selected before any fallible bookkeeping."""
    selected: Literal['PAUSED', 'REJECTED', 'FAILED'] | None = None
    error: BaseException | None = None
    terminal_recorded: bool = False
    record_admission: Callable[[], None] | None = None
    record_selection: Callable[[Literal['PAUSED', 'REJECTED', 'FAILED']], None] | None = None

    def select(self, outcome: Literal['PAUSED', 'REJECTED', 'FAILED']) -> None:
        # The durable selection is the commit point, before exposing the outcome
        # to teardown handlers. Clearing local ownership never erases this slot.
        if self.record_selection is not None:
            self.record_selection(outcome)
        self.selected = outcome


@dataclass(frozen=True)
class SegmentRequest:
    campaign_root: Path
    segment_id: str
    scheduler_job_id: str
    deadline_monotonic: float
    max_segments: int
    stop_event: threading.Event
    identity: CheckpointIdentity
    reserve_seconds: int = 900
    first_unit_reserve_seconds: int = 10800
    checkpoint_boundary: Literal['fold', 'trial'] = 'fold'
    admission_factor: float = 1.25
    # Shared with CLI composition so errors after driver return cannot masquerade
    # as rejected starts. Like stop_event, this is invocation-local, not science.
    execution_admitted: threading.Event = field(default_factory=threading.Event, init=False,
                                                compare=False, repr=False)
    execution_disposition: SegmentDisposition = field(default_factory=SegmentDisposition, init=False,
                                                       compare=False, repr=False)

    def __post_init__(self) -> None:
        if (self.checkpoint_boundary not in ('fold', 'trial') or self.max_segments < 1
                or self.reserve_seconds < 0 or self.first_unit_reserve_seconds < 0
                or not math.isfinite(self.deadline_monotonic)
                or not math.isfinite(self.admission_factor) or self.admission_factor < 1):
            raise Stage1ClaimError('segment_request', 'Invalid segment admission controls')


class SegmentPause(Exception):
    def __init__(self, kind: CheckpointKind, sequence: int, reason: str = 'stop_requested') -> None:
        self.kind: CheckpointKind = kind
        self.sequence: int = sequence
        self.reason: str = reason
        super().__init__(f'PAUSED {kind.value} sequence={sequence} reason={reason}')


# These codes are rejection candidates only before execution admission. Neither
# arbitrary Stage1ClaimError codes nor ValueError imply a recoverable condition.
SEGMENT_REJECTION_CODES = frozenset({
    'checkpoint_storage', 'checkpoint_missing', 'checkpoint_corrupt',
    'checkpoint_identity', 'contract_drift', 'identity', 'segment_identity',
    'hash_drift', 'identity_drift', 'rng_drift', 'environment_drift', 'protocol_drift',
    'sqlite_required', 'global_target', 'trial_folds', 'final_evaluation',
    'force_resume', 'force_forbidden', 'resume_route_unavailable',
    'segment_request', 'segment_study', 'segment_state', 'segment_receipt',
    'segment_outcome', 'segment_budget', 'writer_exists',
})


def is_segment_rejection(error: BaseException) -> bool:
    return isinstance(error, Stage1ClaimError) and error.code in SEGMENT_REJECTION_CODES


class SegmentOutcome(str, Enum):
    HPO_DONE = 'HPO_DONE'
    COMPLETE = 'COMPLETE'
    PAUSED = 'PAUSED'
    FAILED = 'FAILED'


@dataclass(frozen=True)
class SegmentResult:
    outcome: SegmentOutcome
    study: optuna.Study
    sequence: int
    terminal_count: int
    cursor: Cursor
    state_fields: HpoTrialStateFields
    pause: SegmentPause | None = None
    final_result: FinalPhaseResult | None = None


class _StudyPlan(Protocol):
    @property
    def initialized(self) -> bool: ...
    @property
    def terminal_global_count(self) -> int: ...


@runtime_checkable
class _StudyFactoryModule(Protocol):
    def create_study(self, cfg: DictConfig, study_name: str, direction: str,
                     load_if_exists: bool) -> optuna.Study: ...


@runtime_checkable
class _StudyAccountingModule(Protocol):
    def inspect_stage1_study(self, study: optuna.Study, expected: Stage1StudyContract,
                            *, authenticated_running_trial_id: int | None = None) -> _StudyPlan: ...


class SegmentObjective(Protocol):
    base_cfg: DictConfig

    def __call__(self, trial: optuna.Trial, *, resume: TrialResumeContext | None = None) -> float: ...


@contextmanager
def segment_signal_handlers(stop_event: threading.Event) -> Generator[None, None, None]:
    """Share the exact signal behavior between the production CLI and fixture."""
    def request_stop(_signum: int, _frame: object) -> None:
        stop_event.set()

    previous = {signum: signal.signal(signum, request_stop)
                for signum in (signal.SIGUSR1, signal.SIGTERM)}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            _ = signal.signal(signum, handler)


def _after_step(step: str, trial_number: int | None) -> None:
    """Fault injection seam, inactive in production."""
    del step, trial_number


def _json_default(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, bytes):
        return value.hex()
    raise TypeError(f'Unsupported checkpoint value: {type(value).__name__}')


def _fold_json(results: list[FoldResult] | list[FinalFoldResult]) -> list[JsonObject]:
    value = parse_json_value(json.dumps(results, default=_json_default, allow_nan=False))
    if not isinstance(value, list) or not all(is_json_object(item) for item in value):
        raise Stage1ClaimError('checkpoint_corrupt', 'Fold results must be JSON objects')
    return [item for item in value if is_json_object(item)]


_T = TypeVar('_T')


def _rng_guard(action: Callable[[], _T], cursor: Cursor) -> _T:
    before = random.getstate()
    # Check only successful actions: an exception must reach the structural
    # latch unchanged, even when the failing RDB call consumed Python RNG.
    result = action()
    if random.getstate() != before:
        raise SegmentPause(cursor.kind, cursor.sequence, 'rng_perturbed')
    return result


def run_segmented_stage1(
    study_name: str, working_db: Path, cfg: DictConfig, objective: SegmentObjective,
    contract: Stage1StudyContract, request: SegmentRequest, *, direction: str = 'minimize',
    final_input: FinalPhaseInput | Callable[[SegmentResult], FinalPhaseInput] | None = None,
) -> SegmentResult:
    """Run one segment under the caller's stable working-database writer lease.

    Supplying final_input continues through publication to COMPLETE. A factory
    can assemble trial evidence from the HPO result without selecting a winner;
    the cursor always supplies that winner. Omitting it retains the trial-only
    HPO_DONE seam. The caller holds the same lease throughout either route.
    """
    root = request.campaign_root
    current_cursor: Callable[[], Cursor] | None = None
    active_trial: optuna.Trial | None = None
    publication_path: Path | None = None
    failure_result: Callable[[], SegmentResult] | None = None
    fresh_study: optuna.Study | None = None
    request.execution_admitted.clear()
    request.execution_disposition.selected = None
    request.execution_disposition.error = None
    producing_checkpoint = False
    setup_marker = root / 'UNCOMMITTED_SETUP.json'

    def discard_setup() -> None:
        for suffix in ('', '-wal', '-shm', '-journal'):
            working_db.with_name(working_db.name + suffix).unlink(missing_ok=True)
        setup_marker.unlink(missing_ok=True)

    try:
        if (root / 'FAILED.json').exists():
            raise Stage1ClaimError('claim_failed', 'FAILED.json latches this campaign')
        # These composition-root modules dispatch back to this engine. Resolve the
        # two existing interfaces lazily rather than introduce a static import cycle
        # or duplicate the sampler factory / study-ownership policy here.
        factory_module = import_module('offshore_dl.training.optuna_utils')
        accounting_module = import_module('offshore_dl.training.stage1_trial_accounting')
        if not isinstance(factory_module, _StudyFactoryModule) or not isinstance(accounting_module, _StudyAccountingModule):
            raise TypeError('Stage-1 composition modules do not provide the driver interfaces')
        create_study = factory_module.create_study
        inspect_stage1_study = accounting_module.inspect_stage1_study

        if request.identity.study_name != study_name or contract.study_name != study_name:
            raise Stage1ClaimError('contract_drift', 'Study name differs from checkpoint identity')
        if request.identity.config_sha256 != contract.config_sha256:
            raise Stage1ClaimError('contract_drift', 'Config differs from checkpoint identity')
        if str(cfg.optuna.storage) != f'sqlite:///{working_db}':
            raise Stage1ClaimError('sqlite_required', 'Working database must match configured storage')
        loaded = read_latest(root, request.identity)
        if loaded is None or loaded.cursor.kind != CheckpointKind.PUBLISHED:
            # Apply the checkpoint store's same capacity guard before admitting
            # any scientific work, including on resume. The writer still checks
            # at every commit to cover space lost after this startup check.
            try:
                space = os.statvfs(root)
            except FileNotFoundError as error:
                raise Stage1ClaimError('checkpoint_missing', 'Campaign root does not exist') from error
            previous_size = 0 if loaded is None else sum(
                path.stat().st_size for path in loaded.path.rglob('*') if path.is_file())
            if space.f_bavail * space.f_frsize < 2 * previous_size + 64 * 1024 * 1024:
                raise Stage1ClaimError('checkpoint_storage', 'Insufficient free space for checkpoint')
        started = time.monotonic()
        max_campaign_fold = 0.0
        max_trial_fold = 0.0
        last_checkpoint_seconds = 0.0
        last_final_fold = 0.0
        last_final_fit = 0.0
        final_components: dict[str, bytes] = {}
        final_result: FinalPhaseResult | None = None
        if loaded is None:
            setup_owner: JsonObject = {'working_db': str(working_db.resolve()), 'contract_sha256': contract.sha256}
            uncommitted_setup = setup_marker.exists()
            if uncommitted_setup:
                if json.loads(setup_marker.read_bytes()) != setup_owner:
                    raise Stage1ClaimError('stale_study', 'Uncommitted setup belongs to another invocation')
                try:
                    discard_setup()
                except OSError as error:
                    raise Stage1ClaimError('checkpoint_storage', 'Cannot discard uncommitted setup') from error
            if working_db.exists() or ((root / 'checkpoints').exists() and not uncommitted_setup):
                raise Stage1ClaimError('stale_study', 'Fresh root has working state without LATEST')
            # Record ownership before creating scratch, so failed rejection cleanup
            # cannot turn a later retry into an unauthenticated stale-study failure.
            try:
                atomic_write_json(setup_marker, setup_owner)
            except OSError as error:
                raise Stage1ClaimError('checkpoint_storage', 'Cannot record uncommitted setup ownership') from error
            study = fresh_study = create_study(cfg, study_name, direction=direction, load_if_exists=False)
            plan = inspect_stage1_study(study, contract)
            if plan.initialized or plan.terminal_global_count:
                raise Stage1ClaimError('stale_study', 'Fresh campaign must contain zero trials')
            study.set_user_attr(STAGE1_CONTRACT_ATTR, contract.payload())
            study.set_user_attr(STAGE1_CONTRACT_SHA256_ATTR, contract.sha256)
            study.set_user_attr('execution_kind', 'segmented')
            cursor = Cursor(CheckpointKind.TRIAL_DONE, 0, None, None, 0, [], [], 0, [],
                            False, None, None, request.segment_id, request.scheduler_job_id, 0)
            def cursor_snapshot() -> Cursor:
                return cursor
            current_cursor = cursor_snapshot
            rng = capture_rng_state()
        else:
            restore_working_db(loaded, working_db)
            study = open_study_from_snapshot(working_db, study_name, (loaded.path / 'sampler.pkl').read_bytes())
            if study.user_attrs.get(STAGE1_CONTRACT_SHA256_ATTR) != contract.sha256:
                raise Stage1ClaimError('contract_drift', 'Restored study contract differs')
            cursor = loaded.cursor
            def cursor_snapshot() -> Cursor:
                return cursor
            current_cursor = cursor_snapshot
            authenticated_id = cursor.trial_id if cursor.kind == CheckpointKind.FOLD_DONE else None
            _ = inspect_stage1_study(study, contract, authenticated_running_trial_id=authenticated_id)
            rng = (loaded.path / 'rng.pkl').read_bytes()
            # Timing is operational, never part of a stochastic decision. Keep the
            # maximum across segments, including the saved active trial's prefix.
            if (loaded.path / 'admission.json').exists():
                timing = cast(dict[str, float], json.loads((loaded.path / 'admission.json').read_bytes()))
                max_campaign_fold = timing['max_campaign_fold']
                max_trial_fold = timing['max_trial_fold']
                last_final_fold = timing.get('last_final_fold', 0.0)
                last_final_fit = timing.get('last_final_fit', 0.0)
                # A snapshot cannot contain the duration of its own publication.
                # The operational receipt references LATEST but never commits or
                # selects scientific state. If killed before that receipt, use the
                # conservative first-unit bound, not a stale cheap checkpoint cost.
                last_checkpoint_seconds = max(timing['last_checkpoint_seconds'],
                                              request.first_unit_reserve_seconds)
                timing_path = root / 'CHECKPOINT_TIMING.json'
                if timing_path.exists():
                    try:
                        receipt = parse_json_value(timing_path.read_text())
                    except (OSError, ValueError) as error:
                        raise Stage1ClaimError('checkpoint_corrupt', 'Invalid checkpoint timing receipt') from error
                    if not is_json_object(receipt):
                        raise Stage1ClaimError('checkpoint_corrupt', 'Invalid checkpoint timing receipt')
                    if receipt.get('sequence') == cursor.sequence:
                        seconds = receipt.get('seconds')
                        if (receipt.get('contract_sha256') != contract.sha256
                                or not isinstance(seconds, (int, float)) or isinstance(seconds, bool)
                                or not math.isfinite(seconds) or seconds < 0):
                            raise Stage1ClaimError('checkpoint_corrupt', 'Invalid checkpoint duration')
                        last_checkpoint_seconds = float(seconds)
            for name in ('final_folds.pkl', 'final_model.pt', 'final_fit_state.pkl',
                         'predictions.npz', 'test_metrics.json', 'predicted.pkl', 'publication.json'):
                if (loaded.path / name).exists():
                    final_components[name] = (loaded.path / name).read_bytes()
            terminal_numbers = [t.number for t in study.get_trials(deepcopy=False) if t.state.is_finished()]
            if cursor.terminal_trial_numbers != terminal_numbers:
                raise Stage1ClaimError('checkpoint_corrupt', 'Cursor terminal trials differ from snapshot')

        previous_spent_seconds = cursor.spent_seconds

        def persist(next_cursor: Cursor, results: list[FoldResult] | None = None) -> None:
            nonlocal cursor, last_checkpoint_seconds, rng, producing_checkpoint
            producing_checkpoint = True
            sequence = 0 if loaded is None and not (root / 'LATEST').exists() else cursor.sequence + 1
            # Immutable orphan generations are skipped, never adopted or deleted.
            while ((root / 'checkpoints' / f'{sequence:06d}').exists()
                   or (root / 'checkpoints' / f'{sequence:06d}.tmp').exists()):
                sequence += 1
            next_cursor = replace(next_cursor, sequence=sequence,
                segment_id=request.segment_id, scheduler_job_id=request.scheduler_job_id,
                spent_seconds=previous_spent_seconds + int(time.monotonic() - started))
            extra = {**final_components, 'admission.json': json.dumps({
                'max_campaign_fold': max_campaign_fold, 'max_trial_fold': max_trial_fold,
                'last_checkpoint_seconds': last_checkpoint_seconds,
                'last_final_fold': last_final_fold, 'last_final_fit': last_final_fit,
            }, allow_nan=False).encode()}
            if results is not None:
                # Preserve ndarray dtypes and all runner payload types, not only
                # their JSON projection. Both components are manifest-authenticated.
                extra['fold_results.pkl'] = pickle.dumps(results)
            rng = capture_rng_state()
            checkpoint_started = time.monotonic()
            try:
                _ = write_checkpoint(root, next_cursor, request.identity, working_db,
                                     pickle_sampler(study.sampler), rng, extra=extra)
            except OSError as error:
                if error.errno not in (errno.ENOSPC, errno.EDQUOT):
                    raise
                raise Stage1ClaimError('checkpoint_storage', 'Checkpoint write exhausted storage') from error
            request.execution_admitted.set()
            if request.execution_disposition.record_admission is not None:
                request.execution_disposition.record_admission()
            producing_checkpoint = False
            last_checkpoint_seconds = time.monotonic() - checkpoint_started
            cursor = next_cursor
            _after_step('checkpoint_published', cursor.trial_number)
            try:
                atomic_write_json(root / 'CHECKPOINT_TIMING.json', {
                    'sequence': cursor.sequence, 'contract_sha256': contract.sha256,
                    'seconds': last_checkpoint_seconds,
                })
            except OSError as error:
                raise Stage1ClaimError('checkpoint_storage', 'Cannot persist checkpoint timing') from error

        if loaded is None:
            persist(cursor)
            try:
                setup_marker.unlink(missing_ok=True)
            except OSError:
                logging.getLogger(__name__).exception('Committed setup: scratch marker cleanup failed')
        invocation = start_optuna_invocation(study)

        def outcome(kind: SegmentOutcome, pause: SegmentPause | None = None) -> SegmentResult:
            accounting = trial_state_accounting(study, invocation)
            if kind in (SegmentOutcome.HPO_DONE, SegmentOutcome.COMPLETE):
                _ = inspect_stage1_study(study, contract)
                states = accounting.global_states
                if (states.total != STAGE1_GLOBAL_TARGET or states.running or states.waiting
                        or accounting.trial_numbers_foreign_started_during_run):
                    raise Stage1ClaimError('final_accounting', 'Segmented final accounting differs')
            return SegmentResult(kind, study, cursor.sequence,
                sum(t.state.is_finished() for t in study.get_trials(deepcopy=False)),
                cursor, accounting.serialized_fields(), pause, final_result)

        def admission(*, inside_trial: bool = False, final_duration: float | None = None) -> None:
            if request.stop_event.is_set():
                raise SegmentPause(cursor.kind, cursor.sequence)
            duration = (max_trial_fold if inside_trial else max_campaign_fold) if final_duration is None else final_duration
            required = (request.admission_factor * duration + last_checkpoint_seconds
                        if duration > 0 else request.first_unit_reserve_seconds)
            if request.deadline_monotonic - time.monotonic() - request.reserve_seconds < required:
                raise SegmentPause(cursor.kind, cursor.sequence, 'deadline')
            # Admission precedes ask/objective/final work. A successful checkpoint
            # commit also admits this segment, even before its first objective.
            request.execution_admitted.set()
            if request.execution_disposition.record_admission is not None:
                request.execution_disposition.record_admission()

        def finish() -> SegmentResult:
            nonlocal last_final_fold, last_final_fit, final_result, publication_path
            if final_input is None:
                return outcome(SegmentOutcome.HPO_DONE)
            if cursor.best_trial_number is None or cursor.best_params is None or cursor.best_value is None:
                raise Stage1ClaimError('checkpoint_corrupt', 'Final cursor has no durable winner')
            # PUBLISHED is the commit point. A kill before STATE is repaired without
            # opening the publisher or changing any artifact or checkpoint mtime.
            def complete_state() -> None:
                state_path = root / 'STATE.json'
                state = parse_json_value(state_path.read_text()) if state_path.exists() else {}
                if not is_json_object(state):
                    raise Stage1ClaimError('checkpoint_corrupt', 'Campaign STATE must be an object')
                if state.get('status') != 'COMPLETE':
                    state['status'] = 'COMPLETE'
                    atomic_write_json(state_path, state)

            if cursor.kind == CheckpointKind.PUBLISHED:
                complete_state()
                return outcome(SegmentOutcome.COMPLETE)
            inp = final_input(outcome(SegmentOutcome.HPO_DONE)) if callable(final_input) else final_input
            if inp.publication is None:
                raise Stage1ClaimError('final_publication', 'Segmented final phase requires publication')
            publication_path = inp.publication.output_path
            try:
                folds = cast(list[FinalFoldResult], pickle.loads(final_components['final_folds.pkl'])) if cursor.final_next_fold else []
                fit = None
                predicted = None
                if cursor.kind == CheckpointKind.FINAL_FIT_DONE:
                    fit = cast(FinalFitState, pickle.loads(final_components['final_fit_state.pkl']))
                    weights = cast(dict[str, torch.Tensor], torch.load(
                        BytesIO(final_components['final_model.pt']), weights_only=True, map_location='cpu'))
                    fit = replace(fit, model_state_dict=weights)
                if cursor.kind == CheckpointKind.PREDICTED:
                    predicted = cast(FinalPhaseResult, pickle.loads(final_components['predicted.pkl']))
            except (KeyError, ValueError, TypeError, pickle.UnpicklingError, RuntimeError, EOFError) as error:
                raise Stage1ClaimError('checkpoint_corrupt', 'Invalid final-phase components') from error
            resume = FinalPhaseResume(best_trial=cursor.best_trial_number,
                best_params=cursor.best_params, best_value=cursor.best_value,
                completed_final_fold_results=folds, restore_final_fit=fit, predicted=predicted)
            unit_started = time.monotonic()

            def final_fold(index: int, results: list[FinalFoldResult], epochs: list[int]) -> None:
                nonlocal last_final_fold, unit_started
                last_final_fold = time.monotonic() - unit_started
                final_components['final_folds.pkl'] = pickle.dumps(results)
                persist(replace(cursor, kind=CheckpointKind.FINAL_CV_FOLD_DONE,
                    final_next_fold=index + 1, final_fold_results=_fold_json(results), best_epochs=epochs))
                admission(final_duration=last_final_fold if index + 1 < STAGE1_TRIAL_FOLDS else last_final_fit)
                unit_started = time.monotonic()

            def fitted(state: FinalFitState) -> None:
                nonlocal last_final_fit
                last_final_fit = time.monotonic() - unit_started
                model_bytes = BytesIO()
                torch.save(state.model_state_dict, model_bytes)
                final_components['final_model.pt'] = model_bytes.getvalue()
                final_components['final_fit_state.pkl'] = pickle.dumps(replace(state, model_state_dict={}))
                persist(replace(cursor, kind=CheckpointKind.FINAL_FIT_DONE, final_fit_done=True))
                admission(final_duration=0.0)

            def prediction(result: FinalPhaseResult) -> None:
                from offshore_dl.evaluation.event_detection import (
                    canonical_instance_id_array,
                )

                arrays = BytesIO()
                nested = result.nested_result
                if nested is None:
                    raise Stage1ClaimError('final_prediction', 'Final evaluation did not retain predictions')
                prediction_arrays = {
                    key: canonical_instance_id_array(value) if key == 'test_instance_ids' else value
                    for key, value in nested.items()
                    if key.startswith('test_') and isinstance(value, np.ndarray)
                }
                np.savez(arrays, allow_pickle=False, **prediction_arrays)
                final_components['predictions.npz'] = arrays.getvalue()
                final_components['test_metrics.json'] = json.dumps(
                    result.result['test_metrics'], default=_json_default, allow_nan=False).encode()
                final_components['predicted.pkl'] = pickle.dumps(result)
                persist(replace(cursor, kind=CheckpointKind.PREDICTED, prediction_ref='predictions.npz'))
                admission(final_duration=0.0)

            def published(reference: JsonObject) -> None:
                final_components['publication.json'] = json.dumps(reference, allow_nan=False).encode()
                persist(replace(cursor, kind=CheckpointKind.PUBLISHED, publication_ref='publication.json'))

            if cursor.kind in (CheckpointKind.HPO_DONE, CheckpointKind.FINAL_CV_FOLD_DONE):
                admission(final_duration=last_final_fold if cursor.final_next_fold < STAGE1_TRIAL_FOLDS else last_final_fit)
            else:
                admission(final_duration=0.0)
            unit_started = time.monotonic()
            final_result = run_stage1_final_phase(inp, resume=resume, hooks=FinalPhaseHooks(
                final_fold_checkpoint=final_fold, after_final_fit=fitted,
                after_prediction=prediction, after_published=published))
            complete_state()
            return outcome(SegmentOutcome.COMPLETE)

        def failed_result() -> SegmentResult:
            if publication_path is not None:
                publication_path.unlink(missing_ok=True)
            state_path = root / 'STATE.json'
            if state_path.exists():
                state = parse_json_value(state_path.read_text())
                if is_json_object(state) and state.get('status') == 'COMPLETE':
                    state['status'] = 'FAILED'
                    atomic_write_json(state_path, state)
            failed_trial = active_trial
            if failed_trial is not None and not study.get_trials(deepcopy=False)[failed_trial.number].state.is_finished():
                try:
                    _ = _rng_guard(lambda: study.tell(failed_trial, state=TrialState.FAIL), cursor)
                except BaseException:
                    # FAILED.json is already durable. A broken FAIL tell cannot
                    # become a pause or a committed TRIAL_DONE checkpoint.
                    logging.getLogger(__name__).exception('Latched campaign: FAIL tell bookkeeping failed')
                    return outcome(SegmentOutcome.FAILED)
                _after_step('told', failed_trial.number)
                terminal = [t.number for t in study.get_trials(deepcopy=False) if t.state.is_finished()]
                persist(replace(cursor, kind=CheckpointKind.TRIAL_DONE,
                    trial_number=failed_trial.number, trial_id=None, next_fold=0, completed_fold_results=[],
                    terminal_trial_numbers=terminal))
            return outcome(SegmentOutcome.FAILED)

        failure_result = failed_result
        restore_rng_state(rng)
        try:
            if cursor.kind not in (CheckpointKind.TRIAL_DONE, CheckpointKind.FOLD_DONE):
                return finish()
            while len(cursor.terminal_trial_numbers) < STAGE1_GLOBAL_TARGET:
                active = cursor.kind == CheckpointKind.FOLD_DONE
                if active:
                    if cursor.trial_id is None or loaded is None:
                        raise Stage1ClaimError('checkpoint_corrupt', 'Active cursor has no trial')
                    if cursor.next_fold != len(cursor.completed_fold_results) or cursor.next_fold > STAGE1_TRIAL_FOLDS:
                        raise Stage1ClaimError('checkpoint_corrupt', 'Active fold cursor is inconsistent')
                    trial = active_trial = reconstruct_running_trial(study, cursor.trial_id)
                    completed = cast(list[FoldResult], pickle.loads((loaded.path / 'fold_results.pkl').read_bytes()))
                    if len(completed) != cursor.next_fold:
                        raise Stage1ClaimError('checkpoint_corrupt', 'Saved fold prefix differs')
                    restore_rng_state(rng)
                    if cursor.next_fold < STAGE1_TRIAL_FOLDS:
                        admission(inside_trial=True)
                else:
                    admission()
                    max_trial_fold = 0.0
                    trial = active_trial = _rng_guard(study.ask, cursor)
                    trial.set_user_attr(STAGE1_TRIAL_CONTRACT_ATTR, contract.sha256)
                    print(f'STAGE1_SEGMENT_ASKED trial={trial.number}', flush=True)
                    _after_step('asked', trial.number)
                    completed = []
                fold_started = time.monotonic()

                def fold_checkpoint(
                    fold_idx: int, results: list[FoldResult], *, trial: optuna.Trial = trial,
                ) -> None:
                    nonlocal fold_started, max_campaign_fold, max_trial_fold
                    duration = time.monotonic() - fold_started
                    max_trial_fold = max(max_trial_fold, duration)
                    max_campaign_fold = max(max_campaign_fold, duration)
                    print(f'STAGE1_SEGMENT_FOLD trial={trial.number} fold={fold_idx}', flush=True)
                    if request.checkpoint_boundary == 'fold':
                        # FrozenTrial's ID is also the public Trial constructor ID.
                        trial_id = study.get_trials(deepcopy=False)[trial.number]._trial_id
                        persist(replace(cursor, kind=CheckpointKind.FOLD_DONE,
                            trial_number=trial.number, trial_id=trial_id, next_fold=fold_idx + 1,
                            completed_fold_results=_fold_json(results)), results)
                        if request.stop_event.is_set():
                            raise SegmentPause(cursor.kind, cursor.sequence)
                        if fold_idx + 1 < STAGE1_TRIAL_FOLDS:
                            admission(inside_trial=True)
                    # Trial-only mode observes durations but never pauses mid-trial.
                    fold_started = time.monotonic()

                context = TrialResumeContext(completed, fold_checkpoint)
                # The existing attribution wrapper intentionally takes one argument.
                # Binding the seam preserves its exact per-invocation attr sequence.
                def resumed_objective(
                    current: optuna.Trial, *, active: bool = active,
                    context: TrialResumeContext = context,
                ) -> float:
                    if not active:
                        reset_trial_metric_attrs(current)
                    return objective(current, resume=context)

                attributed = attribute_objective_to_invocation(resumed_objective, invocation)
                try:
                    value = attributed(trial)
                    if not math.isfinite(value):
                        raise ValueError(f'Nonfinite objective value: {value}')
                except optuna.TrialPruned:
                    # Pruning precedes the fold hook, but that completed fold still
                    # counts toward the next segment's conservative admission cost.
                    duration = time.monotonic() - fold_started
                    max_trial_fold = max(max_trial_fold, duration)
                    max_campaign_fold = max(max_campaign_fold, duration)
                    _ = _rng_guard(lambda trial=trial: study.tell(trial, state=TrialState.PRUNED), cursor)
                except SegmentPause:
                    raise
                else:
                    _ = _rng_guard(lambda trial=trial, value=value: study.tell(trial, value), cursor)
                _after_step('told', trial.number)
                terminal = [t.number for t in study.get_trials(deepcopy=False) if t.state.is_finished()]
                done_cursor = replace(cursor, kind=CheckpointKind.TRIAL_DONE,
                    trial_number=trial.number, trial_id=None, next_fold=0, completed_fold_results=[],
                    terminal_trial_numbers=terminal)
                if len(terminal) == STAGE1_GLOBAL_TARGET:
                    # The sole winner selection; later callers must assert equality
                    # against this durable record, not select a replacement winner.
                    best = study.best_trial
                    # Match the checkpoint store's canonical key order even before
                    # a process boundary, so final publication bytes replay exactly.
                    best_params = parse_json_value(json.dumps(best.params, allow_nan=False, sort_keys=True))
                    if not is_json_object(best_params) or best.value is None:
                        raise Stage1ClaimError('best_trial', 'Winner is incomplete')
                    done_cursor = replace(done_cursor, best_trial_number=best.number,
                                          best_params=best_params, best_value=best.value)
                persist(done_cursor)
                if len(terminal) < STAGE1_GLOBAL_TARGET and request.stop_event.is_set():
                    raise SegmentPause(cursor.kind, cursor.sequence)
            if cursor.best_trial_number is None or cursor.best_params is None or cursor.best_value is None:
                raise Stage1ClaimError('best_trial', 'Terminal cursor has no durable winner')
            persist(replace(cursor, kind=CheckpointKind.HPO_DONE))
            return finish()
        except SegmentPause as pause:
            # Once PUBLISHED committed there is no remaining resumable work. Do not
            # remove its artifact and leave a committed checkpoint pointing nowhere.
            if cursor.kind == CheckpointKind.PUBLISHED:
                return finish()
            request.execution_disposition.select('PAUSED')
            if publication_path is not None:
                publication_path.unlink(missing_ok=True)
            result = outcome(SegmentOutcome.PAUSED, pause)
            # Successful return transfers ownership to the composition caller.
            request.execution_disposition.selected = None
            return result
    except SegmentPause:
        request.execution_disposition.select('PAUSED')
        raise
    except BaseException as error:
        if request.execution_disposition.selected == 'PAUSED':
            raise
        if not (root / 'FAILED.json').exists():
            if (isinstance(error, Stage1ClaimError) and error.code == 'checkpoint_storage'
                    and (request.execution_admitted.is_set() or producing_checkpoint)):
                # Re-read the commit point: a timing/fsync error can occur after
                # LATEST replacement but before the in-memory cursor advances.
                try:
                    durable = read_latest(root, request.identity)
                except SegmentPause:
                    raise
                except BaseException as checkpoint_error:
                    logging.getLogger(__name__).exception('Cannot authenticate storage-loss recovery checkpoint')
                    error = checkpoint_error
                else:
                    if durable is not None:
                        request.execution_disposition.select('PAUSED')
                        request.execution_admitted.set()
                        raise SegmentPause(durable.cursor.kind, durable.cursor.sequence,
                                           'checkpoint_storage') from error
                    # Initial capacity loss, before any commit or objective, remains
                    # a rejection. Producer defects at this same seam do not.
                    producing_checkpoint = False
            if (is_segment_rejection(error) and not request.execution_admitted.is_set()
                    and not producing_checkpoint):
                request.execution_disposition.select('REJECTED')
                request.execution_disposition.error = error
                if (fresh_study is not None and not (root / 'LATEST').exists()
                        and not (root / 'checkpoints').exists()):
                    try:
                        discard_setup()
                    except OSError:
                        logging.getLogger(__name__).exception('Rejected setup: scratch cleanup failed; retry retains ownership')
                raise
        # This latch is outside every rollbackable snapshot and precedes FAIL.
        # Refusing an already-latched root must not rewrite it or do more work.
        request.execution_disposition.select('FAILED')
        request.execution_disposition.error = error
        if (root / 'FAILED.json').exists():
            raise
        failed_cursor = current_cursor() if current_cursor is not None else None
        hpo = failed_cursor is not None and failed_cursor.kind in (CheckpointKind.TRIAL_DONE, CheckpointKind.FOLD_DONE)
        atomic_write_json(root / 'FAILED.json', {
            'trial_number': (active_trial.number if active_trial is not None else None) if hpo else
                            (failed_cursor.best_trial_number if failed_cursor is not None else None),
            'phase': 'hpo' if hpo else failed_cursor.kind.value if failed_cursor is not None else 'setup',
            'exception_type': type(error).__name__, 'message': str(error),
            'sequence': failed_cursor.sequence if failed_cursor is not None else 0,
            'failed_utc': datetime.now(timezone(timedelta(0))).isoformat(),
        })
        # Before setup succeeds there is no Study/Invocation for a SegmentResult.
        # Preserve the original failure, but never permit a later retry.
        if failure_result is None:
            raise
        return failure_result()
