"""Task 7: real subprocess replay plus focused lifecycle fault injection."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import optuna
import pytest
import torch

from offshore_dl.training import stage1_segments as segments
from offshore_dl.training.stage1_checkpoints import (
    CheckpointIdentity,
    CheckpointKind,
    read_latest,
)
from offshore_dl.training.stage1_claim_contract import (
    Stage1ClaimError,
    Stage1StudyContract,
)
from offshore_dl.training.stage1_trial_accounting import inspect_stage1_study
from tests.stage1_fixture.fixture import make_cfg

REPO = Path(__file__).resolve().parents[1]
COMMAND = [sys.executable, 'tests/stage1_fixture/run_fixture.py']
RECEIPTS: list[dict[str, object]] = []
FROZEN_REFERENCE_SHA256 = '0d1312c2ecbe927580ebf6e76196c3aa0a645e2e89329de755f1c02d0bdf311a'


@dataclass(frozen=True)
class PlainRun:
    root: Path
    trace_bytes: bytes


def fixture_process(root, *, stop=None, env=None, kill_trial=None, mode='segmented',
                    kill_signal=signal.SIGKILL):
    command = COMMAND + ['--mode', mode, '--storage-dir', str(root / 'storage'),
                         '--campaign-root', str(root / 'campaign'), '--trace-out', str(root / 'trace.json')]
    if stop:
        command += ['--stop-after', stop]
    environment = {**os.environ, **(env or {})}
    if kill_trial is None:
        process = subprocess.run(command, check=False, cwd=REPO, env=environment, capture_output=True,
                                 text=True, timeout=120)
        code, stdout, stderr = process.returncode, process.stdout, process.stderr
    else:
        # Subscribe to stdout before waiting for the exact checkpoint-independent
        # ask sentinel. A worker blocks on pipe reads, never polls or sleeps.
        process = subprocess.Popen(command, cwd=REPO, env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        lines = []
        def consume():
            assert process.stdout is not None
            for line in process.stdout:
                lines.append(line)
                if line.strip() == f'STAGE1_SEGMENT_ASKED trial={kill_trial}':
                    process.send_signal(kill_signal)
            return process.wait(timeout=10)
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(consume)
                try:
                    code = future.result(timeout=120)
                except BaseException:
                    process.kill()
                    process.wait(timeout=10)
                    raise
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
        stdout, stderr = ''.join(lines), ''
    receipt: dict[str, object] = {'command': command, 'environment_overrides': env or {}, 'returncode': code,
               'stdout': stdout, 'stderr': stderr, 'kill_trial': kill_trial,
               'signal': None if kill_trial is None else int(kill_signal)}
    RECEIPTS.append(receipt)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'subprocess-receipts.jsonl').open('a') as stream:
        stream.write(json.dumps(receipt) + '\n')
    return code, stdout + stderr


def trial_section(root):
    trace = json.loads((root / 'trace.json').read_bytes())
    return {'trials': trace['trials'], 'best_trial': trace['best_trial']}


def canonical_section(section):
    return json.dumps(section, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _plain_trace_failure_detail(root: Path, trace_bytes: bytes) -> str:
    nested_path = root / 'campaign' / 'nested_result.json'
    nested_bytes = nested_path.read_bytes() if nested_path.is_file() else None
    cpuinfo = Path('/proc/cpuinfo')
    cpu_models = sorted({line.partition(':')[2].strip() for line in cpuinfo.read_text().splitlines()
                         if line.startswith('model name')}) if cpuinfo.is_file() else []
    return json.dumps({
        'kind': 'stage1_frozen_trace_mismatch',
        'trace_sha256': hashlib.sha256(trace_bytes).hexdigest(),
        'trace_utf8': trace_bytes.decode('utf-8'),
        'nested_result_sha256': None if nested_bytes is None else hashlib.sha256(nested_bytes).hexdigest(),
        'nested_result_utf8': None if nested_bytes is None else nested_bytes.decode('utf-8'),
        'parent_runtime': {
            'executable': sys.executable,
            'interpreter_sha256': hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
            'python': sys.version,
            'platform': platform.platform(),
            'machine': platform.machine(),
            'cpu_models': cpu_models,
            'packages': {name: version(name) for name in ('torch', 'numpy', 'optuna', 'scipy', 'scikit-learn')},
            'torch_cpu_capability': torch.backends.cpu.get_cpu_capability(),
            'torch_threads': torch.get_num_threads(),
            'torch_build_configuration': torch.__config__.show(),
        },
        'child_invocation_binding': {
            'command_prefix': COMMAND,
            'fixture_runner_sha256': hashlib.sha256((REPO / COMMAND[1]).read_bytes()).hexdigest(),
            'actual_failing_child_runtime_observed': False,
        },
        'segment_source_sha256': hashlib.sha256(Path(segments.__file__).read_bytes()).hexdigest(),
    }, sort_keys=True, allow_nan=False)


@pytest.fixture(scope='module')
def uninterrupted_plain(tmp_path_factory: pytest.TempPathFactory) -> PlainRun:
    root = tmp_path_factory.mktemp('segments-plain')
    code, output = fixture_process(root, mode='plain')
    assert code == 0, output
    return PlainRun(root, (root / 'trace.json').read_bytes())


@pytest.fixture
def plain(uninterrupted_plain: PlainRun) -> dict[str, object]:
    # Parse immutable bytes separately for each replay case; resumed runs own
    # their output roots and cannot modify another case's reference objects.
    trace = json.loads(uninterrupted_plain.trace_bytes)
    return {'trials': trace['trials'], 'best_trial': trace['best_trial']}


def test_frozen_reference_trace_agreement(uninterrupted_plain: PlainRun) -> None:
    assert hashlib.sha256(uninterrupted_plain.trace_bytes).hexdigest() == (
        FROZEN_REFERENCE_SHA256), _plain_trace_failure_detail(
            uninterrupted_plain.root, uninterrupted_plain.trace_bytes)


def test_a_b_multisegment_and_sigkill(tmp_path, plain):
    for stop in ['TRIAL_DONE:5', 'FOLD_DONE:9:2', 'TRIAL_DONE:11']:
        code, output = fixture_process(tmp_path, stop=stop)
        assert code == 0 and 'PAUSED' in output, output
    code, output = fixture_process(tmp_path, kill_trial=12)
    assert code == -signal.SIGKILL, output
    for stop in ['FOLD_DONE:17:3', 'TRIAL_DONE:24', None]:
        code, output = fixture_process(tmp_path, stop=stop)
        assert code == 0, output
    actual = trial_section(tmp_path)
    assert canonical_section(actual) == canonical_section(plain)
    assert len(actual['trials']) == 30
    assert not any(t['state'] == 'RUNNING' for t in actual['trials'])
    print('IDENTICAL: multi-segment trials, best trial, SIGKILL replay')
    # (f) Completed campaigns do not allocate again.
    code, output = fixture_process(tmp_path)
    assert code == 0 and 'STAGE1_SEGMENT_ASKED' not in output, output
    assert canonical_section(trial_section(tmp_path)) == canonical_section(plain)


def test_c_tell_checkpoint_crash(tmp_path, plain):
    code, output = fixture_process(tmp_path, env={'STAGE1_FIXTURE_CRASH_AFTER_TELL': '12'})
    assert code == 86, output
    code, output = fixture_process(tmp_path)
    assert code == 0, output
    assert canonical_section(trial_section(tmp_path)) == canonical_section(plain)


def test_d_pruned_resume_and_l_last_fold(tmp_path, plain):
    # All seven fixed-fixture pruned trials prune at fold 0: no active
    # pre-prune FOLD_DONE exists. Exercise their preceding durable boundary
    # here; test_d_later_fold_native_prune covers an active pre-prune prefix.
    assert all(len(t['intermediate_values']) == 1 for t in plain['trials'] if t['state'] == 'PRUNED')
    stop = 'FOLD_DONE:4:4'
    code, output = fixture_process(tmp_path, stop=stop)
    assert code == 0 and 'PAUSED' in output, output
    code, output = fixture_process(tmp_path, stop='FOLD_DONE:28:4')
    assert code == 0 and 'PAUSED' in output, output
    code, output = fixture_process(tmp_path)
    assert code == 0, output
    assert 'STAGE1_SEGMENT_FOLD trial=28' not in output
    assert canonical_section(trial_section(tmp_path)) == canonical_section(plain)


def test_e_numeric_failure_latched(tmp_path):
    code, output = fixture_process(tmp_path, env={'STAGE1_FIXTURE_NAN_TRIAL': '3'})
    assert code == 1, output
    failure = json.loads((tmp_path / 'campaign/FAILED.json').read_bytes())
    assert failure['trial_number'] == 3
    assert failure['exception_type'] == 'NumericHealthError'
    latest = json.loads((tmp_path / 'campaign/LATEST').read_bytes())
    assert latest['kind'] == 'TRIAL_DONE'
    trace = json.loads((tmp_path / 'trace.json').read_bytes())
    assert [(t['number'], t['state']) for t in trace['trials']] == [
        (0, 'COMPLETE'), (1, 'COMPLETE'), (2, 'COMPLETE'), (3, 'FAIL')]
    code, output = fixture_process(tmp_path)
    assert code == 1 and 'claim_failed' in output, output
    assert 'STAGE1_SEGMENT_ASKED' not in output


class Objective:
    def __init__(self, cfg, request):
        self.base_cfg = cfg
        self.request = request
        self.calls = []
        self.stop_midfold = False
        self.advance_clock: Callable[[], None] | None = None

    def __call__(self, trial, *, resume=None):
        x = trial.suggest_float('x', 0, 1)
        results = list(resume.completed_fold_results) if resume else []
        for fold in range(len(results), 5):
            self.calls.append((trial.number, fold))
            value = x + random.random()
            results.append({'metrics': {'val_loss': value}})
            trial.report(value, fold)
            if self.stop_midfold:
                self.request.stop_event.set()
            if self.advance_clock:
                self.advance_clock()
            if resume and resume.fold_checkpoint:
                resume.fold_checkpoint(fold, results)
        return sum(r['metrics']['val_loss'] for r in results) / 5


def setup(tmp_path):
    root = tmp_path / 'campaign'
    root.mkdir()
    db = tmp_path / 'study.db'
    cfg = make_cfg(f'sqlite:///{db}')
    identity = CheckpointIdentity('fixture', 'fixture', 'sha256:' + 'a'*64,
        'sha256:' + 'b'*64, 'unit', optuna.__version__, str(torch.__version__),
        platform.python_version(), 0)
    request = segments.SegmentRequest(root, 'segment-1', 'local', time.monotonic()+100000,
        max_segments=100, stop_event=threading.Event(), identity=identity,
        reserve_seconds=0, first_unit_reserve_seconds=100)
    objective = Objective(cfg, request)
    contract = Stage1StudyContract.create('unit', identity.config_sha256)
    def run(req=request):
        objective.request = req
        return segments.run_segmented_stage1('unit', db, cfg, objective, contract, req)
    return request, objective, contract, run


def test_g_authenticated_running(tmp_path):
    request, objective, contract, run = setup(tmp_path)
    objective.stop_midfold = True
    result = run()
    loaded = read_latest(request.campaign_root, request.identity)
    assert loaded is not None
    plan = inspect_stage1_study(result.study, contract,
                               authenticated_running_trial_id=loaded.cursor.trial_id)
    assert plan.terminal_global_count == 0
    for trial_id in [None, 999]:
        with pytest.raises(Stage1ClaimError, match='transient_trial'):
            inspect_stage1_study(result.study, contract, authenticated_running_trial_id=trial_id)


def test_h_admission_and_midfold_stop(tmp_path, monkeypatch):
    request, objective, _, run = setup(tmp_path)
    monkeypatch.setattr(segments.time, 'monotonic', lambda: 1000.)
    result = run(replace(request, deadline_monotonic=1010))
    assert result.outcome == segments.SegmentOutcome.PAUSED and not objective.calls
    objective.stop_midfold = True
    result = run(replace(request, deadline_monotonic=100000))
    assert result.outcome == segments.SegmentOutcome.PAUSED
    assert objective.calls == [(0, 0)]
    request.stop_event.clear()
    objective.stop_midfold = False
    objective.advance_clock = lambda: monkeypatch.setattr(segments.time, 'monotonic', lambda: 99995.)
    result = run(replace(request, deadline_monotonic=100000))
    assert result.outcome == segments.SegmentOutcome.PAUSED
    assert objective.calls == [(0, 0), (0, 1)]


def test_i_trial_boundary(tmp_path):
    request, objective, _, run = setup(tmp_path)
    objective.stop_midfold = True
    result = run(replace(request, checkpoint_boundary='trial'))
    assert result.outcome == segments.SegmentOutcome.PAUSED
    assert objective.calls == [(0, fold) for fold in range(5)]
    cursors = [json.loads(p.read_bytes()) for p in request.campaign_root.glob('checkpoints/*/cursor.json')]
    assert {c['kind'] for c in cursors} == {'TRIAL_DONE'}


def test_j_failed_latch_before_ask(tmp_path, monkeypatch):
    request, objective, _, run = setup(tmp_path)
    (request.campaign_root / 'FAILED.json').write_text('{}')
    monkeypatch.setattr(optuna.Study, 'ask', lambda *_: pytest.fail('asked despite failure latch'))
    with pytest.raises(Stage1ClaimError, match='claim_failed'):
        run()
    assert not objective.calls


def test_objective_claim_error_latches_before_fail_and_blocks_restart(tmp_path, monkeypatch):
    request, objective, _, run = setup(tmp_path)
    error = Stage1ClaimError('objective_health', 'objective rejected scientific state')
    original_tell = optuna.Study.tell
    tell_latches = []
    def checked_tell(study, trial, *args, **kwargs):
        tell_latches.append(json.loads((request.campaign_root / 'FAILED.json').read_bytes()))
        return original_tell(study, trial, *args, **kwargs)
    def reject(self, trial, *, resume=None):
        self.calls.append((trial.number, 0))
        raise error
    monkeypatch.setattr(Objective, '__call__', reject)
    monkeypatch.setattr(optuna.Study, 'tell', checked_tell)
    started = datetime.now(timezone(timedelta(0)))
    caught = None
    result = None
    try:
        result = run()
    except Stage1ClaimError as escaped:
        caught = escaped
    latch_path = request.campaign_root / 'FAILED.json'
    assert latch_path.exists(), f'objective exception escaped without latch: {caught!r}'
    latch = json.loads(latch_path.read_bytes())
    assert latch == {
        'trial_number': 0, 'phase': 'hpo', 'exception_type': 'Stage1ClaimError',
        'message': str(error), 'sequence': 0, 'failed_utc': latch['failed_utc'],
    }
    assert started <= datetime.fromisoformat(latch['failed_utc']) <= datetime.now(timezone(timedelta(0)))
    assert tell_latches == [latch]
    assert caught is None and result is not None
    assert result.outcome == segments.SegmentOutcome.FAILED
    assert [(t.number, t.state.name) for t in result.study.trials] == [(0, 'FAIL')]
    loaded = read_latest(request.campaign_root, request.identity)
    assert loaded is not None and loaded.cursor.kind == CheckpointKind.TRIAL_DONE
    assert loaded.cursor.terminal_trial_numbers == [0]
    assert loaded.cursor.sequence > latch['sequence']
    ask_calls = []
    def forbidden_ask(*args, **kwargs):
        ask_calls.append((args, kwargs))
        pytest.fail('asked despite objective failure latch')
    monkeypatch.setattr(optuna.Study, 'ask', forbidden_ask)
    with pytest.raises(Stage1ClaimError) as refusal:
        run()
    assert refusal.value.code == 'claim_failed'
    assert ask_calls == [] and objective.calls == [(0, 0)]


def test_k_rng_guard_and_replay(tmp_path, monkeypatch):
    _request, objective, _, run = setup(tmp_path)
    expected_rng = random.Random()
    expected_rng.setstate(random.getstate())
    original = optuna.Study.ask
    def perturbed(study, *args, **kwargs):
        random.random()
        return original(study, *args, **kwargs)
    monkeypatch.setattr(optuna.Study, 'ask', perturbed)
    result = run()
    assert result.outcome == segments.SegmentOutcome.PAUSED
    assert result.pause is not None
    assert result.pause.reason == 'rng_perturbed' and not objective.calls
    monkeypatch.setattr(optuna.Study, 'ask', original)
    objective.stop_midfold = True
    result = run()
    assert objective.calls == [(0, 0)]
    assert len(result.study.trials) == 1
    trial = result.study.trials[0]
    assert trial.intermediate_values[0] == trial.params['x'] + expected_rng.random()


def test_malformed_checkpoint_and_foreign_identity(tmp_path):
    from scripts.run_optuna_hpo import run_segment_cli_lifecycle

    # Operational rejections preserve the committed prefix and permit repair.
    for code in ('checkpoint_identity', 'checkpoint_corrupt'):
        case = tmp_path / code
        case.mkdir()
        request, objective, _, run = setup(case)
        objective.stop_midfold = True
        # Seed through the real lifecycle: a bare driver checkpoint has no
        # admission/completion receipt and must not be adopted by the CLI.
        assert run_segment_cli_lifecycle(request, run, started=time.monotonic()) == 0
        loaded = read_latest(request.campaign_root, request.identity)
        assert loaded is not None
        rng_path = loaded.path / 'rng.pkl'
        original_rng = rng_path.read_bytes()
        latest = (request.campaign_root / 'LATEST').read_bytes()
        calls = list(objective.calls)
        rejected_request = request
        if code == 'checkpoint_identity':
            rejected_request = replace(request, identity=replace(request.identity, source_tree='foreign'))
        else:
            rng_path.write_bytes(b'corrupt')
        with pytest.raises(Stage1ClaimError, match=code):
            run(rejected_request)
        assert not (request.campaign_root / 'FAILED.json').exists()
        assert objective.calls == calls
        assert (request.campaign_root / 'LATEST').read_bytes() == latest

        # Exercise the production process disposition, not a copied exit map.
        child = subprocess.run([sys.executable, '-c', '''
import json
from pathlib import Path
import sys
import threading
import time
from scripts.run_optuna_hpo import run_segment_cli_lifecycle
from offshore_dl.training.stage1_checkpoints import CheckpointIdentity
from offshore_dl.training.stage1_segments import SegmentRequest
request = SegmentRequest(Path(sys.argv[1]), 'rejected', 'local',
    time.monotonic() + 100000, 100, threading.Event(),
    CheckpointIdentity.from_json(json.loads(sys.argv[2])))
def forbidden():
    raise AssertionError('rejected checkpoint admitted execution')
raise SystemExit(run_segment_cli_lifecycle(request, forbidden, started=time.monotonic()))
''', str(request.campaign_root), json.dumps(rejected_request.identity.to_json())],
            check=False, cwd=REPO, env={**os.environ, 'MLFLOW_ALLOW_FILE_STORE': 'true'},
            capture_output=True, text=True, timeout=120)
        assert child.returncode == 4, child.stdout + child.stderr
        receipt, = (request.campaign_root / 'receipts').glob('*-rejected.json')
        disposition = json.loads(receipt.read_bytes())
        assert disposition['disposition'] == 'REJECTED'
        assert disposition['exit_code'] == 4
        assert disposition['error'].split(':', 1)[0] == code
        assert json.loads((request.campaign_root / 'STATE.json').read_bytes())['status'] == 'REJECTED'
        assert not (request.campaign_root / 'FAILED.json').exists()
        assert (request.campaign_root / 'LATEST').read_bytes() == latest

        # Restore the exact authenticated bytes or use the original identity.
        if code == 'checkpoint_corrupt':
            rng_path.write_bytes(original_rng)
        request.stop_event.clear()
        recovered_request = replace(request, segment_id='recovered')
        assert run_segment_cli_lifecycle(recovered_request, lambda run=run, recovered_request=recovered_request: run(recovered_request),
                                         started=time.monotonic()) == 0
        assert objective.calls == calls + [(0, 1)]
        recovered = read_latest(request.campaign_root, request.identity)
        assert recovered is not None
        assert recovered.cursor.sequence > loaded.cursor.sequence
        assert recovered.cursor.trial_number == 0 and recovered.cursor.next_fold == 2
        assert json.loads((request.campaign_root / 'STATE.json').read_bytes())['status'] == 'PAUSED'
        assert not (request.campaign_root / 'FAILED.json').exists()


def test_d_later_fold_native_prune(tmp_path):
    """Real objective/training and native pruning resume in a fresh interpreter."""
    def process(root, *, stop=False):
        command = [sys.executable, '-m',
                   'tests.stage1_fixture.run_later_prune', '--root', str(root)]
        if stop:
            command.append('--stop')
        child = subprocess.run(command, check=False, cwd=REPO, env=os.environ.copy(),
                               capture_output=True, text=True, timeout=120)
        receipt: dict[str, object] = {'command': command, 'returncode': child.returncode,
                   'stdout': child.stdout, 'stderr': child.stderr}
        RECEIPTS.append(receipt)
        with (tmp_path / 'later-prune-receipts.jsonl').open('a') as stream:
            stream.write(json.dumps(receipt) + '\n')
        assert child.returncode == 0, child.stdout + child.stderr
        return json.loads((root / 'receipt.json').read_bytes())

    reference_root, split_root = tmp_path / 'reference', tmp_path / 'split'
    reference = process(reference_root)
    paused = process(split_root, stop=True)
    assert paused['outcome'] == 'PAUSED'
    assert paused['cursor']['kind'] == 'FOLD_DONE'
    assert paused['cursor']['trial_number'] == 5 and paused['cursor']['next_fold'] == 2
    assert paused['trials'][5]['state'] == 'RUNNING'
    assert list(paused['trials'][5]['intermediate_values']) == ['0', '1']
    resumed = process(split_root)
    assert reference['outcome'] == resumed['outcome'] == 'HPO_DONE'
    assert resumed['pid'] != paused['pid']
    assert resumed['restored_sequence'] == paused['cursor']['sequence']
    assert resumed['reconstructed_trials'] == [5]
    assert resumed['sampler_restores'] == resumed['database_restores'] == 1
    assert resumed['rng_restores'] >= 1
    assert resumed['folds'][0] == [5, 2]
    assert resumed['asks'][0] == 6 and 5 not in resumed['asks']
    assert resumed['trials'] == reference['trials']
    trial = resumed['trials'][5]
    assert trial['state'] == 'PRUNED'
    assert list(trial['intermediate_values']) == ['0', '1', '2']
    assert len(resumed['trials']) == 30
    assert all(t['state'] in ('COMPLETE', 'PRUNED') for t in resumed['trials'])
    print('LATER_PRUNE_SUBPROCESS ' + json.dumps({
        'paused_pid': paused['pid'], 'resumed_pid': resumed['pid'],
        'restored_sequence': resumed['restored_sequence'], 'trial': trial,
        'trace_sha256': hashlib.sha256(canonical_section(resumed['trials'])).hexdigest(),
    }, sort_keys=True))


def test_fresh_factory_and_best_trial_invariant(tmp_path, monkeypatch):
    from omegaconf import OmegaConf

    from offshore_dl.campaigns.pin_conventions import digest_of_text
    from offshore_dl.training import optuna_utils
    from offshore_dl.training.stage1_trial_accounting import Stage1OptimizationRequest
    request, objective, _, _ = setup(tmp_path)
    config_yaml = OmegaConf.to_yaml(objective.base_cfg, resolve=True, sort_keys=True)
    request = replace(request, identity=replace(request.identity,
                                               config_sha256=digest_of_text(config_yaml)))
    original_factory = optuna_utils.create_study
    flags = []
    def factory(*args, **kwargs):
        flags.append(kwargs['load_if_exists'])
        return original_factory(*args, **kwargs)
    monkeypatch.setattr(optuna_utils, 'create_study', factory)
    # Use the real objective metric schema in run_hpo, not a mocked HpoResult.
    from tests.test_stage1_trial_accounting import _complete_objective
    class Complete:
        base_cfg = objective.base_cfg
        def __call__(self, trial, *, resume=None):
            return _complete_objective(trial)
    monkeypatch.setattr(optuna_utils, 'OptunaObjective', lambda **_: Complete())
    def run():
        return optuna_utils.run_hpo(model_class=object, dataset=(), cv_strategy=(),
            cfg=objective.base_cfg, model_kwargs={}, n_trials=30, study_name='unit',
            stage1_claim=Stage1OptimizationRequest(str(objective.base_cfg.optuna.storage),
                config_yaml, 30, False), segment=request)
    result = run()
    assert flags == [False]
    original_best = optuna.Study.best_trial.fget
    assert original_best is not None
    def mismatched(study):
        best = original_best(study)
        best.number = 999
        return best
    monkeypatch.setattr(optuna.Study, 'best_trial', property(mismatched))
    with pytest.raises(Stage1ClaimError, match='best_trial_mismatch'):
        run()
    assert result['n_trials_total'] == 30


def test_pruned_fold_duration_is_admitted_in_next_segment(tmp_path, monkeypatch):
    request, ordinary, contract, _ = setup(tmp_path)
    clock = [0.0]
    monkeypatch.setattr(segments.time, 'monotonic', lambda: clock[0])
    class Pruned:
        base_cfg = ordinary.base_cfg
        def __call__(self, trial, *, resume=None):
            trial.suggest_float('x', 0, 1)
            clock[0] = 20.0
            trial.report(1.0, 0)
            request.stop_event.set()
            raise optuna.TrialPruned()
    result = segments.run_segmented_stage1('unit', tmp_path / 'study.db',
        ordinary.base_cfg, Pruned(), contract, request)
    assert result.outcome == segments.SegmentOutcome.PAUSED
    loaded = read_latest(request.campaign_root, request.identity)
    assert loaded is not None
    timing = json.loads((loaded.path / 'admission.json').read_bytes())
    assert timing['max_campaign_fold'] == timing['max_trial_fold'] == 20.0


def test_resume_admission_uses_duration_of_latest_checkpoint(tmp_path, monkeypatch):
    request, objective, _, run = setup(tmp_path)
    clock = [0.0]
    monkeypatch.setattr(segments.time, 'monotonic', lambda: clock[0])
    original_write = segments.write_checkpoint
    def measured_write(root, cursor, *args, **kwargs):
        result = original_write(root, cursor, *args, **kwargs)
        clock[0] += 9.0 if cursor.kind == CheckpointKind.FOLD_DONE else 1.0
        return result
    monkeypatch.setattr(segments, 'write_checkpoint', measured_write)
    def completed_fold():
        clock[0] += 10.0
    objective.advance_clock = completed_fold
    objective.stop_midfold = True
    assert run().outcome == segments.SegmentOutcome.PAUSED
    assert objective.calls == [(0, 0)]
    objective.stop_midfold = False
    request.stop_event.clear()
    result = run(replace(request, deadline_monotonic=clock[0] + 15.0))
    # 1.25 * 10 + 9 = 21.5 seconds is required. Reusing the preceding
    # checkpoint's 1 second duration would incorrectly start a second fold.
    assert result.outcome == segments.SegmentOutcome.PAUSED
    assert objective.calls == [(0, 0)]
