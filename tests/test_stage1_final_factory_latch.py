"""Factory setup shares the final failure latch, but not for resumable pauses."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

COMMAND = [sys.executable, '-m', 'tests.stage1_factory_latch_qa']


def process(root: Path, fault: str = 'none') -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*COMMAND, '--root', str(root), '--factory-fault', fault],
        check=False, capture_output=True, text=True, timeout=120,
        env={**os.environ, 'MLFLOW_ALLOW_FILE_STORE': 'true'},
    )


def protected_files(root: Path) -> dict[str, tuple[str, int]]:
    paths = [*root.joinpath('checkpoints').rglob('*'),
             *root.glob('result*'), *root.glob('summary*'),
             root / 'STATE.json', root / 'LATEST', root / 'CHECKPOINT_TIMING.json']
    return {str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in paths if p.is_file()}


@pytest.mark.parametrize('exception_type', ['RuntimeError', 'ValueError', 'KeyboardInterrupt'])
def test_final_input_factory_failure_latches_before_retry(tmp_path: Path, exception_type: str):
    started = datetime.now(timezone(timedelta(0)))
    child = process(tmp_path, exception_type)
    latch_path = tmp_path / 'FAILED.json'
    assert latch_path.exists(), child.stdout + child.stderr
    assert child.returncode == 0, child.stdout + child.stderr
    receipt = json.loads((tmp_path / 'receipt.json').read_bytes())
    assert receipt['outcome'] == 'FAILED'
    assert receipt['kind'] == 'HPO_DONE'
    assert receipt['fit_calls'] == []
    assert not receipt['result_exists']
    latch = json.loads(latch_path.read_bytes())
    latest = json.loads((tmp_path / 'LATEST').read_bytes())
    cursor = json.loads((tmp_path / 'checkpoints' / f"{latest['sequence']:06d}" / 'cursor.json').read_bytes())
    timestamp = datetime.fromisoformat(latch.pop('failed_utc'))
    assert timestamp.tzinfo == timezone(timedelta(0))
    assert started <= timestamp <= datetime.now(timezone(timedelta(0)))
    assert latch == {
        'trial_number': cursor['best_trial_number'], 'phase': 'HPO_DONE',
        'exception_type': exception_type, 'message': 'injected_factory_failure',
        'sequence': latest['sequence'],
    }
    assert not (tmp_path / 'result.json').exists()
    state = tmp_path / 'STATE.json'
    assert not state.exists() or json.loads(state.read_bytes())['status'] != 'COMPLETE'
    before = protected_files(tmp_path)
    work_before = (tmp_path / 'factory-work.jsonl').read_bytes()
    assert work_before.decode().splitlines().count('factory') == 1
    assert 'run_stage1_final_phase' not in work_before.decode().splitlines()
    refused = process(tmp_path)
    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert 'claim_failed' in refused.stderr
    # No checkpoint read, DB restore, factory retry, or final-phase execution.
    assert (tmp_path / 'factory-work.jsonl').read_bytes() == work_before
    assert protected_files(tmp_path) == before
    assert not (tmp_path / 'result.json').exists()


@pytest.mark.parametrize('fault', ['SegmentPause', 'stop_event'])
def test_final_input_factory_pause_resumes_without_latch(tmp_path: Path, fault: str):
    child = process(tmp_path, fault)
    assert child.returncode == 0, child.stdout + child.stderr
    receipt = json.loads((tmp_path / 'receipt.json').read_bytes())
    assert receipt['outcome'] == 'PAUSED'
    assert receipt['kind'] == 'HPO_DONE'
    assert receipt['pause_reason'] == 'stop_requested'
    assert receipt['fit_calls'] == []
    assert not receipt['result_exists']
    assert not (tmp_path / 'FAILED.json').exists()
    resumed = process(tmp_path)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert json.loads((tmp_path / 'receipt.json').read_bytes())['outcome'] == 'COMPLETE'
    assert not (tmp_path / 'FAILED.json').exists()
    before = protected_files(tmp_path)
    work_before = (tmp_path / 'factory-work.jsonl').read_text().splitlines()
    # Even a broken factory must not be invoked after the PUBLISHED commit.
    noop = process(tmp_path, 'RuntimeError')
    assert noop.returncode == 0, noop.stdout + noop.stderr
    assert protected_files(tmp_path) == before
    after = (tmp_path / 'factory-work.jsonl').read_text().splitlines()
    assert after.count('factory') == work_before.count('factory')
    assert after.count('run_stage1_final_phase') == work_before.count('run_stage1_final_phase')
    assert json.loads((tmp_path / 'receipt.json').read_bytes())['outcome'] == 'COMPLETE'
    assert not (tmp_path / 'FAILED.json').exists()
