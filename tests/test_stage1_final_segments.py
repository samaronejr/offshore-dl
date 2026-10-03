"""Final-phase driver integration: every segment is a fresh interpreter."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from offshore_dl.evaluation.scalar_metric import JsonObject

COMMAND = [sys.executable, '-m', 'tests.stage1_final_segments_qa']
RECEIPTS: list[dict[str, object]] = []


def process(root: Path, *args: str | Path, expected: int = 0) -> JsonObject:
    command = COMMAND + ['--root', str(root), *map(str, args)]
    child = subprocess.run(command, check=False, capture_output=True, text=True, timeout=120,
                           env={**os.environ, 'MLFLOW_ALLOW_FILE_STORE': 'true'})
    RECEIPTS.append({'command': command, 'returncode': child.returncode,
                     'stdout': child.stdout, 'stderr': child.stderr})
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'processes.jsonl').open('a') as stream:
        _ = stream.write(json.dumps(RECEIPTS[-1]) + '\n')
    assert child.returncode == expected, child.stdout + child.stderr
    return cast(JsonObject, json.loads((root / 'receipt.json').read_bytes())) if expected == 0 else {'stdout': child.stdout, 'stderr': child.stderr}


@pytest.fixture(scope='module')
def reference(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp('final-segments-reference')
    receipt = process(root)
    assert receipt['outcome'] == 'COMPLETE'
    assert receipt['kind'] == 'PUBLISHED'
    return root


@pytest.mark.parametrize('boundary', ['HPO_DONE', 'FINAL_CV_FOLD_DONE:2',
                                     'FINAL_FIT_DONE', 'PREDICTED', 'RESULT_WRITTEN'])
def test_boundary_chain_equivalence_and_published_noop(tmp_path: Path, reference: Path, boundary: str):
    crash = boundary == 'RESULT_WRITTEN'
    first = process(tmp_path, '--crash' if crash else '--stop', boundary,
                    expected=86 if crash else 0)
    if not crash:
        assert first['outcome'] == 'PAUSED'
        assert not first['result_exists']
        assert not (tmp_path / 'FAILED.json').exists()
    else:
        assert (tmp_path / 'result.json').exists()
    extra = ['--refuse-fit'] if boundary in ('FINAL_FIT_DONE', 'PREDICTED', 'RESULT_WRITTEN') else []
    resumed = process(tmp_path, '--compare', reference / 'trace.json', *extra)
    assert resumed['outcome'] == 'COMPLETE'
    assert (tmp_path / 'trace.json').read_bytes() == (reference / 'trace.json').read_bytes()
    if extra:
        assert resumed['fit_calls'] == []
    final = process(tmp_path, '--refuse-fit', '--compare', reference / 'trace.json')
    assert final['outcome'] == 'COMPLETE'
    assert final['boundaries'] == []
    assert final['mtimes_before'] == final['mtimes_after']
    assert json.loads((tmp_path / 'STATE.json').read_bytes())['status'] == 'COMPLETE'


def test_repeated_crashes_and_stale_prediction_artifact(tmp_path: Path, reference: Path):
    process(tmp_path, '--crash', 'FINAL_CV_FOLD_DONE:2', expected=86)
    process(tmp_path, '--crash', 'RESULT_WRITTEN', expected=86)
    expected = (tmp_path / 'result.json').read_bytes()
    (tmp_path / 'result.json').write_text('{"partial":')
    resumed = process(tmp_path, '--refuse-fit', '--compare', reference / 'trace.json')
    assert resumed['fit_calls'] == []
    assert (tmp_path / 'result.json').read_bytes() == expected


def test_corrupt_final_model_refused_before_prediction(tmp_path: Path):
    paused = process(tmp_path, '--stop', 'FINAL_FIT_DONE')
    assert paused['outcome'] == 'PAUSED'
    latest = json.loads((tmp_path / 'LATEST').read_bytes())
    model = tmp_path / 'checkpoints' / f"{latest['sequence']:06d}" / 'final_model.pt'
    model.write_bytes(b'corrupt')
    child = process(tmp_path, '--refuse-fit', expected=1)
    assert 'checkpoint_corrupt' in str(child['stderr'])
    assert not (tmp_path / 'result.json').exists()
    assert json.loads((tmp_path / 'LATEST').read_bytes())['kind'] == 'FINAL_FIT_DONE'


def test_object_instance_ids_round_trip_without_refitting(tmp_path: Path):
    # Given a completed fit and the object-string IDs produced by governed 3W.
    process(tmp_path, '--stop', 'FINAL_FIT_DONE')
    # When prediction/publication resume without permission to fit again.
    resumed = process(tmp_path, '--refuse-fit', '--object-array-field', 'test_instance_ids')
    # Then all arrays round-trip without pickle or changes to numeric values.
    assert resumed['outcome'] == 'COMPLETE'
    assert resumed['fit_calls'] == []
    latest = json.loads((tmp_path / 'LATEST').read_bytes())
    checkpoint = tmp_path / 'checkpoints' / f"{latest['sequence']:06d}"
    predicted = pickle.loads((checkpoint / 'predicted.pkl').read_bytes())
    with np.load(checkpoint / 'predictions.npz', allow_pickle=False) as arrays:
        assert arrays['test_instance_ids'].dtype.kind == 'U'
        for key in arrays.files:
            expected = predicted.nested_result[key]
            np.testing.assert_array_equal(arrays[key], expected)
            if key != 'test_instance_ids':
                assert arrays[key].dtype == expected.dtype


def test_unexpected_object_predictions_still_fail_closed(tmp_path: Path):
    # Given a completed fit with an invalid object-typed numeric output.
    process(tmp_path, '--stop', 'FINAL_FIT_DONE')
    # When that output reaches the pickle-disabled checkpoint writer.
    resumed = process(tmp_path, '--refuse-fit', '--object-array-field', 'test_probabilities')
    # Then it is rejected, not silently stringified or saved with pickle.
    assert resumed['outcome'] == 'FAILED'
    assert resumed['fit_calls'] == []
    assert not (tmp_path / 'result.json').exists()
    assert json.loads((tmp_path / 'LATEST').read_bytes())['kind'] == 'FINAL_FIT_DONE'


def test_authorized_failed_finalization_recovers_without_any_fit(tmp_path: Path, monkeypatch):
    from offshore_dl.finalization_repair import activate_finalization_repair
    from offshore_dl.training.stage1_segment_lineage import validate_segment_lineage

    # Given a real legacy-writer failure after all HPO/CV/final training.
    failed = process(tmp_path, '--repair-flow', '--object-array-field', 'test_instance_ids',
                     '--legacy-id-serializer')
    assert failed['outcome'] == 'FAILED'
    latest = json.loads((tmp_path / 'LATEST').read_bytes())
    checkpoint = tmp_path / 'checkpoints' / f"{latest['sequence']:06d}"
    manifest = json.loads((checkpoint / 'manifest.json').read_bytes())
    old_receipt = next(p for p in (tmp_path / 'receipts').glob('segment-*.json')
                       if json.loads(p.read_bytes())['disposition'] == 'FAILED')
    originals = {p: p.read_bytes() for p in (tmp_path / 'checkpoints').rglob('*') if p.is_file()}
    old_receipt_bytes = old_receipt.read_bytes()
    latch_bytes = (tmp_path / 'FAILED.json').read_bytes()
    archive_path = 'history/serializer-failure/FAILED.json'
    record = {
        'schema': 'offshore_dl.finalization_repair', 'schema_version': 1,
        'owner_approval': {'owner': 'fixture', 'statement': 'Repair finalization only', 'approved': True},
        'campaign_id': 'fixture-campaign', 'campaign_roots': [str(tmp_path)],
        'action': 'finalization-only',
        'old_checkpoint': {k: latest[k] for k in ('sequence', 'manifest_sha256')},
        'old_identity': manifest['identity'],
        'new_identity': {**manifest['identity'], 'source_commit': 'c' * 40, 'source_tree': 'd' * 40},
        'failed_latch': {'sha256': 'sha256:' + hashlib.sha256(latch_bytes).hexdigest(),
                         'archive_path': archive_path},
        'failed_receipt': {'path': str(old_receipt.relative_to(tmp_path)),
                           'sha256': 'sha256:' + hashlib.sha256(old_receipt_bytes).hexdigest(),
                           'segment_id': json.loads(old_receipt_bytes)['segment_id']},
    }
    grant = tmp_path / 'operator-repair.json'
    grant.write_text(json.dumps(record))
    monkeypatch.setenv('FINALIZATION_REPAIR_PATH', str(grant))
    monkeypatch.setenv('FINALIZATION_REPAIR_SHA256', hashlib.sha256(grant.read_bytes()).hexdigest())
    with (tmp_path / '.segment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        activate_finalization_repair(tmp_path, 'fixture-campaign')
        state = json.loads((tmp_path / 'STATE.json').read_bytes())
        state['status'] = 'PAUSED'
        (tmp_path / 'STATE.json').write_text(json.dumps(state))

    # When a fresh process restores the final fit under the repaired source.
    recovered = process(tmp_path, '--repair-flow', '--repaired-source', '--refuse-fit',
                        '--object-array-field', 'test_instance_ids')

    # Then no training repeats and authentic FAILED history remains in lineage.
    assert recovered['outcome'] == 'COMPLETE'
    assert recovered['fit_calls'] == []
    assert old_receipt.read_bytes() == old_receipt_bytes
    assert (tmp_path / archive_path).read_bytes() == latch_bytes
    assert all(path.read_bytes() == content for path, content in originals.items())
    payload = json.loads((tmp_path / 'result.json').read_bytes())
    assert payload['effective_execution']['segmentation']['segments'][0]['disposition'] == 'FAILED'
    validate_segment_lineage(payload, tmp_path, 'fixture-campaign')
    # The publisher itself reads the payload back through parse_effective_execution
    # (stage1_final_phase.py, _publish). That reader takes no repair argument, so it
    # must consume the sibling metadata; when it did not, the authorized FAILED
    # segment was rejected as segmentation_disposition and publication died after
    # the science was already complete. This fixture publishes no config snapshot,
    # so the reader's field whitelist is the only complaint that may remain.
    from offshore_dl.evaluation.three_w_effective_execution import (
        parse_effective_execution,
    )
    from offshore_dl.evaluation.three_w_prediction_contract import (
        PredictionContractError,
    )
    with pytest.raises(PredictionContractError) as reader:
        parse_effective_execution(payload['effective_execution'])
    assert reader.value.code == 'fields'
    assert 'finalization_repair' not in reader.value.detail
    from offshore_dl.training.hpo_result_schema import ResultContractError
    monkeypatch.delenv('FINALIZATION_REPAIR_SHA256')
    with pytest.raises(ResultContractError) as rejected:
        validate_segment_lineage(payload, tmp_path, 'fixture-campaign')
    assert rejected.value.code == 'segmentation_repair'


def test_all_final_folds_deadline_admission_and_failure_latch(tmp_path: Path, reference: Path):
    for boundary in ['HPO_DONE', *[f'FINAL_CV_FOLD_DONE:{i}' for i in range(1, 6)]]:
        paused = process(tmp_path, '--deadline-at', boundary)
        assert paused['outcome'] == 'PAUSED'
        assert paused['pause_reason'] == 'deadline'
        assert paused['fit_calls'] == []
        assert not (tmp_path / 'result.json').exists()
        assert not (tmp_path / 'FAILED.json').exists()
    resumed = process(tmp_path, '--compare', reference / 'trace.json')
    assert resumed['outcome'] == 'COMPLETE'
    latest = json.loads((tmp_path / 'LATEST').read_bytes())
    checkpoint = tmp_path / 'checkpoints' / f"{latest['sequence']:06d}"
    assert all((checkpoint / name).is_file() for name in [
        'final_folds.pkl', 'final_model.pt', 'final_fit_state.pkl',
        'predictions.npz', 'test_metrics.json', 'publication.json', 'rng.pkl', 'sampler.pkl'])
    timing = json.loads((checkpoint / 'admission.json').read_bytes())
    assert timing['last_final_fold'] > 0 and timing['last_final_fit'] > 0

    failed_root = tmp_path / 'failed'
    failed = process(failed_root, '--raise-at', 'FINAL_CV_FOLD_DONE:2')
    assert failed['outcome'] == 'FAILED'
    assert not failed['result_exists']
    latch = json.loads((failed_root / 'FAILED.json').read_bytes())
    assert latch['exception_type'] == 'RuntimeError'
    assert latch['phase'] == 'FINAL_CV_FOLD_DONE'
    refused = process(failed_root, expected=1)
    assert 'claim_failed' in str(refused['stderr'])
