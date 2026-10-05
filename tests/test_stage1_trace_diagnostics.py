from __future__ import annotations

import hashlib
import json
from inspect import unwrap
from pathlib import Path

import pytest

from tests import test_stage1_trial_segments as fixture_tests


def test_frozen_trace_refusal_keeps_exact_diagnostic_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    trace = b'{"controlled_synthetic_mismatch":true}\n'
    nested = b'{"controlled_synthetic_nested_result":1}\n'
    (tmp_path / 'trace.json').write_bytes(trace)
    (tmp_path / 'campaign').mkdir()
    (tmp_path / 'campaign' / 'nested_result.json').write_bytes(nested)

    class RootFactory:
        def mktemp(self, _name: str) -> Path:
            return tmp_path

    def completed_synthetic_process(_root: Path, *, mode: str) -> tuple[int, str]:
        assert mode == 'plain'
        return 0, 'controlled synthetic output'

    monkeypatch.setattr(fixture_tests, 'fixture_process', completed_synthetic_process)
    uninterrupted = unwrap(fixture_tests.uninterrupted_plain)(RootFactory())
    assert uninterrupted.trace_bytes == trace
    with pytest.raises(AssertionError) as caught:
        fixture_tests.test_frozen_reference_trace_agreement(uninterrupted)
    diagnostic, _end = json.JSONDecoder().raw_decode(str(caught.value))
    assert diagnostic['kind'] == 'stage1_frozen_trace_mismatch'
    assert diagnostic['trace_utf8'].encode('utf-8') == trace
    assert diagnostic['nested_result_utf8'].encode('utf-8') == nested
    assert diagnostic['trace_sha256'] == hashlib.sha256(trace).hexdigest()
    assert diagnostic['nested_result_sha256'] == hashlib.sha256(nested).hexdigest()
    assert diagnostic['child_invocation_binding']['actual_failing_child_runtime_observed'] is False
