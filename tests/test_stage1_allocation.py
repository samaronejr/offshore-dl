"""Host scheduler lookup; the container receives epochs and needs no client."""
import subprocess

import pytest

from scripts.lib import stage1_allocation as allocation


@pytest.mark.parametrize('start,end', [(None, None), ('100', None), (None, '1000')])
def test_host_lookup_preserves_exported_endpoint(monkeypatch, start, end):
    monkeypatch.setenv('SLURM_JOB_ID', '101')
    for name, value in [('SLURM_JOB_START_TIME', start), ('SLURM_JOB_END_TIME', end)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    # Deliberately different endpoints prove supplied exports are retained.
    def query(argv, **kwargs):
        assert argv == ['scontrol', 'show', 'job', '101']
        assert kwargs == {"capture_output": True, "text": True, "check": True, "timeout": 10}
        return subprocess.CompletedProcess(argv, 0,
            'StartTime=1970-01-01T00:03:20+00:00 EndTime=1970-01-01T00:33:20+00:00', '')
    monkeypatch.setattr(allocation.subprocess, 'run', query)
    assert allocation.allocation_endpoints() == (100 if start else 200, 1000 if end else 2000)


@pytest.mark.parametrize('output', ['', 'StartTime=Unknown EndTime=Unknown',
                                    'StartTime=1970-01-01T00:00:00+00:00'])
def test_invalid_scheduler_endpoints_refuse(monkeypatch, output):
    monkeypatch.setenv('SLURM_JOB_ID', '101')
    monkeypatch.delenv('SLURM_JOB_START_TIME', raising=False)
    monkeypatch.delenv('SLURM_JOB_END_TIME', raising=False)
    monkeypatch.setattr(allocation.subprocess, 'run', lambda *a, **kw:
                        subprocess.CompletedProcess(a, 0, output, ''))
    with pytest.raises(ValueError, match='host scontrol'):
        allocation.allocation_endpoints()


@pytest.mark.parametrize('error', [FileNotFoundError('scontrol'),
    subprocess.CalledProcessError(1, ['scontrol']), subprocess.TimeoutExpired(['scontrol'], 10)])
def test_host_lookup_failure_refuses(monkeypatch, error):
    monkeypatch.setenv('SLURM_JOB_ID', '101')
    monkeypatch.delenv('SLURM_JOB_START_TIME', raising=False)
    monkeypatch.delenv('SLURM_JOB_END_TIME', raising=False)
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(allocation.subprocess, 'run', fail)
    with pytest.raises(ValueError, match='host scontrol'):
        allocation.allocation_endpoints()


@pytest.mark.parametrize('end', ['1000', '', 'nan', 'inf', 'Unknown'])
def test_exports_need_no_scheduler_and_invalid_values_refuse(monkeypatch, end):
    monkeypatch.setenv('SLURM_JOB_START_TIME', '100')
    monkeypatch.setenv('SLURM_JOB_END_TIME', end)
    def unexpected(*args, **kwargs):
        pytest.fail('host scheduler queried despite exported endpoints')
    monkeypatch.setattr(allocation.subprocess, 'run', unexpected)
    if end == '1000':
        assert allocation.allocation_endpoints() == (100, 1000)
    else:
        with pytest.raises(ValueError, match='Invalid allocation timestamps'):
            allocation.allocation_endpoints()
