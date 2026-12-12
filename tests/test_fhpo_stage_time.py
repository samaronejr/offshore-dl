"""Stage walltime validation and real submitter argv, without a live scheduler."""
from __future__ import annotations

import json
import shlex

import pytest

from tests.test_fhpo_campaign_check import checker
from tests.test_fhpo_submitter import LAUNCH, Bed, put


@pytest.fixture
def bed(tmp_path):
    value = Bed(tmp_path)
    put(value.root / "inventory.json", {
        "gpus_in_use_by_user": 0,
        "qos": {"normal_h100": {"MaxSubmitPU": 30}},
    })
    return value


@pytest.mark.parametrize("stage,time", [
    ("s0", "20:00:00"), ("s1", "20:00:00"),
])
def test_stage_time_reaches_dry_run_and_intent(bed, stage, time):
    result = bed.run(stage, "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout.splitlines()[-1])
    assert [arg for arg in command if arg.startswith("--time=")] == [f"--time={time}"]
    intent, = bed.records("intent")
    assert intent["argv"] == command
    assert not any(call[0] == "sbatch" for call in bed.calls())


def test_missing_stage_time_falls_back_without_campaign_writeback(bed):
    for stage in bed.campaign["stages"]:
        stage.pop("time", None)
    bed.save()
    checker.check_stages(bed.campaign)
    path = bed.root / "campaign.json"
    before = path.read_bytes()
    result = bed.run("s0", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "--time=20:00:00" in shlex.split(result.stdout.splitlines()[-1])
    assert path.read_bytes() == before


@pytest.mark.parametrize("time", ["00:00:01", "08:00:00", "20:00:00", "24:00:00"])
def test_checker_accepts_valid_stage_times(time):
    campaign = json.loads((LAUNCH / "campaign.json").read_text())
    for stage in campaign["stages"]:
        stage["time"] = time
    checker.check_stages(campaign)


@pytest.mark.parametrize("time", [
    None, True, 8, "", "8h", "08:00", "08:60:00", "08:00:60",
    "-1:00:00", "00:00:00", "24:00:01", "25:00:00", "08:00:00\n",
])
def test_invalid_stage_time_fails_before_scheduler_or_journal(bed, time):
    bed.campaign["stages"][0]["time"] = time
    bed.save()
    with pytest.raises(checker.CheckError) as raised:
        checker.check_stages(bed.campaign)
    assert raised.value.code == 5
    assert "stages.s0.time" in str(raised.value)
    result = bed.run("s0", "--dry-run")
    assert result.returncode == 76, result.stderr
    assert bed.calls() == []
    assert bed.records("intent") == []
    assert not (bed.root / ".submit.lock").exists()
