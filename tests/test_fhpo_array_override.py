"""Subset submission and checker CLI integration without a live scheduler."""
from __future__ import annotations

import copy
import shlex

import pytest

from tests.test_fhpo_campaign_check import checker, cli

# The same-name alias intentionally reexports this pytest fixture for discovery.
from tests.test_fhpo_campaign_check import (
    local_campaign as local_campaign,  # noqa: PLC0414
)
from tests.test_fhpo_submitter import Bed, put


@pytest.fixture
def bed(tmp_path):
    value = Bed(tmp_path)
    put(value.root / "inventory.json", {
        "gpus_in_use_by_user": 0,
        "qos": {"normal_h100": {"MaxSubmitPU": 30}},
    })
    return value


@pytest.mark.parametrize("stage,array,chunk,count", [
    ("s0", "1,3", 2, 2), ("s0", "1,3", 3, 2), ("s0", "1-3", 1, 3),
    ("s0", "1-2", 1, 2), ("s0", "2", 1, 1),
    ("s1", "3,0", 1, 2), ("s1", "0-3", 2, 4), ("s1", "1", 1, 1),
])
def test_override_reaches_sbatch_intent_without_campaign_writeback(bed, stage, array, chunk, count):
    before = (bed.root / "campaign.json").read_bytes()
    result = bed.run(stage, "--array", array, "--chunk", str(chunk), "--dry-run")
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout.splitlines()[-1])
    assert f"--array={array}%{count}" in argv
    export, = [arg for arg in argv if arg.startswith("--export=")]
    assert f"FHPO_CHUNK={chunk}" in export.split(",")
    intent, = bed.records("intent")
    assert intent["argv"] == argv
    assert intent["ntasks"] == intent["gpu_need"] == count
    assert intent["chunk_index"] == chunk
    assert not any(call[0] == "sbatch" for call in bed.calls())
    assert (bed.root / "campaign.json").read_bytes() == before


@pytest.mark.parametrize("stage,array", [
    ("s0", ""), ("s0", "1,"), ("s0", ",1"), ("s0", "1,,3"),
    ("s0", "1 3"), ("s0", "1\n"), ("s0", "-1"), ("s0", "3-1"),
    ("s0", "1-3%2"), ("s0", "1-3:2"), ("s0", "1,1"),
    ("s0", "1-2,2"), ("s0", "0,8"), ("s0", "0-1000000000"),
    ("s0", "0"), ("s0", "0-3"), ("s1", "4"), ("s1", "0,4"),
])
def test_invalid_overrides_fail_before_any_side_effects(bed, stage, array):
    before = (bed.root / "campaign.json").read_bytes()
    result = bed.run(stage, "--array=" + array, "--dry-run")
    assert result.returncode == 76, result.stderr
    assert bed.calls() == [] and bed.records("intent") == []
    assert not (bed.root / ".submit.lock").exists()
    assert (bed.root / "campaign.json").read_bytes() == before
    with pytest.raises(checker.CheckError) as raised:
        checker.check_array_override(bed.campaign, stage, array)
    assert raised.value.code == 5


def test_override_capacity_uses_selected_indices_and_submits_once(bed):
    bed.configure(queued=28, gres="gpu:h100:6\n")
    result = bed.run("s0", "--array=1,3", "--chunk", "2")
    assert result.returncode == 0, result.stderr
    intent, = bed.records("intent")
    assert intent["ntasks"] == intent["gpu_need"] == intent["free_before"] == 2
    sbatch, = [call for call in bed.calls() if call[0] == "sbatch"]
    assert sbatch == intent["argv"] and "--array=1,3%2" in sbatch
    replay = bed.run("s0", "--array=1", "--chunk", "2")
    assert replay.returncode == 80
    assert len([call for call in bed.calls() if call[0] == "sbatch"]) == 1


@pytest.mark.parametrize("config", [{"queued": 29}, {"gres": "gpu:h100:7\n"}])
def test_override_still_enforces_capacity(bed, config):
    bed.configure(**config)
    result = bed.run("s0", "--array", "1,3", "--dry-run")
    assert result.returncode == 79
    assert not bed.records("intent")
    assert not any(call[0] == "sbatch" for call in bed.calls())


def test_override_preserves_stage_concurrency_cap_and_default(bed):
    for row in bed.campaign["stages"][:2]:
        row["limit"] = 6
    bed.save()
    result = bed.run("s0", "--array", "1-3", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "--array=1-3%3" in shlex.split(result.stdout.splitlines()[-1])
    default = bed.run("s1", "--dry-run")
    assert default.returncode == 0, default.stderr
    assert "--array=0-3%6" in shlex.split(default.stdout.splitlines()[-1])


@pytest.mark.parametrize("stage,array", [("s0", "1,3"), ("s0", "1-3"), ("s1", "0,2")])
def test_checker_cli_accepts_stage_subsets_without_writeback(local_campaign, tmp_path, stage, array):
    campaign, _ = local_campaign
    before = copy.deepcopy(campaign)
    result = cli(campaign, tmp_path, "--allow-unbound-campaign", "--stage", stage, "--array", array)
    assert result.returncode == 0, result.stderr
    assert campaign == before
    path = tmp_path / "campaign.json"
    assert checker.read_json(path) == before


@pytest.mark.parametrize("flags,code", [
    (("--array", "1,3"), 2),
    (("--stage", "s4", "--array", "0"), 2),
    (("--stage", "s2", "--array", "1"), 5),
    (("--stage", "s0", "--array", "1,1"), 5),
    (("--stage", "s0", "--array", "3-1"), 5),
    (("--stage", "s0", "--array", "1-3%2"), 5),
    (("--stage", "s1", "--array", "4"), 5),
])
def test_checker_cli_rejects_invalid_overrides(local_campaign, tmp_path, flags, code):
    campaign, _ = local_campaign
    result = cli(campaign, tmp_path, "--allow-unbound-campaign", *flags)
    assert result.returncode == code, result.stderr


def test_override_does_not_mask_invalid_campaign_coverage(local_campaign, tmp_path):
    campaign, _ = local_campaign
    campaign["stages"][1]["array"] = "0-2"
    result = cli(campaign, tmp_path, "--allow-unbound-campaign", "--stage", "s0", "--array", "1,3")
    assert result.returncode == 5
    assert "stages.science.coverage" in result.stderr
