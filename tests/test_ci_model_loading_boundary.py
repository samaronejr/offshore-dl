from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Final

import pytest

from tests.ci_execution_policy_support import ROOT, workflow_environment

SENTINELS: Final = '''import json
import os
import socket
import sys
import urllib.request
from pathlib import Path

import pytest

real_nodes = set()

def unexpected(*args, **kwargs):
    Path(os.environ["LOADING_SENTINEL"]).write_text("unexpected loader or network call")
    raise AssertionError("synthetic loading/network sentinel reached")

socket.socket.connect = unexpected
urllib.request.urlopen = unexpected

import requests
requests.sessions.Session.request = unexpected
import torch
torch.load = unexpected
torch.serialization.load = unexpected
import huggingface_hub
huggingface_hub.hf_hub_download = unexpected
huggingface_hub.snapshot_download = unexpected
import chronos
chronos.Chronos2Pipeline.from_pretrained = unexpected
import timesfm
timesfm.TimesFM_2p5_200M_torch.from_pretrained = unexpected
import tirex
import tirex.base
tirex.load_model = unexpected
tirex.base.load_model = unexpected
tirex.base.hf_hub_download = unexpected

from offshore_dl.models.chronos_wrapper import ChronosWrapper
from offshore_dl.models.timesfm_wrapper import TimesFMWrapper
from offshore_dl.models.tirex_wrapper import TiRexWrapper
from scripts import run_zero_shot_evaluation
run_zero_shot_evaluation.load_model = unexpected

def wrap_constructor(original):
    def construct(self, *args, **kwargs):
        current = os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0]
        if not current or current in real_nodes:
            unexpected()
        return original(self, *args, **kwargs)
    return construct

for cls in (ChronosWrapper, TimesFMWrapper, TiRexWrapper):
    cls.__init__ = wrap_constructor(cls.__init__)

def pytest_configure(config):
    from huggingface_hub import constants
    from transformers.utils.hub import is_offline_mode
    from scripts.ci import pytest_execution_policy
    import offshore_dl
    Path(os.environ["WORKER_PROBE"]).write_text(json.dumps({
        "interpreter": sys.executable,
        "source": str(Path(offshore_dl.__file__).resolve()),
        "guard": str(Path(pytest_execution_policy.__file__).resolve()),
        "restricted": pytest_execution_policy.RESTRICTED,
        "hub_offline": constants.HF_HUB_OFFLINE,
        "transformers_offline": is_offline_mode(),
        "cuda_available": torch.cuda.is_available(),
    }))

def pytest_collection_modifyitems(items):
    real_nodes.update(item.nodeid for item in items if item.get_closest_marker("real_weights"))

@pytest.hookimpl
def pytest_fixture_setup(fixturedef, request):
    if fixturedef.argname in {"real_model", "fidelity_model", "direct_upstream"}:
        unexpected()
'''


@pytest.mark.parametrize("collect_only", [True, False], ids=["collection", "execution"])
def test_real_loading_routes_are_untouched(
    tmp_path: Path, collect_only: bool
) -> None:
    _ = (tmp_path / "loading_sentinels.py").write_text(SENTINELS, encoding="utf-8")
    environment = {**os.environ, **workflow_environment()}
    environment.update({
        "PYTHONPATH": f"{tmp_path}:{environment['PYTHONPATH']}",
        "PYTEST_PLUGINS": "scripts.ci.pytest_execution_policy,loading_sentinels",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "LOADING_SENTINEL": str(tmp_path / "loader-called"),
        "WORKER_PROBE": str(tmp_path / "worker.json"),
        "HF_HOME": str(tmp_path / "hf"), "HF_HUB_CACHE": str(tmp_path / "hf/hub"),
        "TORCH_HOME": str(tmp_path / "torch"), "XDG_CACHE_HOME": str(tmp_path / "cache"),
    })
    junit_path = tmp_path / "junit.xml"
    command = [
        sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short",
        "--continue-on-collection-errors", f"--junitxml={junit_path}",
        "tests/test_zero_shot_adapters.py",
        "tests/test_zero_shot_evaluator.py::test_e_cli_dispatches_one_or_all_cells",
        "tests/test_zero_shot_evaluator.py::test_b_d_real_chronos_future_invariance_and_determinism",
    ]
    if collect_only:
        command.append("--collect-only")
    process = subprocess.run(
        command, cwd=ROOT, env=environment, text=True, capture_output=True,
        check=False, timeout=90,
    )
    _ = (tmp_path / "pytest.log").write_text(process.stdout + process.stderr, encoding="utf-8")
    assert process.returncode == (0 if collect_only else 1), process.stdout + process.stderr
    assert not (tmp_path / "loader-called").exists()
    probe = json.loads((tmp_path / "worker.json").read_text())
    assert probe["interpreter"] == sys.executable
    assert Path(probe["source"]).is_relative_to(ROOT / "src")
    assert Path(probe["guard"]) == ROOT / "scripts/ci/pytest_execution_policy.py"
    assert probe["restricted"] is probe["hub_offline"] is probe["transformers_offline"] is True
    assert probe["cuda_available"] is False
    if not collect_only:
        junit = ET.parse(junit_path)
        errors = list(junit.iter("error"))
        assert len(errors) == 74
        assert all("ExecutionPolicyRefusal" in (error.text or "") for error in errors)
        assert not list(junit.iter("failure"))
        assert not list(junit.iter("skipped"))
        assert len(list(junit.iter("testcase"))) > len(errors)
