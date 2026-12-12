from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict

import pytest
import yaml

from scripts.ci import select_hosted_cpu_partition as selector

ROOT: Final = Path(__file__).resolve().parents[1]


class Workflow(TypedDict):
    env: dict[str, str]


class Summary(TypedDict):
    selected: int
    deselected: int
    passed: int
    failed: int
    skipped: int
    xfailed: int
    collection_errors: int
    collection_error_nodes: list[str]
    pytest_exit_code: int


@dataclass(frozen=True)
class Measurement:
    code: int
    artifacts: Path
    summary: Summary
    failed_nodes: frozenset[str]


SURFACE: Final = '''import json
import os
import sys
from pathlib import Path

import pytest
from huggingface_hub import constants

Path(os.environ["COLLECTION_PROBE"]).write_text(json.dumps({
    "hub_offline": constants.HF_HUB_OFFLINE,
    "transformers_offline": os.environ.get("TRANSFORMERS_OFFLINE"),
    "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "interpreter": sys.executable,
}))

def load_weights():
    Path(os.environ["LOADER_SENTINEL"]).write_text("loader called")
    raise AssertionError("synthetic loader reached")

@pytest.fixture
def marked_loader():
    return load_weights()

@pytest.fixture
def real_model():
    return load_weights()

@pytest.fixture
def fidelity_model(real_model):
    return real_model

@pytest.fixture
def direct_upstream(fidelity_model):
    return fidelity_model

@pytest.fixture
def alias(direct_upstream):
    return direct_upstream

@pytest.mark.real_weights
@pytest.mark.parametrize("parameter", [7, 90])
def test_marked(marked_loader, parameter):
    assert marked_loader == parameter

def test_transitive(alias):
    assert alias is not None

def test_direct(direct_upstream):
    assert direct_upstream is not None

def test_dynamic(request):
    assert request.getfixturevalue("real_model") is not None

def test_fake():
    class FakeModel:
        def predict(self):
            return 42
    assert FakeModel().predict() == 42
'''

CHILD: Final = '''import os
import subprocess
import sys
from pathlib import Path

def test_child_inherits():
    child = Path(os.environ["CHILD_PROBE"])
    child.mkdir()
    (child / "test_child.py").write_text("""import os
from pathlib import Path
import pytest
@pytest.fixture
def unsafe_loader():
    Path(os.environ['LOADER_SENTINEL']).write_text('child loader called')
    raise AssertionError('synthetic child loader reached')
@pytest.mark.real_weights
def test_weights(unsafe_loader):
    assert unsafe_loader is not None
""")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_child.py"],
        cwd=child, capture_output=True, text=True, timeout=30, check=False,
    )
    (child / "pytest.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "ExecutionPolicyRefusal" in result.stdout
    assert not Path(os.environ["LOADER_SENTINEL"]).exists()
'''


def workflow_environment() -> dict[str, str]:
    document: Workflow = yaml.load(
        (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    return {
        key: value.replace("${{ github.workspace }}", str(ROOT))
        for key, value in document["env"].items()
    }


def measure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cached: bool = False,
    collection_error: bool = False,
    collect_only: bool = False,
    child: bool = False,
    github_actions: bool = True,
    explicit_policy: bool = True,
) -> Measurement:
    checkout = tmp_path / "checkout"
    tests = checkout / "tests"
    tests.mkdir(parents=True)
    _ = (checkout / "pytest.ini").write_text(
        "[pytest]\nmarkers = real_weights: requires separately authorized weights\n",
        encoding="utf-8",
    )
    _ = (tests / "test_probe.py").write_text(SURFACE, encoding="utf-8")
    _ = (tests / "test_ignored.py").write_text("def test_ignored(): pass\n", encoding="utf-8")
    if collection_error:
        _ = (tests / "test_broken.py").write_text(
            'raise ImportError("unrelated_collection_sentinel")\n', encoding="utf-8"
        )
    if child:
        _ = (tests / "test_child_route.py").write_text(CHILD, encoding="utf-8")
    manifest = checkout / "partition.txt"
    _ = manifest.write_text("ignore tests/test_ignored.py\n", encoding="utf-8")
    cache = tmp_path / "hf-cache"
    cache.mkdir()
    if cached:
        _ = (cache / "simulated-cache-entry").write_text("not model weights", encoding="utf-8")
    for name in ("PYTEST_PLUGINS", "OFFSHORE_DL_TEST_EXECUTION_POLICY"):
        monkeypatch.delenv(name, raising=False)
    environment = {
        **os.environ,
        "HF_HUB_OFFLINE": "0",
        "TRANSFORMERS_OFFLINE": "0",
        "CUDA_VISIBLE_DEVICES": "0",
        **workflow_environment(),
        "GITHUB_ACTIONS": "true" if github_actions else "false",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "HF_HUB_CACHE": str(cache),
        "COLLECTION_PROBE": str(tmp_path / "collection.json"),
        "LOADER_SENTINEL": str(tmp_path / "loader-called"),
        "CHILD_PROBE": str(tmp_path / "child"),
    }
    if not explicit_policy:
        _ = environment.pop("OFFSHORE_DL_TEST_EXECUTION_POLICY", None)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(selector, "ROOT", checkout)
    artifacts = tmp_path / "artifacts"
    arguments = ["selector", "run", "--manifest", str(manifest), "--artifacts-dir", str(artifacts)]
    if collect_only:
        arguments.append("--collect-only")
    monkeypatch.setattr(sys, "argv", arguments)
    code = selector.main()
    summary: Summary = json.loads((artifacts / "collection-summary.json").read_text())
    failed = frozenset((artifacts / "failed-node-ids.txt").read_text().splitlines())
    return Measurement(code, artifacts, summary, failed)
