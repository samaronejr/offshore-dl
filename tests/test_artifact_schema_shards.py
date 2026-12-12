"""Prove the artifact-schema partition fails closed on partial collection.

A module that raises during collection does not stop healthy modules from
emitting node IDs. If the verifier trusted that partial output, the broken
module's tests would silently leave the set the partition is proved against, and
the union check would still pass while those tests were never assigned or run.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
SCRIPT_PATH: Final = REPO_ROOT / "scripts" / "ci" / "verify_artifact_schema_shards.py"

HEALTHY = "tests/test_healthy_surface.py"
BROKEN = "tests/test_broken_surface.py"

HEALTHY_BODY = """
import pytest


@pytest.mark.parametrize("dataset", ["ganymede", "volve"])
def test_alpha(dataset):
    assert dataset


def test_beta():
    assert True
"""

BROKEN_BODY = """
raise RuntimeError("module raises during collection")
"""


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "verify_artifact_schema_shards_under_test", SCRIPT_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


shards = _load()


def build_surface(tmp_path: Path, *, include_broken: bool) -> Path:
    root = tmp_path / "surface"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_healthy_surface.py").write_text(
        HEALTHY_BODY, encoding="utf-8"
    )
    if include_broken:
        (root / "tests" / "test_broken_surface.py").write_text(
            BROKEN_BODY, encoding="utf-8"
        )
    return root


def bind(
    monkeypatch: pytest.MonkeyPatch, root: Path, original: tuple[str, ...]
) -> None:
    monkeypatch.setattr(shards, "ROOT", root)
    monkeypatch.setattr(shards, "ORIGINAL_SET", original)
    monkeypatch.setattr(
        shards,
        "SHARDS",
        (
            {
                "name": "surface-shard",
                "files": original,
                "datasets": (),
                "claims_untagged": False,
            },
        ),
    )
    monkeypatch.setattr(shards, "SHARD_NAMES", ("surface-shard",))


def test_healthy_surface_collects_node_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build_surface(tmp_path, include_broken=False)
    bind(monkeypatch, root, (HEALTHY,))

    node_ids = shards.collect_node_ids((HEALTHY,))

    assert node_ids
    assert all(node.startswith("tests/test_healthy_surface.py::") for node in node_ids)


def test_partial_collection_raises_shard_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build_surface(tmp_path, include_broken=True)
    bind(monkeypatch, root, (HEALTHY, BROKEN))

    with pytest.raises(shards.ShardError) as caught:
        shards.collect_node_ids((HEALTHY, BROKEN))

    message = str(caught.value)
    assert "exit code" in message
    assert "cannot be partitioned" in message
    assert "stdout=" in message
    assert "stderr=" in message


def test_partial_collection_error_names_a_nonzero_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build_surface(tmp_path, include_broken=True)
    bind(monkeypatch, root, (HEALTHY, BROKEN))

    with pytest.raises(shards.ShardError, match=r"exit code [1-9]"):
        shards.collect_node_ids((HEALTHY, BROKEN))


def test_healthy_module_still_emits_nodes_during_partial_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The defect only exists because partial output looks usable."""

    root = build_surface(tmp_path, include_broken=True)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            HEALTHY,
            BROKEN,
        ],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    emitted = [
        line.strip()
        for line in completed.stdout.splitlines()
        if "::" in line and line.strip().startswith("tests/")
    ]

    assert completed.returncode != 0
    assert emitted, "partial collection must still emit healthy node IDs"


def test_build_proof_reports_fail_on_partial_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build_surface(tmp_path, include_broken=True)
    bind(monkeypatch, root, (HEALTHY, BROKEN))

    proof = shards.build_proof()

    assert proof["status"] == "fail"
    assert proof["errors"]
    assert proof["union_equals_original"] is False
    assert proof["shard_node_counts"]["surface-shard"] == 0


def test_cli_exits_nonzero_on_partial_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build_surface(tmp_path, include_broken=True)
    bind(monkeypatch, root, (HEALTHY, BROKEN))
    monkeypatch.setattr(sys, "argv", ["verify", "--format", "json"])

    assert shards.main() == 1


def test_list_shard_exits_nonzero_on_partial_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = build_surface(tmp_path, include_broken=True)
    bind(monkeypatch, root, (HEALTHY, BROKEN))
    monkeypatch.setattr(sys, "argv", ["verify", "--list-shard", "surface-shard"])

    exit_code = shards.main()
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "::" not in captured.out, "no partial shard membership may be emitted"


def test_collection_timeout_becomes_a_shard_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build_surface(tmp_path, include_broken=False)
    bind(monkeypatch, root, (HEALTHY,))

    def _timeout(*_args: object, **_kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=1)

    monkeypatch.setattr(shards.subprocess, "run", _timeout)

    with pytest.raises(shards.ShardError, match="timed out"):
        shards.collect_node_ids((HEALTHY,))


def test_collection_timeout_makes_the_cli_exit_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build_surface(tmp_path, include_broken=False)
    bind(monkeypatch, root, (HEALTHY,))

    def _timeout(*_args: object, **_kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=1)

    monkeypatch.setattr(shards.subprocess, "run", _timeout)
    monkeypatch.setattr(sys, "argv", ["verify", "--format", "json"])

    assert shards.main() == 1


def test_unstartable_collection_becomes_a_shard_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build_surface(tmp_path, include_broken=False)
    bind(monkeypatch, root, (HEALTHY,))

    def _oserror(*_args: object, **_kwargs: object) -> None:
        raise OSError("no interpreter")

    monkeypatch.setattr(shards.subprocess, "run", _oserror)

    with pytest.raises(shards.ShardError, match="could not be started"):
        shards.collect_node_ids((HEALTHY,))


def test_excerpt_is_bounded() -> None:
    assert shards._excerpt("x" * 5000).endswith("…")
    assert len(shards._excerpt("x" * 5000)) == shards.EXCERPT_LIMIT + 1
    assert shards._excerpt("  short  ") == "short"


def test_collect_timeout_is_bounded_and_positive() -> None:
    assert isinstance(shards.COLLECT_TIMEOUT_SECONDS, int)
    assert 0 < shards.COLLECT_TIMEOUT_SECONDS <= 900


def test_real_partition_still_passes() -> None:
    proof = shards.build_proof()

    assert proof["status"] == "pass", proof["errors"]
    assert proof["union_equals_original"] is True
    assert proof["all_pairwise_intersections_empty"] is True
    assert proof["no_duplicate_assignment"] is True
    assert proof["no_test_missing"] is True
    assert proof["original_node_count"] == 685
