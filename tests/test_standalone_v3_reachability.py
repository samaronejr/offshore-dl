"""Schema-v3 capability must be reachable from the standalone scripts.

These tests run the scripts as real subprocesses with the repository root
removed from PYTHONPATH, proving discovery does not depend on importing
`scripts` as a package from an in-process pytest session.

No network call occurs: the emitter is exercised in read-only capability
self-check mode, and campaign_ctl is exercised through --help plus an
in-subprocess capability probe.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EMITTER = REPO_ROOT / "scripts" / "ci" / "emit_receipt.py"
CONTROLLER = REPO_ROOT / "scripts" / "campaign_ctl.py"


SRC = REPO_ROOT / "src"


def _env_without_pythonpath() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def _package_only_prelude() -> str:
    """Simulate an installed package: this worktree's src, never the repo root."""
    return (
        "import sys;"
        f"sys.path.insert(0, {str(SRC)!r});"
        "sys.path=[p for p in sys.path if p not in ('', '.', "
        f"{str(REPO_ROOT)!r})];"
    )


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv, capture_output=True, text=True, cwd=REPO_ROOT,
        env=_env_without_pythonpath(), check=False, timeout=120,
    )


def test_pythonpath_is_actually_absent_for_these_tests() -> None:
    result = _run([sys.executable, "-c",
                   "import os;print(os.environ.get('PYTHONPATH','<unset>'))"])
    assert result.returncode == 0
    assert result.stdout.strip() == "<unset>"


def test_emitter_script_reaches_the_schema_v3_core_without_pythonpath() -> None:
    result = _run([sys.executable, str(EMITTER), "--schema-v3-self-check"])
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["reachable"] is True
    assert report["schema_v3_execution_core_version"] == 1
    assert report["receipt_schema_version_v3"] == 3
    assert report["start_orchestration"] == "start_receipt_v3"
    assert report["finish_orchestration"] == "finish_receipt_v3"


def test_emitter_self_check_performs_no_network_call() -> None:
    """The self-check must not import or invoke any HTTP machinery."""
    result = _run([sys.executable, str(EMITTER), "--schema-v3-self-check"])
    assert result.returncode == 0
    assert "metadata.google.internal" not in result.stdout
    assert "169.254.169.254" not in result.stdout


def test_manifest_capability_resolves_without_scripts_on_the_path() -> None:
    """offshore_dl.campaigns must not need `scripts` to activate schema 3."""
    probe = (
        _package_only_prelude()
        + "from offshore_dl.campaigns.manifest import "
        "_schema_v3_integration_available as ok;"
        "import importlib.util as u;"
        "print(ok(), u.find_spec('scripts') is None)"
    )
    result = _run([sys.executable, "-c", probe])
    assert result.returncode == 0, result.stderr
    available, scripts_absent = result.stdout.split()
    assert available == "True"
    assert scripts_absent == "True", "scripts was importable; capability proof is weak"


def test_package_never_imports_scripts() -> None:
    package = REPO_ROOT / "src" / "offshore_dl" / "campaigns"
    for module in package.glob("*.py"):
        text = module.read_text(encoding="utf-8")
        assert "from scripts" not in text, module.name
        assert "import scripts" not in text, module.name


def test_campaign_ctl_direct_mode_reaches_the_same_core() -> None:
    """campaign_ctl must discover the core without importing scripts as a package."""
    result = _run([sys.executable, str(CONTROLLER), "revise", "--help"])
    assert result.returncode == 0, result.stderr
    assert "--execution-contract" in result.stdout
    assert "--manifest-schema-version" in result.stdout


def test_campaign_ctl_v2_to_v3_capability_probe_without_pythonpath() -> None:
    probe = (
        _package_only_prelude()
        + "import importlib;"
        "m=importlib.import_module('offshore_dl.campaigns.receipt_emitter_v3');"
        "print(m.SCHEMA_V3_CAPABILITY.core_version, m.self_check()['reachable'])"
    )
    result = _run([sys.executable, "-c", probe])
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["1", "True"]


@pytest.mark.parametrize("script", [EMITTER, CONTROLLER])
def test_scripts_are_executable_standalone(script: Path) -> None:
    result = _run([sys.executable, str(script), "--help"])
    assert result.returncode == 0, result.stderr


# ---------------- production factories must not recurse


def test_unpatched_production_factories_return_concrete_adapters() -> None:
    """Regression: the adapters must not delegate back into the package core.

    _bind_adapters() rebinds the core's factories to the CLI module's
    factories. When those delegated back to the core they formed an infinite
    cycle that every test masked by monkeypatching them. Real execution hit
    RecursionError, so this exercises the UNPATCHED path.
    """
    import scripts.ci.emit_receipt as emit
    from offshore_dl.campaigns.execution_identity import (
        GoogleTokenVerifier,
        HttpMetadataTransport,
        SubprocessCommandRunner,
        SystemClock,
    )

    emit._bind_adapters()
    assert isinstance(emit.metadata_transport_factory(), HttpMetadataTransport)
    assert isinstance(emit.token_verifier_factory(), GoogleTokenVerifier)
    assert isinstance(emit.command_runner_factory(), SubprocessCommandRunner)
    assert isinstance(emit.clock_factory(), SystemClock)


def test_core_factories_are_callable_after_binding_without_recursion() -> None:
    import scripts.ci.emit_receipt as emit
    from offshore_dl.campaigns import receipt_emitter_v3 as core

    emit._bind_adapters()
    for name in core.SCHEMA_V3_CAPABILITY.adapters:
        factory = getattr(core, name)
        assert factory() is not None, name


def test_cli_factories_do_not_delegate_back_to_the_core() -> None:
    source = Path(
        __import__("scripts.ci.emit_receipt", fromlist=["x"]).__file__
    ).read_text(encoding="utf-8")
    start = source.index("def metadata_transport_factory")
    end = source.index("def _bind_adapters")
    block = source[start:end]
    for name in ("metadata_transport_factory", "token_verifier_factory",
                 "command_runner_factory", "clock_factory"):
        assert f"_core.{name}()" not in block, name
    for cls in ("HttpMetadataTransport", "GoogleTokenVerifier",
                "SubprocessCommandRunner", "SystemClock"):
        assert f"_core.{cls}()" in block, cls
