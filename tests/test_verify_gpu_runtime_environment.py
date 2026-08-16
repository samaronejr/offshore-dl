"""Negative coverage for the GPU runtime-environment verifier.

The verifier is the only thing standing between "pip install succeeded" and
"the image is the environment that was measured", so its rejection paths matter
more than its happy path. A silently skipped line is exactly how an unlocked
package would enter the image unnoticed.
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
SCRIPT: Final = REPO_ROOT / "scripts" / "ci" / "verify_gpu_runtime_environment.py"

TIREX: Final = (
    "tirex-ts @ git+https://github.com/NX-AI/tirex@2226da4c9fa298ff34ad5af05369851674d622e5"
)
MAMBA_WHEEL: Final = (
    "mamba-ssm @ file:///wheels/mamba_ssm-2.3.1-cp311-cp311-linux_x86_64.whl"
    "#sha256=e75823830238b89a8ae3fd97707addb1ce7e6b76c2ed03fc44eeda9de45eff86"
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_gpu_runtime_env_under_test", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


verifier = _load()
LOCK_TEXT: Final = "torch==2.5.1+cu124\ntransformers==5.15.0\n" + TIREX + "\n"


def parse(text: str, origin: str = "test"):
    return verifier.parse_requirements(text, origin)


# ── happy path ────────────────────────────────────────────────────────────────


def test_exact_lock_and_realized_environment_pass() -> None:
    lock = parse(LOCK_TEXT)
    realized = parse(LOCK_TEXT + "pip==26.2.1\n")

    assert verifier.compare(lock, realized) == []


def test_comments_blank_lines_and_supported_options_are_accepted() -> None:
    text = "# header\n\n--extra-index-url https://example.invalid/simple\ntorch==2.5.1+cu124\n"

    assert parse(text) == {"torch": "2.5.1+cu124"}


# ── drift detection ───────────────────────────────────────────────────────────


def test_missing_locked_package_is_reported() -> None:
    problems = verifier.compare(parse(LOCK_TEXT), parse("torch==2.5.1+cu124\n" + TIREX + "\n"))

    assert any("missing from image: transformers==5.15.0" in p for p in problems)


def test_wrong_version_is_reported() -> None:
    realized = parse("torch==2.5.1+cu124\ntransformers==5.14.0\n" + TIREX + "\n")
    problems = verifier.compare(parse(LOCK_TEXT), realized)

    assert any("version drift: transformers lock=5.15.0 image=5.14.0" in p for p in problems)


def test_unexpected_realized_package_is_reported() -> None:
    realized = parse(LOCK_TEXT + "sneaky-extra==1.0.0\n")
    problems = verifier.compare(parse(LOCK_TEXT), realized)

    assert any("unlocked package present in image: sneaky-extra==1.0.0" in p for p in problems)


def test_tirex_commit_mismatch_is_reported() -> None:
    other = TIREX.replace("2226da4c9fa298ff34ad5af05369851674d622e5", "a" * 40)
    problems = verifier.compare(parse(LOCK_TEXT), parse("torch==2.5.1+cu124\ntransformers==5.15.0\n" + other + "\n"))

    assert any("version drift: tirex-ts" in p for p in problems)


def test_tirex_commit_is_preserved_exactly() -> None:
    assert parse(TIREX + "\n")["tirex-ts"].endswith("2226da4c9fa298ff34ad5af05369851674d622e5")


def test_compiled_extensions_are_not_exempt() -> None:
    exempt = verifier.BOOTSTRAP_EXEMPT | verifier.LOCAL_PROJECT_EXEMPT
    lowered = {verifier.normalize(n) for n in exempt}

    assert "causal-conv1d" not in lowered
    assert "mamba-ssm" not in lowered


# ── wheel filename parsing ────────────────────────────────────────────────────


def test_local_mamba_wheel_version_is_parsed() -> None:
    assert parse(MAMBA_WHEEL + "\n") == {"mamba-ssm": "2.3.1"}


def test_local_wheel_with_build_tag_is_parsed_by_packaging() -> None:
    line = "demo @ file:///wheels/demo-1.2.3-1-cp311-cp311-linux_x86_64.whl"

    assert parse(line + "\n") == {"demo": "1.2.3"}


def test_unparsable_wheel_filename_is_rejected() -> None:
    with pytest.raises(verifier.LockParseError, match="unparsable wheel filename"):
        parse("broken @ file:///wheels/not-a-valid-wheel.whl\n")


# ── fail-closed parsing ───────────────────────────────────────────────────────


def test_malformed_non_comment_line_is_rejected() -> None:
    with pytest.raises(verifier.LockParseError, match="not an exact pin or VCS requirement"):
        parse("torch>=2.5.1\n")


def test_bare_package_name_is_rejected() -> None:
    with pytest.raises(verifier.LockParseError, match="not an exact pin or VCS requirement"):
        parse("torch\n")


def test_unsupported_option_line_is_rejected() -> None:
    with pytest.raises(verifier.LockParseError, match="unsupported option line"):
        parse("--totally-unknown-flag value\n")


def test_malformed_vcs_line_without_commit_is_rejected() -> None:
    with pytest.raises(verifier.LockParseError, match="not pinned to a 40-character commit"):
        parse("tirex-ts @ git+https://github.com/NX-AI/tirex\n")


def test_vcs_line_with_unsupported_scheme_is_rejected() -> None:
    with pytest.raises(verifier.LockParseError, match="unsupported URL scheme"):
        parse("thing @ ftp://example.invalid/pkg.tar.gz\n")


@pytest.mark.parametrize("second", ["foo_bar==2.0", "foo.bar==2.0", "FOO-BAR==2.0"])
def test_duplicate_canonical_name_is_rejected(second: str) -> None:
    with pytest.raises(verifier.LockParseError, match="conflicting duplicate"):
        parse(f"foo-bar==1.0\n{second}\n")


def test_exact_duplicate_line_is_rejected() -> None:
    with pytest.raises(verifier.LockParseError, match="duplicate requirement"):
        parse("foo-bar==1.0\nfoo-bar==1.0\n")


def test_conflicting_duplicate_does_not_overwrite_silently() -> None:
    with pytest.raises(verifier.LockParseError) as caught:
        parse("torch==2.5.1+cu124\ntorch==2.6.0\n")

    assert "2.5.1+cu124" in str(caught.value) and "2.6.0" in str(caught.value)


# ── CLI level ─────────────────────────────────────────────────────────────────


def _run_cli(tmp_path: Path, lock_text: str, expected_python: str) -> subprocess.CompletedProcess[str]:
    lock = tmp_path / "lock.txt"
    lock.write_text(lock_text, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--lock", str(lock), "--expected-python", expected_python],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_cli_rejects_python_version_mismatch(tmp_path: Path) -> None:
    result = _run_cli(tmp_path, LOCK_TEXT, "9.9.9")

    assert result.returncode == 1
    assert "python version mismatch" in result.stdout


def test_cli_rejects_empty_lock(tmp_path: Path) -> None:
    result = _run_cli(tmp_path, "# only comments\n", ".".join(map(str, sys.version_info[:3])))

    assert result.returncode == 1
    assert "no pinned entries parsed" in result.stdout


def test_cli_rejects_malformed_lock(tmp_path: Path) -> None:
    result = _run_cli(tmp_path, "torch>=2.5.1\n", ".".join(map(str, sys.version_info[:3])))

    assert result.returncode == 1
    assert "not an exact pin or VCS requirement" in result.stdout


def test_cli_rejects_duplicate_lock_entry(tmp_path: Path) -> None:
    text = "torch==2.5.1+cu124\ntorch==2.6.0\n"
    result = _run_cli(tmp_path, text, ".".join(map(str, sys.version_info[:3])))

    assert result.returncode == 1
    assert "conflicting duplicate" in result.stdout


def test_editable_local_project_line_is_accepted() -> None:
    line = (
        "-e git+https://github.com/samaronejr/offshore-dl.git"
        "@fb5de25cd422465ccfc9a2f4483e0d1410d3a992#egg=offshore_dl"
    )
    assert parse(line + "\ntorch==2.5.1+cu124\n") == {"torch": "2.5.1+cu124"}


def test_foreign_editable_requirement_is_rejected() -> None:
    with pytest.raises(verifier.LockParseError, match="unexpected editable requirement"):
        parse("-e git+https://example.invalid/other.git@" + "b" * 40 + "#egg=other\n")


def test_editable_without_egg_fragment_is_rejected() -> None:
    with pytest.raises(verifier.LockParseError, match="unexpected editable requirement"):
        parse("-e /some/local/path\n")


def test_pip_freeze_failure_is_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args: object, **_kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="pip freeze", timeout=1)

    monkeypatch.setattr(verifier.subprocess, "run", _boom)

    with pytest.raises(verifier.LockParseError, match="could not be executed"):
        verifier.realized_freeze()


def test_pip_freeze_nonzero_exit_is_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=2, stdout="", stderr="broken")

    monkeypatch.setattr(verifier.subprocess, "run", _fail)

    with pytest.raises(verifier.LockParseError, match="pip freeze failed"):
        verifier.realized_freeze()


def test_committed_gpu_locks_parse_cleanly() -> None:
    for name in ("gpu.lock.txt", "gpu-runtime.lock.txt"):
        path = REPO_ROOT / "requirements" / name
        entries = parse(path.read_text(encoding="utf-8"), name)
        assert entries, f"{name} parsed to nothing"
        assert "torch" in entries


def test_bare_editable_local_project_is_accepted(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "offshore-dl"\nversion = "0.1.0"\n', encoding="utf-8"
    )

    assert parse(f"-e {tmp_path}\ntorch==2.5.1+cu124\n") == {"torch": "2.5.1+cu124"}


def test_bare_editable_foreign_project_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "something-else"\nversion = "0.1.0"\n', encoding="utf-8"
    )

    with pytest.raises(verifier.LockParseError, match="unexpected editable requirement"):
        parse(f"-e {tmp_path}\n")


def test_bare_editable_without_pyproject_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(verifier.LockParseError, match="unexpected editable requirement"):
        parse(f"-e {tmp_path / 'absent'}\n")
