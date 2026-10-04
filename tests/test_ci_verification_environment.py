from __future__ import annotations

import hashlib
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci import verification_environment as verification


def test_recorded_locks_and_wheels_match_independent_approved_identities() -> None:
    assert verification.verify_locks() == {
        "cpu_lock_sha256": "31b1896af3fc9ca82629f4aa88936f23829313608fae6cee1abbbaaefd7bd2ea",
        "verification_lock_sha256": "54d7d966a65ae19a72babc0765d6dfcfc6dd646d0402d73d7c1ef7b9d7301c6c",
    }
    assert [(wheel.name, wheel.version, wheel.sha256) for wheel in verification.wheel_sources()] == [
        ("jsonschema", "4.26.0", "d489f15263b8d200f8387e64b4c3a75f06629559fb73deb8fdfb525f2dab50ce"),
        ("jsonschema-specifications", "2025.9.1", "98802fee3a11ee76ecaca44429fda8a41bff98b00a0f2838151b113f210cc6fe"),
        ("referencing", "0.37.0", "381329a9f99628c9069361716891d34ad94af76e461dcb0335825aecc7692231"),
        ("rpds-py", "0.30.0", "33f559f3104504506a44bb666b93a33f5d33133765b0c216a5bf2f1e1503af89"),
    ]


@pytest.mark.parametrize("name", ["CPU_LOCK", "VERIFICATION_LOCK"])
def test_lock_tampering_is_refused_before_installation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    changed = tmp_path / "changed.lock.txt"
    changed.write_text("unapproved==1.0\n")
    monkeypatch.setattr(verification, name, changed)

    with pytest.raises(verification.VerificationEnvironmentError, match="expected .*, found"):
        verification.verify_locks()


def test_lock_precheck_requires_only_the_standard_library() -> None:
    result = subprocess.run(
        [sys.executable, "-S", "-c", "from scripts.ci.verification_environment import verify_locks; verify_locks()"],
        cwd=verification.ROOT, env=os.environ.copy(), capture_output=True, text=True,
        check=False, timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_real_parent_and_fresh_child_use_the_approved_validator_and_native_module() -> None:
    result = verification.preflight()
    assert result["status"] == "pass"
    assert result["parent"] == result["fresh_child"]
    parent = result["parent"]
    assert isinstance(parent, dict)
    assert parent["executable"] == sys.executable
    assert parent["validator_positive"] == 1
    assert parent["validator_negative"] == 4
    assert str(parent["native_rpds"]).endswith(".so")


@pytest.mark.parametrize("key,value", [("HF_HUB_OFFLINE", "0"), ("TRANSFORMERS_OFFLINE", "0"), ("CUDA_VISIBLE_DEVICES", "0")])
def test_runtime_probe_refuses_inactive_execution_controls(
    monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    monkeypatch.setenv(key, value)
    with pytest.raises(verification.VerificationEnvironmentError):
        verification.runtime_probe()


def test_original_pin_conflict_is_reported_without_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "conflicting.lock.txt"
    lock.write_text("attrs==0.0.1\n")
    monkeypatch.setattr(verification, "CPU_LOCK", lock)
    with pytest.raises(verification.VerificationEnvironmentError, match="original pin changed: attrs==0.0.1"):
        verification.verify_original_pins()


def test_original_vcs_commit_conflict_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "conflicting-vcs.lock.txt"
    lock.write_text("tirex-ts @ git+https://github.com/NX-AI/tirex@" + "0" * 40 + "\n")
    monkeypatch.setattr(verification, "CPU_LOCK", lock)
    with pytest.raises(verification.VerificationEnvironmentError, match="original VCS identity changed: tirex-ts"):
        verification.verify_original_pins()


def _synthetic_wheel(content: bytes) -> verification.Wheel:
    return verification.Wheel(
        "sentinel", "1.0", "sentinel-1.0-py3-none-any.whl",
        "https://files.pythonhosted.org/packages/synthetic/sentinel.whl",
        hashlib.sha256(content).hexdigest(),
    )


def test_retrieval_verifies_bytes_and_preserves_existing_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = b"synthetic wheel sentinel"
    wheel = _synthetic_wheel(content)
    monkeypatch.setattr(verification.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(content))
    verification.retrieve_wheels([wheel], tmp_path)
    assert (tmp_path / wheel.filename).read_bytes() == content
    with pytest.raises(FileExistsError):
        verification.retrieve_wheels([wheel], tmp_path)
    assert (tmp_path / wheel.filename).read_bytes() == content


@pytest.mark.parametrize("content,error", [(b"different bytes", "hash mismatch"), (b"x" * (2 * 1024 * 1024 + 1), "oversized")])
def test_retrieval_retains_failed_bytes_and_refuses_unapproved_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes, error: str
) -> None:
    wheel = _synthetic_wheel(b"approved synthetic bytes")
    monkeypatch.setattr(verification.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(content))
    with pytest.raises(verification.VerificationEnvironmentError, match=error):
        verification.retrieve_wheels([wheel], tmp_path)
    assert (tmp_path / wheel.filename).is_file()


def test_existing_verified_extension_cannot_be_reinstalled(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(verification, "retrieve_wheels", lambda *_args: calls.append("retrieval"))
    with pytest.raises(verification.VerificationEnvironmentError, match="installation will not be repeated"):
        verification.install_extension()
    assert calls == []


@pytest.mark.parametrize("drift", [False, True])
def test_installation_is_one_hash_required_offline_wheel_only_call_and_rejects_pin_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: bool
) -> None:
    before = {"original": [("1.0", '{"vcs_info":{"commit_id":"preserved"}}')]}
    after = {**before, **{name: [(version, None)] for name, version in verification.VERSIONS.items()}}
    if drift:
        after["original"] = [("2.0", None)]
    snapshots = iter([before, after])
    calls: list[tuple[list[str], dict[str, object]]] = []
    monkeypatch.setattr(verification, "snapshot", lambda: next(snapshots))
    monkeypatch.setattr(verification, "verify_original_pins", lambda: None)
    monkeypatch.setattr(verification.tempfile, "mkdtemp", lambda **_kwargs: str(tmp_path))
    monkeypatch.setattr(verification, "retrieve_wheels", lambda *_args: None)
    monkeypatch.setattr(verification, "preflight", lambda: {"status": "pass"})

    def fake_pip(arguments: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((arguments, kwargs))
        return subprocess.CompletedProcess(arguments, 0)

    monkeypatch.setattr(verification.subprocess, "run", fake_pip)
    if drift:
        with pytest.raises(verification.VerificationEnvironmentError, match="changed an original package identity"):
            verification.install_extension()
        assert not (tmp_path / "verification-environment.json").exists()
    else:
        result = verification.install_extension()
        assert result["original_packages_unchanged"] is True
        assert (tmp_path / "verification-environment.json").is_file()
    assert calls == [(
        [sys.executable, "-m", "pip", "install", "--no-index", "--no-cache-dir", "--no-deps",
         "--only-binary=:all:", "--require-hashes", "--find-links", str(tmp_path), "-r", str(verification.VERIFICATION_LOCK)],
        {"check": True, "timeout": 180},
    )]


def test_failed_retrieval_never_reaches_pip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(verification, "snapshot", dict)
    monkeypatch.setattr(verification.tempfile, "mkdtemp", lambda **_kwargs: str(tmp_path))
    monkeypatch.setattr(verification.subprocess, "run", lambda *_args, **_kwargs: calls.append("pip"))

    def reject_retrieval(*_args: object) -> None:
        raise verification.VerificationEnvironmentError("verification wheel hash mismatch: sentinel")

    monkeypatch.setattr(verification, "retrieve_wheels", reject_retrieval)
    with pytest.raises(verification.VerificationEnvironmentError, match="hash mismatch"):
        verification.install_extension()
    assert calls == []
