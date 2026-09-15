"""Tests for the login-node staging script ``stage_campaign_root.sh``.

Every case runs the script with ``cwd`` set to a non-repository temp
directory, exactly as it will run on the SDumont2nd login node.  All
fixtures are deterministic: a real git bundle built in a temp repo, 13
small data files, and a 1 KiB fake SIF.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/forecasting_sd2_direct_launch/stage_campaign_root.sh"
BUNDLE_REF = "refs/omo-compute/forecasting-preprocessing-hotpath-v1"
SIF_BYTES = b"fake-sif-payload" * 64  # 1 KiB deterministic stand-in


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _build_source_bundle(
    tmp_path: Path, *, include_head: bool = True
) -> tuple[bytes, str, str]:
    """Create a real git bundle in a temp repo; return (bytes, commit, tree)."""
    repo = tmp_path / "src-repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "test")
    (repo / "configs").mkdir()
    (repo / "configs/base.yaml").write_text("seed: 42\n", encoding="utf-8")
    (repo / "scripts").mkdir()
    (repo / "scripts/run_production_ganymede.py").write_text("# stub\n", encoding="utf-8")
    (repo / ".gitignore").write_text("data/\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fixture")
    _git(repo, "update-ref", BUNDLE_REF, "HEAD")
    bundle = tmp_path / "hotpath-v1.bundle"
    refs = ["HEAD", BUNDLE_REF] if include_head else [BUNDLE_REF]
    _git(repo, "bundle", "create", str(bundle), *refs)
    commit = _git(repo, "rev-parse", "HEAD")
    tree = _git(repo, "rev-parse", "HEAD^{tree}")
    return bundle.read_bytes(), commit, tree


def _data_files() -> list[tuple[str, bytes]]:
    files = [(f"data/processed/ganymede/file_{i:02d}.parquet", f"ganymede-{i}".encode()) for i in range(8)]
    files += [(f"data/processed/volve/file_{i:02d}.parquet", f"volve-{i}".encode()) for i in range(5)]
    return files


def _stage_root(
    tmp_path: Path,
    *,
    bundle_bytes: bytes | None = None,
    commit: str | None = None,
    tree: str | None = None,
    sif_path: Path | None = None,
) -> Path:
    """Build a complete campaign root under ``tmp_path``; return the root."""
    if bundle_bytes is None or commit is None or tree is None:
        bundle_bytes, commit, tree = _build_source_bundle(tmp_path)

    root = tmp_path / "campaign-root"
    (root / "source").mkdir(parents=True)
    (root / "source/hotpath-v1.bundle").write_bytes(bundle_bytes)
    (root / "bin").mkdir()
    (root / "bin/slurm_forecasting_cell.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (root / "bin/gpu_gate.py").write_text("# gate\n", encoding="utf-8")

    files = _data_files()
    for rel, content in files:
        target = root / "data/processed" / rel.removeprefix("data/processed/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    manifest_bytes = json.dumps({"schema": "fixture-manifest", "cells": []}, sort_keys=True).encode()
    (root / "manifest.json").write_bytes(manifest_bytes)
    (root / "immutable-identities.json").write_text(
        json.dumps({"data_file_count": 13}), encoding="utf-8"
    )

    if sif_path is not None:
        sif_path.parent.mkdir(parents=True, exist_ok=True)
        sif_path.write_bytes(SIF_BYTES)
        candidates = [str(sif_path)]
    else:
        candidates = [str(tmp_path / "sif-store/offshore-dl_train.sif")]

    campaign = {
        "schema": "fsd2-campaign-v1",
        "campaign": "fsd2-test",
        "manifest": {"local_path": str(root / "manifest.json"), "sha256": _sha256(manifest_bytes)},
        "compute_source": {
            "commit": commit,
            "tree": tree,
            "bundle_local_path": str(root / "source/hotpath-v1.bundle"),
            "bundle_sha256": _sha256(bundle_bytes),
            "bundle_ref": BUNDLE_REF,
        },
        "sif": {
            "sha256": _sha256(SIF_BYTES),
            "candidate_remote_paths": candidates,
        },
        "data": {
            "files": [{"path": rel, "sha256": _sha256(content)} for rel, content in files],
            "fingerprints": {"ganymede": "g", "volve": "v"},
        },
    }
    (root / "campaign.json").write_text(json.dumps(campaign, indent=2), encoding="utf-8")
    return root


def _run(root: Path, cwd: Path, search_root: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["FSD2_SIF_SEARCH_ROOT"] = str(search_root)
    return subprocess.run(
        ["bash", str(SCRIPT), str(root)],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _snapshot(root: Path) -> dict[str, int]:
    return {
        str(p.relative_to(root)): p.stat().st_mtime_ns
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@pytest.fixture(autouse=True)
def _restore_write_bits(tmp_path: Path):
    """Undo the script's ``chmod -R a-w`` seal so tmp_path cleanup works."""
    yield
    subprocess.run(["chmod", "-R", "u+w", str(tmp_path)], check=False)


@pytest.fixture()
def workdir(tmp_path: Path) -> Path:
    """A cwd that is guaranteed not to be inside a git repository."""
    cwd = tmp_path / "login-node-cwd"
    cwd.mkdir()
    return cwd


@pytest.fixture()
def search_root(tmp_path: Path) -> Path:
    """Empty stand-in for the scratch tree scanned by the find fallback."""
    root = tmp_path / "scratch-search"
    root.mkdir()
    return root


class TestStaging:
    def test_happy_path_stages_checkout_data_and_sif(
        self, tmp_path: Path, workdir: Path, search_root: Path
    ) -> None:
        sif_path = tmp_path / "sif-store/offshore-dl_train.sif"
        root = _stage_root(tmp_path, sif_path=sif_path)

        proc = _run(root, workdir, search_root)

        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip().endswith("STAGING=passed")
        receipt = json.loads((root / "staging-receipt.json").read_text(encoding="utf-8"))
        campaign = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
        assert receipt["schema"] == "fsd2-staging-v1"
        assert receipt["root"] == str(root)
        assert receipt["checkout_head"] == campaign["compute_source"]["commit"]
        assert receipt["checkout_tree"] == campaign["compute_source"]["tree"]
        assert receipt["porcelain_empty"] is True
        assert receipt["data_files_verified"] == 13
        assert receipt["sif_path"] == str(root / "sif/offshore-dl_train.sif")
        assert receipt["sif_sha256"] == campaign["sif"]["sha256"]
        assert receipt["sif_source"] == str(sif_path)
        assert receipt["manifest_sha256"] == campaign["manifest"]["sha256"]
        assert receipt["campaign_sha256"] == _sha256(
            (root / "campaign.json").read_bytes()
        )
        assert set(receipt["bin"]) == {"slurm_forecasting_cell.sh", "gpu_gate.py"}
        assert receipt["bin"]["gpu_gate.py"] == _sha256(b"# gate\n")
        # The checkout is sealed read-only and the bind target exists.
        tracked = root / "checkout/configs/base.yaml"
        assert tracked.is_file()
        assert not stat.S_IMODE(tracked.stat().st_mode) & 0o222
        assert not stat.S_IMODE((root / "checkout/.git/HEAD").stat().st_mode) & 0o222
        assert (root / "checkout/data/processed").is_dir()
        for name in ("logs", "results", "receipts", "accounting", "submissions", "sif"):
            assert (root / name).is_dir()
        assert (root / "submissions.jsonl").is_file()

    @pytest.mark.parametrize("existing_invalid_checkout", [False, True])
    def test_bundle_with_only_non_heads_ref_stages_pinned_content(
        self,
        tmp_path: Path,
        workdir: Path,
        search_root: Path,
        existing_invalid_checkout: bool,
    ) -> None:
        bundle_bytes, commit, tree = _build_source_bundle(tmp_path, include_head=False)
        root = _stage_root(
            tmp_path,
            bundle_bytes=bundle_bytes,
            commit=commit,
            tree=tree,
            sif_path=tmp_path / "sif-store/offshore-dl_train.sif",
        )
        assert _git(
            tmp_path / "src-repo", "bundle", "list-heads", str(root / "source/hotpath-v1.bundle")
        ) == f"{commit} {BUNDLE_REF}"
        checkout = root / "checkout"
        old_checkout_marker = checkout / ".git/old-checkout"
        if existing_invalid_checkout:
            _ = _git(root, "init", "-q", str(checkout))
            _ = old_checkout_marker.write_bytes(b"incomplete staging")

        proc = _run(root, workdir, search_root)

        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip().endswith("STAGING=passed")
        assert not old_checkout_marker.exists()
        assert _git(checkout, "rev-parse", BUNDLE_REF) == commit
        assert _git(checkout, "rev-parse", "HEAD") == commit
        assert _git(checkout, "rev-parse", "HEAD^{tree}") == tree
        assert (checkout / ".git/HEAD").read_text(encoding="utf-8").strip() == commit
        assert _git(checkout, "status", "--porcelain=v1", "--untracked-files=all") == ""
        assert (checkout / "configs/base.yaml").read_bytes() == (
            tmp_path / "src-repo/configs/base.yaml"
        ).read_bytes()
        receipt: dict[str, object] = json.loads(
            (root / "staging-receipt.json").read_text(encoding="utf-8")
        )
        assert receipt["checkout_head"] == commit
        assert receipt["checkout_tree"] == tree
        assert receipt["porcelain_empty"] is True

    def test_rerun_refuses_already_staged_without_touching_files(
        self, tmp_path: Path, workdir: Path, search_root: Path
    ) -> None:
        root = _stage_root(tmp_path, sif_path=tmp_path / "sif-store/offshore-dl_train.sif")
        first = _run(root, workdir, search_root)
        assert first.returncode == 0, first.stderr
        before = _snapshot(root)

        second = _run(root, workdir, search_root)

        assert second.returncode == 11
        assert "ALREADY_STAGED" in second.stderr
        assert _snapshot(root) == before

    def test_bad_data_hash_fails_closed(
        self, tmp_path: Path, workdir: Path, search_root: Path
    ) -> None:
        root = _stage_root(tmp_path, sif_path=tmp_path / "sif-store/offshore-dl_train.sif")
        victim = root / "data/processed/ganymede/file_00.parquet"
        victim.write_bytes(b"tampered")

        proc = _run(root, workdir, search_root)

        assert proc.returncode == 69
        assert "DATA_MISMATCH=data/processed/ganymede/file_00.parquet" in proc.stderr
        assert not (root / "staging-receipt.json").exists()

    def test_missing_sif_reports_rebuild_then_resumes_without_recloning(
        self, tmp_path: Path, workdir: Path, search_root: Path
    ) -> None:
        root = _stage_root(tmp_path, sif_path=None)  # candidate path absent

        first = _run(root, workdir, search_root)

        assert first.returncode == 10
        assert "SIF_REBUILD_REQUIRED" in first.stdout
        status = json.loads((root / "staging-status.json").read_text(encoding="utf-8"))
        assert status["step"] == "sif_resolution"
        assert status["detail"] == "SIF_REBUILD_REQUIRED"
        assert not (root / "staging-receipt.json").exists()
        # The rebuild path leaves the journal and log directory behind.
        assert (root / "submissions.jsonl").is_file()
        assert (root / "logs").is_dir()
        head_mtime = (root / "checkout/.git/HEAD").stat().st_mtime_ns

        # Simulate todo 8's rebuild: the SIF lands at the destination path.
        dest = root / "sif/offshore-dl_train.sif"
        dest.write_bytes(SIF_BYTES)

        second = _run(root, workdir, search_root)

        assert second.returncode == 0, second.stderr
        assert "STAGING=passed" in second.stdout
        receipt = json.loads((root / "staging-receipt.json").read_text(encoding="utf-8"))
        assert receipt["sif_source"] == "rebuilt"
        # The verified checkout was reused, not re-cloned.
        assert (root / "checkout/.git/HEAD").stat().st_mtime_ns == head_mtime

    def test_corrupt_bundle_fails_in_clone_verify(
        self, tmp_path: Path, workdir: Path, search_root: Path
    ) -> None:
        bundle_bytes, commit, tree = _build_source_bundle(tmp_path)
        # Corrupt the ref name in the bundle header (same length, pack intact)
        # and bypass the sha256 gate by recording the corrupted bytes' hash.
        corrupted = bundle_bytes.replace(
            BUNDLE_REF.encode(), BUNDLE_REF[:-1].encode() + b"X"
        )
        assert len(corrupted) == len(bundle_bytes) and corrupted != bundle_bytes
        root = _stage_root(
            tmp_path,
            bundle_bytes=corrupted,
            commit=commit,
            tree=tree,
            sif_path=tmp_path / "sif-store/offshore-dl_train.sif",
        )

        proc = _run(root, workdir, search_root)

        assert proc.returncode == 65
        assert "BUNDLE_INVALID" in proc.stderr
        # The clone itself succeeded; the in-clone verify exposed the bundle.
        assert (root / "checkout/.git").is_dir()
        assert not (root / "staging-receipt.json").exists()
