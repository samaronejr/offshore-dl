"""Shared ignore policy keeps source and evidence paths visible to Git."""

import subprocess
from pathlib import Path


def test_shared_ignore_policy_preserves_source_and_evidence(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    (tmp_path / ".gitignore").write_bytes((root / ".gitignore").read_bytes())
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    trackable = {
        ".gitignore",
        ".dockerignore",
        "AGENTS.md",
        "src/offshore_dl/AGENTS.md",
        "scripts/new_script.py",
        "scripts/ci/new_check.py",
        "docs/new_document.md",
        "docs/rrv1_image_publication.md",
        "docs/rrv1_discovery/new_manifest.json",
        "src/offshore_dl/data/new.py",
        "configs/data/new.yaml",
        "tests/fixtures/data/sample.csv",
        "tests/fixtures/tiny.pt",
        "tests/fixtures/tiny.npy",
        "reports/forecasting_repair/sd2/repaired-v1/campaign/raw/probe.log",
        "reports/forecasting_repair/sd2/repaired-v1/campaign/raw/probe.log.sha256",
    }
    ignored = {
        "data/raw/example.parquet",
        "data/processed/example.parquet",
        ".venv/lib/example.py",
        "src/offshore_dl/__pycache__/example.pyc",
        ".pytest_cache/v/cache/nodeids",
        ".env",
        "docker/.env",
        "logs/runtime.log",
    }
    result = subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "core.excludesFile=/dev/null",
            "check-ignore",
            "--no-index",
            "--stdin",
        ],
        input="\n".join(sorted(trackable | ignored)) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert set(result.stdout.splitlines()) == ignored
