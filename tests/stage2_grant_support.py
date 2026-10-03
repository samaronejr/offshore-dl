"""Shared fixtures for the Stage-2 CPU-lane grant tests; never remote.

Builds synthetic grants through the REAL offline renderer (the same path the
operator uses to fill the template) and synthetic result envelopes for the
validator. All identities are declared synthetic; nothing here authorizes or
contacts a cluster.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from scripts.lib.stage2_grant import FixedGrant, load_grant

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "docs/templates/stage2_fixed_grant.template.json"
SUBMIT = ROOT / "scripts/submit_3w_stage2.sh"
VALIDATE = ROOT / "scripts/validate_3w_stage2_results.py"
GRANT_LIB = ROOT / "scripts/lib/stage2_grant.py"
VARIANTS = ["wavelet_rf", "physics_rf", "window360_rf", "window1440_rf"]
PYTHON = sys.executable


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_tools(tmp: Path) -> Path:
    """Fake scheduler tools plus a python3 bound to this interpreter."""
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3").symlink_to(PYTHON)
    for name in ("sbatch", "squeue", "sacct", "scancel"):
        tool = bin_dir / name
        tool.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\nexec "
            + shlex.join([PYTHON, str(ROOT / "tests/stage2_slurm_fakes.py"), name])
            + ' "$@"\n'
        )
        tool.chmod(0o700)
    return bin_dir


def make_runtime(tmp: Path) -> dict[str, str]:
    """Synthetic runtime paths the granted exports carry."""
    project = tmp / "project"
    dataset = tmp / "dataset"
    cache = tmp / "cache"
    for path in (project, dataset, cache):
        path.mkdir(parents=True)
    sif = tmp / "fixture.sif"
    sif.write_bytes(b"fixture container")
    return {
        "PROJECT": str(project),
        "DATASET": str(dataset),
        "SIF": str(sif),
        "FEATURE_CACHE": str(cache),
    }


def make_env(tmp: Path) -> dict[str, str]:
    bin_dir = make_tools(tmp)
    env = {
        **os.environ,
        "PATH": str(bin_dir) + ":" + os.environ["PATH"],
        "HOME": str(tmp),
        "FAKE_ARGV_LOG": str(tmp / "argv.jsonl"),
        **make_runtime(tmp),
    }
    return env


def render_line(env: dict[str, str], grant_path: Path, variant: str) -> str:
    result = subprocess.run(
        [
            "bash",
            str(SUBMIT),
            "--render-sbatch-lines",
            "--grant",
            str(grant_path),
            "--variant",
            variant,
            "--render-script-dir",
            str(ROOT / "scripts"),
            "--render-grant-path",
            os.path.realpath(grant_path),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    lines = json.loads(result.stdout)
    return lines[variant][0]


def make_grant(tmp: Path, env: dict[str, str]) -> tuple[Path, FixedGrant]:
    """Fill the template through the real renderer; synthetic data only."""
    template = json.loads(TEMPLATE.read_text())
    now = datetime.now(UTC)
    repl: dict[str, object] = {
        "<ISSUED_UTC>": (now - timedelta(days=1)).isoformat(),
        "<EXPIRES_UTC>": (now + timedelta(days=30)).isoformat(),
        "<OWNER_STATEMENT_VERBATIM>": "LOCAL OFFLINE TEMPLATE TEST ONLY; NO ALLOCATIONS AUTHORIZED",
        "<OWNER_SESSION_ID>": "local-stage2-template-test",
        "<SOURCE_COMMIT>": "a" * 40,
        "<SOURCE_TREE>": "b" * 40,
        "<SIF_SHA256>": "c" * 64,
        "<DATASET_FINGERPRINT>": "d" * 64,
        "<DATASET_MANIFEST_SHA256>": "e" * 64,
        "<BASE_CONFIG_SHA256>": "f" * 64,
        "<MODEL_CONFIG_SHA256>": "1" * 64,
        "<MAX_HOURS_PER_VARIANT>": 12,
        "<MAX_HOURS_TOTAL>": 48,
        "<STORAGE_CAP_BYTES_PER_ROOT>": 60000000000,
    }
    for index, variant in enumerate(VARIANTS):
        prefix = variant.upper()
        root = tmp / "results" / variant
        root.mkdir(parents=True)
        repl[f"<{prefix}_CAMPAIGN_ID>"] = f"local-stage2-{variant}"
        repl[f"<{prefix}_RESULTS_ROOT>"] = str(root)
        repl[f"<{prefix}_DATA_CONFIG_SHA256>"] = f"{index + 2:064d}"
        repl[f"<{prefix}_FEATURE_CACHE_KEY>"] = hashlib.sha256(
            f"cache-{variant}".encode()
        ).hexdigest()

    def fill(value: object) -> object:
        if isinstance(value, dict):
            return {key: fill(item) for key, item in value.items()}
        if isinstance(value, list):
            return [fill(item) for item in value]
        if isinstance(value, str) and value.startswith("<"):
            # sbatch-line placeholders stay unfilled in the skeleton; the
            # renderer's output replaces them below.
            return repl.get(value, value)
        return value

    grant = fill(template)
    assert isinstance(grant, dict)
    grant_path = tmp / "grant.json"
    grant_path.write_text(json.dumps(grant))
    lines = {variant: [render_line(env, grant_path, variant)] for variant in VARIANTS}
    grant["sbatch_lines"] = lines
    grant["sbatch_lines_sha256"] = hashlib.sha256(
        json.dumps(lines, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    grant_path.write_text(json.dumps(grant))
    return grant_path, load_grant(str(grant_path))


def make_result(tmp: Path, grant: FixedGrant, variant: str) -> Path:
    """A synthetic complete result + publication receipt for one variant."""
    root = Path(grant["results_root"][variant])
    root.mkdir(parents=True, exist_ok=True)
    metrics = {
        "accuracy": 0.5,
        "f1_macro": 0.4,
        "f1_weighted": 0.45,
        "auc_pr": None,
        "auc_pr_valid": False,
        "auc_pr_unavailable_reason": "single_class_fold",
        "edr": 0.3,
    }
    aggregate: dict[str, object] = {
        "cv_aggregate_schema_version": 1,
        "cv_dispersion_definition": {"std": "population"},
    }
    for name in ("accuracy", "f1_macro", "f1_weighted", "auc_pr", "edr"):
        aggregate.update(
            {
                f"{name}_mean": 0.4 if name != "auc_pr" else None,
                f"{name}_std": 0.01,
                f"{name}_valid_count": 4 if name == "auc_pr" else 5,
                f"{name}_invalid_count": 0,
                f"{name}_missing_count": 0,
                f"{name}_expected_count": 5,
                f"{name}_coverage": 1.0,
                f"{name}_std_valid": True,
                f"{name}_unavailable_reason": "single_class_fold"
                if name == "auc_pr"
                else None,
            }
        )
    result = {
        "schema": "offshore_dl.stage2_fixed_result",
        "schema_version": 1,
        "variant": variant,
        "campaign_id": grant["campaign_ids"][variant],
        "feature_variant": {
            "wavelet_rf": "wavelet",
            "physics_rf": "physics",
            "window360_rf": "window360",
            "window1440_rf": "window1440",
        }[variant],
        "data_config": {
            "wavelet_rf": "configs/data/3w_wavelet.yaml",
            "physics_rf": "configs/data/3w_physics.yaml",
            "window360_rf": "configs/data/3w_window_360.yaml",
            "window1440_rf": "configs/data/3w_window_1440.yaml",
        }[variant],
        "model_config": "configs/models/random_forest.yaml",
        "source": dict(grant["source"]),
        "sif_sha256": grant["sif_sha256"],
        "dataset_fingerprint": grant["dataset_fingerprint"],
        "dataset_manifest_sha256": grant["dataset_manifest_sha256"],
        "config_sha256": {
            "base": grant["config_sha256"]["base"],
            "data": grant["config_sha256"]["data"][variant],
            "model": grant["config_sha256"]["model"][variant],
        },
        "feature_cache": {
            "authorized_key": grant["feature_cache_keys"][variant],
            "consumed_key": grant["feature_cache_keys"][variant],
            "outcome": "HIT",
        },
        "holdout": {
            "mode": "stratified_group",
            "test_ratio": 0.2,
            "seed": 42,
            "group_key": "instance_id",
        },
        "cv": {
            "n_folds": 5,
            "seed": 42,
            "mode": "stratified_group",
            "group_key": "instance_id",
        },
        "n_cv_folds": 5,
        "n_train": 800,
        "n_test": 200,
        "test_metrics": dict(metrics),
        "cv_fold_results": [
            {"fold_idx": index, "metrics": dict(metrics)} for index in range(5)
        ],
        "cv_aggregate": aggregate,
        "test_predictions": [0] * 200,
        "test_targets": [0] * 200,
        "test_instance_ids": ["WELL-00001"] * 200,
        "test_probability_columns": list(range(10)),
    }
    result_path = root / "result.json"
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False))
    receipt = {
        "schema": "offshore_dl.stage2_publication_receipt",
        "schema_version": 1,
        "variant": variant,
        "campaign_id": grant["campaign_ids"][variant],
        "published_utc": "2026-09-16T00:00:00+00:00",
        "artifacts": {"result.json": sha(result_path)},
    }
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2))
    (root / "STATE.json").write_text(json.dumps({"status": "COMPLETE"}))
    return root


def argv_log(env: dict[str, str], tool: str) -> list[list[str]]:
    path = Path(env["FAKE_ARGV_LOG"])
    if not path.exists():
        return []
    return [
        row["argv"]
        for row in (json.loads(line) for line in path.read_text().splitlines())
        if row["tool"] == tool
    ]
