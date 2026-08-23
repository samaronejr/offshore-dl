#!/usr/bin/env python3
"""Emit and validate two-phase campaign reproducibility receipts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Final
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from offshore_dl.campaigns.execution_identity import TokenVerifier
from offshore_dl.campaigns.manifest import (
    CampaignManifest,
    CampaignManifestError,
    _canonical_json,
    _strict_json_loads,
)
from offshore_dl.campaigns.receipt_v3 import (
    RECEIPT_SCHEMA_VERSION_V2 as RECEIPT_SCHEMA_VERSION_V2_ALIAS,
)
from offshore_dl.campaigns.receipt_v3 import (
    RECEIPT_SCHEMA_VERSION_V3 as RECEIPT_SCHEMA_VERSION_V3_ALIAS,
)
from offshore_dl.campaigns.receipt_v3 import (
    V3_EXTRA_KEYS,
    ReceiptV3Error,
    validate_v3_sections,
)
from offshore_dl.utils.atomic_output import atomic_write_text
from offshore_dl.utils.serialization import JsonValue

RECEIPT_SCHEMA_VERSION: Final = 2
RECEIPT_SCHEMA_VERSION_V2: Final = RECEIPT_SCHEMA_VERSION_V2_ALIAS
RECEIPT_SCHEMA_VERSION_V3: Final = RECEIPT_SCHEMA_VERSION_V3_ALIAS
ENV_VAR_NAMES: Final = (
    "PYTHONPATH",
    "CUBLAS_WORKSPACE_CONFIG",
    "OFFSHORE_DL_RESULTS_DIR",
    "MLFLOW_TRACKING_URI",
    "HF_HOME",
    "OMP_NUM_THREADS",
)
SLURM_ENV_NAMES: Final = (
    "SLURM_JOB_ID",
    "SLURM_PARTITION",
    "SLURM_ARRAY_TASK_ID",
)
REQUIRED_KEYS: Final = frozenset(
    {
        "receipt_schema_version",
        "campaign_id",
        "manifest_hash",
        "cell_id",
        "attempt_id",
        "attempt_number",
        "results_root",
        "artifact_path",
        "artifact_sha256",
        "selected_well",
        "selected_well_token",
        "source_commit",
        "repository_tree_hash",
        "worktree_status_clean",
        "container_digest",
        "sif_sha256",
        "python_version",
        "pip_freeze_sha256",
        "environment_contract_sha256",
        "torch_version",
        "torch_cuda_version",
        "cuda_runtime",
        "gpu_model",
        "driver_version",
        "hostname",
        "venue",
        "slurm_job_id",
        "slurm_partition",
        "slurm_array_task_id",
        "dataset_fingerprints",
        "config_hashes",
        "env_vars",
        "seed",
        "strict_determinism",
        "started_utc",
        "finished_utc",
        "exit_code",
    }
)
REQUIRED_KEYS_V3: Final = REQUIRED_KEYS | V3_EXTRA_KEYS
_GIT_HASH: Final = re.compile(r"^[0-9a-f]{40}$")
_SHA256: Final = re.compile(r"^sha256:[0-9a-f]{64}$")
_UTC_TIMESTAMP: Final = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class ReceiptError(Exception):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime(  # noqa: UP017 - VM host supports Python 3.10
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _short_reason(error: object) -> str:
    reason = " ".join(str(error).split())
    return reason[:200] or type(error).__name__


def _warn_probe(probe: str, reason: object) -> None:
    print(
        _canonical_json(
            {
                "event": "receipt-optional-probe-unavailable",
                "probe": probe,
                "reason": _short_reason(reason),
            }
        ),
        file=sys.stderr,
    )


def _git(*arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ReceiptError(f"git {' '.join(arguments)} failed: {_short_reason(error)}") from error
    if result.returncode != 0:
        reason = result.stderr.strip() or f"exit code {result.returncode}"
        raise ReceiptError(f"git {' '.join(arguments)} failed: {_short_reason(reason)}")
    return result.stdout.strip()


def _git_provenance() -> tuple[str, str, bool]:
    source_commit = _git("rev-parse", "HEAD")
    repository_tree_hash = _git("rev-parse", "HEAD^{tree}")
    worktree_status_clean = not _git("status", "--porcelain")
    if _GIT_HASH.fullmatch(source_commit) is None:
        raise ReceiptError("git rev-parse HEAD did not return a 40-hex commit")
    if _GIT_HASH.fullmatch(repository_tree_hash) is None:
        raise ReceiptError("git rev-parse HEAD^{tree} did not return a 40-hex tree hash")
    return source_commit, repository_tree_hash, worktree_status_clean


def _probe_pip_freeze() -> str | None:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        _warn_probe("pip-freeze", error)
        return None
    if result.returncode != 0:
        _warn_probe("pip-freeze", result.stderr.decode("utf-8", errors="replace"))
        return None
    return f"sha256:{hashlib.sha256(result.stdout).hexdigest()}"


def _probe_torch() -> tuple[str | None, str | None]:
    try:
        import torch
    except (ImportError, OSError, RuntimeError) as error:
        # A CPU/CUDA wheel mismatch raises OSError for a missing .so, not ImportError.
        _warn_probe("torch", error)
        return None, None
    torch_version = str(torch.__version__) or None
    torch_cuda_version = str(torch.version.cuda) if torch.version.cuda is not None else None
    return torch_version, torch_cuda_version


def _probe_cuda_runtime() -> str | None:
    for distribution in ("nvidia-cuda-runtime-cu12", "nvidia-cuda-runtime-cu11"):
        try:
            return importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
        except OSError as error:
            _warn_probe("cuda-runtime", error)
            return None
    cuda_version = os.environ.get("CUDA_VERSION")
    if cuda_version:
        return cuda_version
    _warn_probe("cuda-runtime", "no CUDA runtime package or CUDA_VERSION was available")
    return None


def _probe_nvidia_smi() -> tuple[str | None, str | None]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        _warn_probe("nvidia-smi", "command not found on PATH")
        return None, None
    try:
        result = subprocess.run(
            [
                executable,
                "--query-gpu=name,driver_version",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        _warn_probe("nvidia-smi", error)
        return None, None
    if result.returncode != 0:
        _warn_probe("nvidia-smi", result.stderr or f"exit code {result.returncode}")
        return None, None
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    parsed = [row.rsplit(",", 1) for row in rows]
    if not parsed or any(len(fields) != 2 for fields in parsed):
        _warn_probe("nvidia-smi", "query returned no parseable GPU rows")
        return None, None
    models = sorted({fields[0].strip() for fields in parsed if fields[0].strip()})
    drivers = sorted({fields[1].strip() for fields in parsed if fields[1].strip()})
    if not models or not drivers:
        _warn_probe("nvidia-smi", "query returned empty GPU or driver values")
        return None, None
    return "; ".join(models), "; ".join(drivers)


def _parse_json_object(text: str, field: str) -> dict[str, JsonValue]:
    try:
        value = _strict_json_loads(text, field)
    except ValueError as error:
        raise ReceiptError(str(error)) from error
    if not isinstance(value, dict):
        raise ReceiptError(f"{field} must be a JSON object")
    return value


def _require_nonempty_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ReceiptError(f"{field} must be a non-empty string")
    return value


def _require_nullable_string(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _require_nonempty_string(value, field)


def _validate_string_map(value: object, field: str) -> None:
    if not isinstance(value, dict):
        raise ReceiptError(f"{field} must be a JSON object")
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ReceiptError(f"{field} keys must be non-empty strings")
        _require_nonempty_string(item, f"{field}.{key}")


def validate_receipt_payload(payload: object) -> dict[str, JsonValue]:
    if not isinstance(payload, dict):
        raise ReceiptError("receipt root must be a JSON object")
    if payload.get("receipt_schema_version") == RECEIPT_SCHEMA_VERSION_V3:
        return _validate_receipt_v3(payload)
    return _validate_receipt_v2(payload)


def _validate_receipt_v2(payload: dict[str, JsonValue]) -> dict[str, JsonValue]:
    missing = REQUIRED_KEYS - payload.keys()
    additional = payload.keys() - REQUIRED_KEYS
    if missing:
        raise ReceiptError(f"receipt missing fields: {','.join(sorted(missing))}")
    if additional:
        raise ReceiptError(f"receipt has additional fields: {','.join(sorted(additional))}")
    if payload["receipt_schema_version"] != RECEIPT_SCHEMA_VERSION:
        raise ReceiptError("receipt_schema_version must be 2")
    for field in (
        "campaign_id",
        "manifest_hash",
        "cell_id",
        "attempt_id",
        "results_root",
        "artifact_path",
        "environment_contract_sha256",
        "python_version",
        "hostname",
    ):
        _require_nonempty_string(payload[field], field)
    for field in ("manifest_hash", "environment_contract_sha256"):
        if not _SHA256.fullmatch(str(payload[field])):
            raise ReceiptError(f"{field} must be sha256:<64-hex>")
    for field in ("source_commit", "repository_tree_hash"):
        value = _require_nonempty_string(payload[field], field)
        if _GIT_HASH.fullmatch(value) is None:
            raise ReceiptError(f"{field} must be a 40-hex git object id")
    attempt_number = payload["attempt_number"]
    if (
        isinstance(attempt_number, bool)
        or not isinstance(attempt_number, int)
        or attempt_number < 1
    ):
        raise ReceiptError("attempt_number must be a positive integer")
    if payload["attempt_id"] != f"{payload['cell_id']}/attempt-{attempt_number}":
        raise ReceiptError("attempt_id must match cell_id and attempt_number")
    seed = payload["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ReceiptError("seed must be an integer")
    if not isinstance(payload["worktree_status_clean"], bool):
        raise ReceiptError("worktree_status_clean must be a boolean")
    if not isinstance(payload["strict_determinism"], bool):
        raise ReceiptError("strict_determinism must be a boolean")
    for field in (
        "container_digest",
        "sif_sha256",
        "pip_freeze_sha256",
        "torch_version",
        "torch_cuda_version",
        "cuda_runtime",
        "gpu_model",
        "driver_version",
        "slurm_job_id",
        "slurm_partition",
        "slurm_array_task_id",
        "artifact_sha256",
        "selected_well",
        "selected_well_token",
    ):
        _require_nullable_string(payload[field], field)
    selected_well = payload["selected_well"]
    selected_well_token = payload["selected_well_token"]
    if selected_well is None:
        if selected_well_token is not None:
            raise ReceiptError("selected_well_token requires selected_well")
    elif selected_well_token != quote(str(selected_well), safe=""):
        raise ReceiptError(
            "selected_well_token must canonically encode selected_well"
        )
    pip_freeze_sha256 = payload["pip_freeze_sha256"]
    if pip_freeze_sha256 is not None and (
        not isinstance(pip_freeze_sha256, str)
        or _SHA256.fullmatch(pip_freeze_sha256) is None
    ):
        raise ReceiptError("pip_freeze_sha256 must be null or sha256:<64-hex>")
    artifact_sha256 = payload["artifact_sha256"]
    if artifact_sha256 is not None and (
        not isinstance(artifact_sha256, str)
        or _SHA256.fullmatch(artifact_sha256) is None
    ):
        raise ReceiptError("artifact_sha256 must be null or sha256:<64-hex>")
    results_root = Path(str(payload["results_root"]))
    artifact_path = Path(str(payload["artifact_path"]))
    if (
        not results_root.is_absolute()
        or str(results_root.resolve(strict=False)) != str(results_root)
    ):
        raise ReceiptError("results_root must be a normalized absolute path")
    if (
        not artifact_path.is_absolute()
        or not artifact_path.resolve(strict=False).is_relative_to(results_root)
    ):
        raise ReceiptError("artifact_path must be contained by results_root")
    environment_contract = {
        "container_digest": payload["container_digest"],
        "sif_sha256": payload["sif_sha256"],
        "pip_freeze_sha256": payload["pip_freeze_sha256"],
    }
    expected_contract_hash = "sha256:" + hashlib.sha256(
        _canonical_json(environment_contract).encode("utf-8")
    ).hexdigest()
    if payload["environment_contract_sha256"] != expected_contract_hash:
        raise ReceiptError("environment_contract_sha256 does not match receipt environment")
    venue = payload["venue"]
    if venue not in {"local", "hpc"}:
        raise ReceiptError("venue must be 'local' or 'hpc'")
    if venue == "local" and any(payload[field] is not None for field in (
        "slurm_job_id",
        "slurm_partition",
        "slurm_array_task_id",
    )):
        raise ReceiptError("local venue requires all SLURM fields to be null")
    _validate_string_map(payload["dataset_fingerprints"], "dataset_fingerprints")
    _validate_string_map(payload["config_hashes"], "config_hashes")
    env_vars = payload["env_vars"]
    if not isinstance(env_vars, dict):
        raise ReceiptError("env_vars must be a JSON object")
    if env_vars.keys() != set(ENV_VAR_NAMES):
        raise ReceiptError("env_vars must contain exactly the governed environment keys")
    for name in ENV_VAR_NAMES:
        _require_nullable_string(env_vars[name], f"env_vars.{name}")
    started_utc = _require_nonempty_string(payload["started_utc"], "started_utc")
    if _UTC_TIMESTAMP.fullmatch(started_utc) is None:
        raise ReceiptError("started_utc must be a second-precision UTC timestamp")
    finished_utc = payload["finished_utc"]
    exit_code = payload["exit_code"]
    if finished_utc is None and exit_code is None:
        return payload
    if not isinstance(finished_utc, str) or _UTC_TIMESTAMP.fullmatch(finished_utc) is None:
        raise ReceiptError("finished_utc must be null or a second-precision UTC timestamp")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        raise ReceiptError("exit_code must be null or an integer")
    return payload




def _validate_receipt_v3(payload: dict[str, JsonValue]) -> dict[str, JsonValue]:
    fields = REQUIRED_KEYS_V3
    missing = fields - payload.keys()
    additional = payload.keys() - fields
    if missing:
        raise ReceiptError(f"receipt missing fields: {','.join(sorted(missing))}")
    if additional:
        raise ReceiptError(f"receipt has additional fields: {','.join(sorted(additional))}")
    if payload["receipt_schema_version"] != RECEIPT_SCHEMA_VERSION_V3:
        raise ReceiptError("receipt_schema_version must be 3")
    for field in (
        "campaign_id",
        "manifest_hash",
        "cell_id",
        "attempt_id",
        "results_root",
        "artifact_path",
        "environment_contract_sha256",
        "python_version",
        "hostname",
    ):
        _require_nonempty_string(payload[field], field)
    for field in ("manifest_hash", "environment_contract_sha256"):
        if not _SHA256.fullmatch(str(payload[field])):
            raise ReceiptError(f"{field} must be sha256:<64-hex>")
    for field in ("source_commit", "repository_tree_hash"):
        value = _require_nonempty_string(payload[field], field)
        if _GIT_HASH.fullmatch(value) is None:
            raise ReceiptError(f"{field} must be a 40-hex git object id")
    attempt_number = payload["attempt_number"]
    if (
        isinstance(attempt_number, bool)
        or not isinstance(attempt_number, int)
        or attempt_number < 1
    ):
        raise ReceiptError("attempt_number must be a positive integer")
    if payload["attempt_id"] != f"{payload['cell_id']}/attempt-{attempt_number}":
        raise ReceiptError("attempt_id must match cell_id and attempt_number")
    seed = payload["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ReceiptError("seed must be an integer")
    if not isinstance(payload["worktree_status_clean"], bool):
        raise ReceiptError("worktree_status_clean must be a boolean")
    if not isinstance(payload["strict_determinism"], bool):
        raise ReceiptError("strict_determinism must be a boolean")
    for field in (
        "container_digest",
        "sif_sha256",
        "pip_freeze_sha256",
        "torch_version",
        "torch_cuda_version",
        "cuda_runtime",
        "gpu_model",
        "driver_version",
        "slurm_job_id",
        "slurm_partition",
        "slurm_array_task_id",
        "artifact_sha256",
        "selected_well",
        "selected_well_token",
    ):
        _require_nullable_string(payload[field], field)
    selected_well = payload["selected_well"]
    selected_well_token = payload["selected_well_token"]
    if selected_well is None:
        if selected_well_token is not None:
            raise ReceiptError("selected_well_token requires selected_well")
    elif selected_well_token != quote(str(selected_well), safe=""):
        raise ReceiptError(
            "selected_well_token must canonically encode selected_well"
        )
    pip_freeze_sha256 = payload["pip_freeze_sha256"]
    if pip_freeze_sha256 is not None and (
        not isinstance(pip_freeze_sha256, str)
        or _SHA256.fullmatch(pip_freeze_sha256) is None
    ):
        raise ReceiptError("pip_freeze_sha256 must be null or sha256:<64-hex>")
    artifact_sha256 = payload["artifact_sha256"]
    if artifact_sha256 is not None and (
        not isinstance(artifact_sha256, str)
        or _SHA256.fullmatch(artifact_sha256) is None
    ):
        raise ReceiptError("artifact_sha256 must be null or sha256:<64-hex>")
    results_root = Path(str(payload["results_root"]))
    artifact_path = Path(str(payload["artifact_path"]))
    if (
        not results_root.is_absolute()
        or str(results_root.resolve(strict=False)) != str(results_root)
    ):
        raise ReceiptError("results_root must be a normalized absolute path")
    if (
        not artifact_path.is_absolute()
        or not artifact_path.resolve(strict=False).is_relative_to(results_root)
    ):
        raise ReceiptError("artifact_path must be contained by results_root")
    try:
        validate_v3_sections(payload)
    except ReceiptV3Error as error:
        raise ReceiptError(f"receipt schema 3 invalid: {error}") from error
    _validate_string_map(payload["dataset_fingerprints"], "dataset_fingerprints")
    _validate_string_map(payload["config_hashes"], "config_hashes")
    env_vars = payload["env_vars"]
    if not isinstance(env_vars, dict):
        raise ReceiptError("env_vars must be a JSON object")
    if env_vars.keys() != set(ENV_VAR_NAMES):
        raise ReceiptError("env_vars must contain exactly the governed environment keys")
    for name in ENV_VAR_NAMES:
        _require_nullable_string(env_vars[name], f"env_vars.{name}")
    started_utc = _require_nonempty_string(payload["started_utc"], "started_utc")
    if _UTC_TIMESTAMP.fullmatch(started_utc) is None:
        raise ReceiptError("started_utc must be a second-precision UTC timestamp")
    finished_utc = payload["finished_utc"]
    exit_code = payload["exit_code"]
    if finished_utc is None and exit_code is None:
        return payload
    if not isinstance(finished_utc, str) or _UTC_TIMESTAMP.fullmatch(finished_utc) is None:
        raise ReceiptError("finished_utc must be null or a second-precision UTC timestamp")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        raise ReceiptError("exit_code must be null or an integer")
    return payload


def load_receipt(path: Path) -> dict[str, JsonValue]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ReceiptError(f"cannot read receipt {path}: {_short_reason(error)}") from error
    try:
        payload = _strict_json_loads(text, f"receipt {path}")
    except ValueError as error:
        raise ReceiptError(str(error)) from error
    validated = validate_receipt_payload(payload)
    canonical = _canonical_json(validated)
    if text not in {canonical, f"{canonical}\n"}:
        raise ReceiptError("receipt is not canonical JSON")
    return validated


def _write_receipt(path: Path, payload: object) -> None:
    validated = validate_receipt_payload(payload)
    atomic_write_text(path, f"{_canonical_json(validated)}\n")


def start_receipt(
    *,
    campaign_dir: Path,
    attempt_id: str,
    results_root: str | Path,
    container_digest: str | None,
    sif_sha256: str | None,
    dataset_fingerprints: dict[str, JsonValue],
    config_hashes: dict[str, JsonValue],
    seed: int,
    strict_determinism: bool,
) -> dict[str, JsonValue]:
    authority = CampaignManifest.load(campaign_dir)
    attempt = authority.attempt(attempt_id)
    writer = authority.worker(attempt_id, results_root=results_root)
    path = writer.execution_receipt_path
    if path.exists():
        raise ReceiptError(f"receipt already exists: {path}")
    source_commit, repository_tree_hash, worktree_status_clean = _git_provenance()
    if (
        source_commit != attempt["source_commit"]
        or repository_tree_hash != attempt["repository_tree_hash"]
    ):
        raise ReceiptError("git provenance does not match the immutable campaign plan")
    torch_version, torch_cuda_version = _probe_torch()
    gpu_model, driver_version = _probe_nvidia_smi()
    venue = "hpc" if any(name in os.environ for name in SLURM_ENV_NAMES) else "local"
    pip_freeze_sha256 = _probe_pip_freeze()
    manifest = authority.manifest()
    header = manifest.get("header")
    if not isinstance(header, dict):
        raise ReceiptError("manifest header is invalid")
    measured_contract = {
        "container_digest": container_digest,
        "sif_sha256": sif_sha256,
        "pip_freeze_sha256": pip_freeze_sha256,
    }
    if measured_contract != header.get("environment_contract"):
        raise ReceiptError("environment contract changed; create a new campaign revision")
    payload: dict[str, JsonValue] = {
        "receipt_schema_version": RECEIPT_SCHEMA_VERSION,
        "campaign_id": header["campaign_id"],
        "manifest_hash": authority.content_hash,
        "cell_id": attempt["cell_id"],
        "attempt_id": attempt["attempt_id"],
        "attempt_number": attempt["attempt_number"],
        "results_root": str(writer.results_root),
        "artifact_path": str(writer.artifact_path),
        "artifact_sha256": None,
        "selected_well": attempt["selected_well"],
        "selected_well_token": attempt["selected_well_token"],
        "source_commit": source_commit,
        "repository_tree_hash": repository_tree_hash,
        "worktree_status_clean": worktree_status_clean,
        "container_digest": container_digest,
        "sif_sha256": sif_sha256,
        "python_version": platform.python_version(),
        "pip_freeze_sha256": pip_freeze_sha256,
        "environment_contract_sha256": header["environment_contract_sha256"],
        "torch_version": torch_version,
        "torch_cuda_version": torch_cuda_version,
        "cuda_runtime": _probe_cuda_runtime(),
        "gpu_model": gpu_model,
        "driver_version": driver_version,
        "hostname": socket.gethostname(),
        "venue": venue,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID") or None,
        "slurm_partition": os.environ.get("SLURM_PARTITION") or None,
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID") or None,
        "dataset_fingerprints": dataset_fingerprints,
        "config_hashes": config_hashes,
        "env_vars": {name: os.environ.get(name) or None for name in ENV_VAR_NAMES},
        "seed": seed,
        "strict_determinism": strict_determinism,
        "started_utc": _utc_now(),
        "finished_utc": None,
        "exit_code": None,
    }
    validated = validate_receipt_payload(payload)
    writer.write_execution_receipt(validated)
    return payload


def finish_receipt(
    *,
    campaign_dir: Path,
    attempt_id: str,
    results_root: str | Path,
    exit_code: int,
) -> dict[str, JsonValue]:
    authority = CampaignManifest.load(campaign_dir)
    writer = authority.worker(attempt_id, results_root=results_root)
    path = writer.execution_receipt_path
    payload = load_receipt(path)
    if payload["finished_utc"] is not None or payload["exit_code"] is not None:
        raise ReceiptError("receipt is already finished")
    payload["finished_utc"] = _utc_now()
    payload["exit_code"] = exit_code
    if writer.artifact_path.is_file():
        payload["artifact_sha256"] = "sha256:" + hashlib.sha256(
            writer.artifact_path.read_bytes()
        ).hexdigest()
    validated = validate_receipt_payload(payload)
    writer.write_execution_receipt(validated)
    return payload


from offshore_dl.campaigns import receipt_emitter_v3 as _core

SCHEMA_V3_CAPABILITY = _core.SCHEMA_V3_CAPABILITY


def metadata_transport_factory() -> object:
    """Construct the concrete adapter directly.

    These must NOT delegate to the package core: _bind_adapters() rebinds the
    core's factories to these functions, so delegating back would recurse
    infinitely. Tests patch these names, which is why the cycle stayed hidden.
    """
    return _core.HttpMetadataTransport()


def token_verifier_factory() -> TokenVerifier:
    return _core.GoogleTokenVerifier()


def sif_token_verifier_factory(runtime: Path, sif_path: Path) -> TokenVerifier:
    return _core.SifGoogleTokenVerifier(runtime=runtime, sif_path=sif_path)


def command_runner_factory() -> object:
    return _core.SubprocessCommandRunner()


def clock_factory() -> object:
    return _core.SystemClock()


def _bind_adapters() -> None:
    """Route the package core through this module's (test-patchable) factories."""
    _core.metadata_transport_factory = metadata_transport_factory
    _core.token_verifier_factory = token_verifier_factory
    _core.command_runner_factory = command_runner_factory
    _core.clock_factory = clock_factory


def start_receipt_v3(
    *,
    campaign_dir: Path,
    attempt_id: str,
    results_root: str | Path,
    sif_path: Path,
    repository_root: Path,
    dataset_fingerprints: dict[str, JsonValue],
    config_hashes: dict[str, JsonValue],
    seed: int,
    strict_determinism: bool,
    container_runtime_path: Path | None = None,
    verify_identity_token_in_sif: bool = False,
) -> dict[str, JsonValue]:
    _bind_adapters()
    try:
        return _core.start_receipt_v3(
            campaign_dir=campaign_dir, attempt_id=attempt_id,
            results_root=results_root, sif_path=sif_path,
            repository_root=repository_root,
            dataset_fingerprints=dataset_fingerprints, config_hashes=config_hashes,
            seed=seed, strict_determinism=strict_determinism,
            env_var_names=ENV_VAR_NAMES, git_provenance=_git_provenance,
            utc_now=_utc_now, validate_payload=validate_receipt_payload,
            container_runtime_path=container_runtime_path,
            token_verifier_builder=(
                sif_token_verifier_factory
                if verify_identity_token_in_sif
                else None
            ),
        )
    except _core.EmitterError as error:
        raise ReceiptError(str(error)) from error
    except (ReceiptV3Error, CampaignManifestError):
        raise
    except Exception as error:
        raise ReceiptError(
            f"schema-3 start failed: {type(error).__name__}: {error}"
        ) from error


def finish_receipt_v3(
    *,
    campaign_dir: Path,
    attempt_id: str,
    results_root: str | Path,
    exit_code: int,
    sif_path: Path,
    repository_root: Path,
    container_runtime_path: Path | None = None,
    verify_identity_token_in_sif: bool = False,
) -> dict[str, JsonValue]:
    _bind_adapters()
    try:
        return _core.finish_receipt_v3(
            campaign_dir=campaign_dir, attempt_id=attempt_id,
            results_root=results_root, exit_code=exit_code, sif_path=sif_path,
            repository_root=repository_root, load_receipt=load_receipt,
            git_provenance=_git_provenance, utc_now=_utc_now, validate_payload=validate_receipt_payload,
            container_runtime_path=container_runtime_path,
            token_verifier_builder=(
                sif_token_verifier_factory
                if verify_identity_token_in_sif
                else None
            ),
        )
    except _core.EmitterError as error:
        raise ReceiptError(str(error)) from error
    except (ReceiptV3Error, CampaignManifestError):
        raise
    except Exception as error:
        raise ReceiptError(
            f"schema-3 finish failed: {type(error).__name__}: {error}"
        ) from error


def manifest_schema_version(campaign_dir: Path) -> int:
    return _core.manifest_schema_version(campaign_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", action="store_true", help="write the start-phase receipt")
    mode.add_argument("--finish", action="store_true", help="complete an existing receipt")
    mode.add_argument("--validate", type=Path, metavar="PATH", help="validate a receipt")
    mode.add_argument(
        "--schema-v3-self-check", action="store_true",
        help="report schema-v3 core capability; performs no network call",
    )
    parser.add_argument("--campaign-dir", type=Path, help="campaign authority directory")
    parser.add_argument("--attempt-id", help="attempt identity from the campaign ledger")
    parser.add_argument("--results-root", type=Path, help="explicit manifest results root")
    parser.add_argument("--container-digest")
    parser.add_argument("--sif-sha256")
    parser.add_argument("--dataset-fingerprints", default="{}", metavar="JSON_OBJECT")
    parser.add_argument("--config-hashes", default="{}", metavar="JSON_OBJECT")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--strict-determinism",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--sif-path", type=Path, help="actual SIF image (schema 3)")
    parser.add_argument(
        "--repository-root", type=Path, help="repository root for the validator (schema 3)"
    )
    parser.add_argument("--exit-code", type=int, help="job exit code for --finish")
    parser.add_argument(
        "--verify-identity-token-in-sif",
        action="store_true",
        help="run only google-auth token verification inside the measured SIF",
    )
    return parser


def _require_v3_inputs(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Schema 3 accepts paths only; observed digests are always measured."""
    if args.container_digest is not None or args.sif_sha256 is not None:
        parser.error(
            "--container-digest and --sif-sha256 are rejected for manifest schema 3; "
            "observed values are measured, never supplied"
        )
    missing = [
        name
        for name, value in (
            ("--sif-path", args.sif_path),
            ("--repository-root", args.repository_root),
        )
        if value is None
    ]
    if missing:
        parser.error("manifest schema 3 requires " + ", ".join(missing))


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.schema_v3_self_check:
            print(json.dumps(_core.self_check(), sort_keys=True))
            return 0
        if args.validate is not None:
            load_receipt(args.validate)
            print(f"valid receipt: {args.validate}")
            return 0
        if args.campaign_dir is None or not args.attempt_id or args.results_root is None:
            parser.error(
                "--campaign-dir, --attempt-id, and --results-root are required "
                "with --start or --finish"
            )
        schema = manifest_schema_version(args.campaign_dir)
        if schema == RECEIPT_SCHEMA_VERSION_V3:
            _require_v3_inputs(parser, args)
        elif args.verify_identity_token_in_sif:
            parser.error("--verify-identity-token-in-sif requires manifest schema 3")
        if args.start:
            if args.exit_code is not None:
                parser.error("--exit-code is only valid with --finish")
            if schema == RECEIPT_SCHEMA_VERSION_V3:
                start_receipt_v3(
                    campaign_dir=args.campaign_dir,
                    attempt_id=args.attempt_id,
                    results_root=args.results_root,
                    sif_path=args.sif_path,
                    repository_root=args.repository_root,
                    dataset_fingerprints=_parse_json_object(
                        args.dataset_fingerprints, "dataset_fingerprints"
                    ),
                    config_hashes=_parse_json_object(args.config_hashes, "config_hashes"),
                    seed=args.seed,
                    strict_determinism=args.strict_determinism,
                    verify_identity_token_in_sif=args.verify_identity_token_in_sif,
                )
                return 0
            start_receipt(
                campaign_dir=args.campaign_dir,
                attempt_id=args.attempt_id,
                results_root=args.results_root,
                container_digest=args.container_digest,
                sif_sha256=args.sif_sha256,
                dataset_fingerprints=_parse_json_object(
                    args.dataset_fingerprints, "dataset_fingerprints"
                ),
                config_hashes=_parse_json_object(args.config_hashes, "config_hashes"),
                seed=args.seed,
                strict_determinism=args.strict_determinism,
            )
            return 0
        if args.exit_code is None:
            parser.error("--exit-code N is required with --finish")
        if schema == RECEIPT_SCHEMA_VERSION_V3:
            finish_receipt_v3(
                campaign_dir=args.campaign_dir,
                attempt_id=args.attempt_id,
                results_root=args.results_root,
                exit_code=args.exit_code,
                sif_path=args.sif_path,
                repository_root=args.repository_root,
                verify_identity_token_in_sif=args.verify_identity_token_in_sif,
            )
            return 0
        finish_receipt(
            campaign_dir=args.campaign_dir,
            attempt_id=args.attempt_id,
            results_root=args.results_root,
            exit_code=args.exit_code,
        )
        return 0
    except (CampaignManifestError, ReceiptError, OSError) as error:
        print(f"receipt error: {_short_reason(error)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
