"""Measure the complete runtime surface *inside* the actual SIF.

Schema v3 must never record host Python, Torch or CUDA facts. Every runtime
fact in a v3 receipt comes from one hermetic execution of a deterministic
interpreter inside the exact SIF selected for the attempt, through the exact
resolved runtime executable named by the immutable execution contract.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, final

SIF_INTERPRETER: Final = "/opt/venv/bin/python"
SIF_WORKDIR: Final = "/app"
RUNTIME_EXEC_OPTIONS: Final = ("--nv", "--no-home", "--cleanenv", "--pwd", SIF_WORKDIR)
INTERPRETER_OPTIONS: Final = ("-s",)
PIP_FREEZE_IDENTITY_ALGORITHM: Final = (
    "pip-freeze-all-sorted-nonempty-no-terminal-newline-v1"
)
PROBE_FIELDS: Final = (
    "python_version",
    "pip_freeze_sha256",
    "torch_version",
    "torch_cuda_version",
    "cuda_available",
    "gpu_name",
    "gpu_count",
    "compute_capability",
)
_COMPUTE_CAPABILITY: Final = re.compile(r"^\d+\.\d+$")
_SHA256: Final = re.compile(r"^sha256:[0-9a-f]{64}$")

PROBE_SOURCE: Final = (
    "import hashlib,json,subprocess,sys\n"
    "f=subprocess.run([sys.executable,'-s','-m','pip','freeze','--all'],"
    "capture_output=True,text=True,check=False)\n"
    "if f.returncode!=0: raise SystemExit('pip freeze failed')\n"
    "lines=sorted(l.strip() for l in f.stdout.splitlines() if l.strip())\n"
    "body='\\n'.join(lines).encode('utf-8')\n"
    "import torch\n"
    "cc=None;name=None;n=torch.cuda.device_count() if torch.cuda.is_available() else 0\n"
    "if n:\n"
    "    name=torch.cuda.get_device_name(0)\n"
    "    cc='%d.%d'%torch.cuda.get_device_capability(0)\n"
    "print(json.dumps({"
    "'python_version':'.'.join(map(str,sys.version_info[:3])),"
    "'pip_freeze_sha256':'sha256:'+hashlib.sha256(body).hexdigest(),"
    "'torch_version':torch.__version__,"
    "'torch_cuda_version':torch.version.cuda,"
    "'cuda_available':bool(torch.cuda.is_available()),"
    "'gpu_name':name,'gpu_count':n,'compute_capability':cc},sort_keys=True))\n"
)


class SifProbeError(Exception):
    """Fail-closed in-SIF runtime surface failure."""


@final
class SifRuntimeSurface:
    __slots__ = ("_payload",)

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self._payload = dict(payload)

    def __getitem__(self, key: str) -> Any:
        return self._payload[key]

    def as_dict(self) -> dict[str, Any]:
        return dict(self._payload)


def canonical_pip_freeze_sha256(text: str) -> str:
    """Publication-equivalent pip-freeze identity.

    Algorithm PIP_FREEZE_IDENTITY_ALGORITHM: strict UTF-8, lines split, each
    stripped, empties removed, sorted lexicographically, joined with a newline,
    hashed with NO terminal newline. This reproduces the digest recorded by the
    GHCR publication workflow, which used "pip freeze --all".
    """
    lines = sorted(line.strip() for line in text.splitlines() if line.strip())
    body = "\n".join(lines).encode("utf-8")
    return f"sha256:{hashlib.sha256(body).hexdigest()}"


def build_probe_argv(*, runtime: Path, sif_path: Path) -> list[str]:
    """The exact hermetic command: resolved runtime, actual SIF, fixed interpreter."""
    return [
        str(runtime),
        "exec",
        *RUNTIME_EXEC_OPTIONS,
        str(sif_path),
        SIF_INTERPRETER,
        *INTERPRETER_OPTIONS,
        "-c",
        PROBE_SOURCE,
    ]


def _reject_nonfinite(value: str) -> None:
    raise SifProbeError(f"non-finite JSON constant in probe output: {value}")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise SifProbeError(f"duplicate key in probe output: {key}")
        payload[key] = value
    return payload


def parse_probe_output(text: str) -> dict[str, Any]:
    try:
        payload = json.loads(
            text, parse_constant=_reject_nonfinite, object_pairs_hook=_no_duplicates
        )
    except SifProbeError:
        raise
    except (json.JSONDecodeError, ValueError) as error:
        raise SifProbeError(f"probe output is not strict JSON: {error}") from None
    if not isinstance(payload, dict):
        raise SifProbeError("probe output must be a JSON object")
    if set(payload) != set(PROBE_FIELDS):
        missing = sorted(set(PROBE_FIELDS) - set(payload))
        extra = sorted(set(payload) - set(PROBE_FIELDS))
        raise SifProbeError(
            f"probe output field mismatch; missing={missing} additional={extra}"
        )
    return payload


def probe_sif_runtime_surface(
    runner: Any,
    *,
    runtime: Path,
    sif_path: Path,
    expected_identity: Mapping[str, object],
) -> SifRuntimeSurface:
    """Run the hermetic in-SIF probe and validate it against the contract."""
    result = runner.run(build_probe_argv(runtime=runtime, sif_path=sif_path))
    if result.returncode != 0:
        raise SifProbeError(
            f"in-SIF runtime probe exited {result.returncode}"
        )
    payload = parse_probe_output(result.stdout)

    python_version = payload["python_version"]
    if not isinstance(python_version, str) or not python_version.strip():
        raise SifProbeError("in-SIF python_version is empty")
    if not isinstance(payload["pip_freeze_sha256"], str) or not _SHA256.fullmatch(
        payload["pip_freeze_sha256"]
    ):
        raise SifProbeError("in-SIF pip_freeze_sha256 must be sha256:<64-hex>")
    if payload["cuda_available"] is not True:
        raise SifProbeError("CUDA is not available inside the SIF")
    torch_version = payload["torch_version"]
    if not isinstance(torch_version, str) or not torch_version.strip():
        raise SifProbeError("in-SIF torch_version is unavailable")
    if not isinstance(payload["torch_cuda_version"], str) or not payload[
        "torch_cuda_version"
    ].strip():
        raise SifProbeError("in-SIF torch_cuda_version is unavailable")

    count = payload["gpu_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise SifProbeError("in-SIF gpu_count must be a positive integer")
    if count != expected_identity.get("accelerator_count"):
        raise SifProbeError(
            "in-SIF gpu_count does not match the execution contract"
        )
    capability = payload["compute_capability"]
    if not isinstance(capability, str) or _COMPUTE_CAPABILITY.fullmatch(
        capability
    ) is None:
        raise SifProbeError("in-SIF compute_capability is malformed")
    if capability != expected_identity.get("compute_capability"):
        raise SifProbeError(
            "in-SIF compute_capability does not match the execution contract"
        )
    gpu_name = payload["gpu_name"]
    if not isinstance(gpu_name, str) or not gpu_name.strip():
        raise SifProbeError("in-SIF gpu_name is unavailable")
    if normalize_gpu_name(gpu_name) != expected_identity.get("accelerator_type"):
        raise SifProbeError(
            "in-SIF gpu_name does not match the execution contract accelerator"
        )
    return SifRuntimeSurface(payload)


def normalize_gpu_name(value: str) -> str:
    text = value.strip().lower().removeprefix("nvidia ").strip()
    return "nvidia-" + text.replace(" ", "-")


def compare_runtime_surface(
    start: Mapping[str, Any], finish: Mapping[str, Any]
) -> list[str]:
    return sorted(
        field for field in PROBE_FIELDS if start.get(field) != finish.get(field)
    )


def surface_from_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Project the recorded envelope back onto the comparable probe fields."""
    return {
        "python_version": payload.get("python_version"),
        "pip_freeze_sha256": payload.get("pip_freeze_sha256"),
        "torch_version": payload.get("torch_version"),
        "torch_cuda_version": payload.get("torch_cuda_version"),
        "cuda_runtime": payload.get("cuda_runtime"),
        "gpu_model": payload.get("gpu_model"),
    }


def envelope_fields(surface: Mapping[str, Any]) -> dict[str, Any]:
    """The receipt envelope values that must come from the SIF, never the host."""
    return {
        "python_version": surface["python_version"],
        "pip_freeze_sha256": surface["pip_freeze_sha256"],
        "torch_version": surface["torch_version"],
        "torch_cuda_version": surface["torch_cuda_version"],
        "cuda_runtime": surface["torch_cuda_version"],
        "gpu_model": normalize_gpu_name(str(surface["gpu_name"])),
    }


def probe_command_is_hermetic(argv: Sequence[str]) -> bool:
    joined = list(argv)
    return all(option in joined for option in RUNTIME_EXEC_OPTIONS) and (
        SIF_INTERPRETER in joined
    ) and ("-s" in joined)
