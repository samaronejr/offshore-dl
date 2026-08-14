#!/usr/bin/env python3
"""Generate the Phase 6 PyTorch cu124-vs-CPU bridge evidence.

The top-level invocation creates two fresh Python 3.11 virtual environments
under /tmp, installs the same non-torch lock into both, runs deterministic CPU
measurements, and writes torch-cpu-bridge.md beside this script.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

REPO: Final = Path("/home/samarone/Documents/final_msc_prh-rrv1-main")
EXPECTED_HEAD: Final = "6d92d05e4d6d35339976acdac8908208b6c4bbf4"
OUTPUT_DIR: Final = Path("/home/samarone/rrv1/campaigns/evidence/phase6-environment")
REPORT_PATH: Final = OUTPUT_DIR / "torch-cpu-bridge.md"
WORK_ROOT: Final = Path("/tmp/rrv1-torch-cpu-bridge")
SOURCE_SNAPSHOT: Final = WORK_ROOT / "source"
NON_TORCH_LOCK: Final = WORK_ROOT / "cpu-non-torch.lock.txt"
PYTEST_PLUGIN: Final = WORK_ROOT / "torch_bridge_pytest_plugin.py"
REFERENCE_NVIDIA_ROOT: Final = (
    REPO / ".venv/lib/python3.11/site-packages/nvidia"
)
THRESHOLD_FLOAT32: Final = 1e-7
SEED: Final = 42

ARMS: Final = {
    "A": {
        "torch": "2.5.1+cu124",
        "index": "https://download.pytorch.org/whl/cu124",
        "venv": WORK_ROOT / "venv-cu124",
    },
    "B": {
        "torch": "2.5.1+cpu",
        "index": "https://download.pytorch.org/whl/cpu",
        "venv": WORK_ROOT / "venv-cpu",
    },
}

FOCUSED_TEST_NODES: Final = (
    "tests/test_packaging_imports.py",
    "tests/test_lstm.py::TestLSTMClassification::test_forward_shape",
    "tests/test_lstm.py::TestLSTMClassification::test_training_step_returns_scalar_loss",
    "tests/test_lstm.py::TestLSTMForecasting::test_forward_shape",
    "tests/test_lstm.py::TestLSTMModelSummary::test_configure_optimizers",
    "tests/test_convtimenet.py::TestConvTimeNetClassificationFeatures::test_forward_shape",
    "tests/test_convtimenet.py::TestConvTimeNetClassificationFeatures::test_training_step_returns_scalar_loss",
    "tests/test_convtimenet.py::TestConvTimeNetModelConfig::test_configure_optimizers_returns_adamw",
    "tests/test_convtimenet.py::TestConvTimeNetImport",
    "tests/test_deeponet.py::TestDeepONetClassification::test_forward_shape",
    "tests/test_deeponet.py::TestDeepONetClassification::test_training_step_returns_scalar_loss",
    "tests/test_deeponet.py::TestDeepONetForecasting::test_forward_shape",
    "tests/test_deeponet.py::TestDeepONetMisc::test_configure_optimizers",
    "tests/test_patchtst.py::TestPatchTSTClassification::test_forward_shape",
    "tests/test_patchtst.py::TestPatchTSTClassification::test_training_step_returns_scalar_loss",
    "tests/test_patchtst.py::TestPatchTSTForecasting::test_forward_shape",
    "tests/test_patchtst.py::TestPatchTSTMisc::test_configure_optimizers",
    "tests/test_tcn.py::TestForwardShape::test_forward_h7",
    "tests/test_tcn.py::TestOptimizer::test_returns_optimizer",
)

MODEL_IDS: Final = (
    "lstm_classification",
    "convtimenet_classification",
    "deeponet_forecasting",
    "patchtst_classification",
    "tcn_forecasting",
)

PYTEST_PLUGIN_SOURCE: Final = '''from __future__ import annotations
import json
import os

_selected = []
_statuses = {}
_collection_errors = set()

def pytest_collection_finish(session):
    global _selected
    _selected = [item.nodeid for item in session.items]

def pytest_collectreport(report):
    if report.failed:
        _collection_errors.add(str(report.nodeid))

def pytest_runtest_logreport(report):
    nodeid = str(report.nodeid)
    if report.failed:
        _statuses[nodeid] = "failed"
    elif report.when == "setup" and report.skipped:
        _statuses.setdefault(nodeid, "skipped")
    elif report.when == "call" and report.passed:
        _statuses.setdefault(nodeid, "passed")
    elif report.when == "call" and report.skipped:
        _statuses.setdefault(nodeid, "skipped")

def pytest_sessionfinish(session, exitstatus):
    del session
    destination = os.environ.get("TORCH_BRIDGE_PYTEST_JSON")
    if not destination:
        return
    payload = {
        "selected_node_ids": _selected,
        "selected": len(_selected),
        "passed_node_ids": sorted(k for k, v in _statuses.items() if v == "passed"),
        "failed_node_ids": sorted(k for k, v in _statuses.items() if v == "failed"),
        "skipped_node_ids": sorted(k for k, v in _statuses.items() if v == "skipped"),
        "collection_error_nodes": sorted(_collection_errors),
        "pytest_exit_code": int(exitstatus),
    }
    with open(destination, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\\n")
'''


COMMANDS: list[str] = []


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def command_text(command: Sequence[os.PathLike[str] | str]) -> str:
    return shlex.join([os.fspath(part) for part in command])


def run_capture(
    command: Sequence[os.PathLike[str] | str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    rendered = command_text(command)
    COMMANDS.append(f"cd {shlex.quote(os.fspath(cwd))} && {rendered}")
    completed = subprocess.run(
        [os.fspath(part) for part in command],
        cwd=cwd,
        env=None if env is None else dict(env),
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if completed.stdout:
        print(completed.stdout, end="")
    if check and completed.returncode != 0:
        raise RuntimeError(
            f"command failed with exit {completed.returncode}: {rendered}"
        )
    return completed


def run_logged(
    command: Sequence[os.PathLike[str] | str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None,
    log_path: Path,
    check: bool = True,
) -> int:
    rendered = command_text(command)
    COMMANDS.append(f"cd {shlex.quote(os.fspath(cwd))} && {rendered}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [os.fspath(part) for part in command],
            cwd=cwd,
            env=None if env is None else dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if process.stdout is None:
            raise RuntimeError("subprocess stdout pipe was not created")
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        return_code = process.wait()
    if check and return_code != 0:
        raise RuntimeError(f"command failed with exit {return_code}: {rendered}")
    return return_code


def base_environment() -> dict[str, str]:
    environment = os.environ.copy()
    cuda_library_dirs = reference_cuda_library_dirs()
    inherited_ld_path = environment.get("LD_LIBRARY_PATH")
    ld_path_parts = [os.fspath(path) for path in cuda_library_dirs]
    if inherited_ld_path:
        ld_path_parts.append(inherited_ld_path)
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONHASHSEED": str(SEED),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "TOKENIZERS_PARALLELISM": "false",
            "LD_LIBRARY_PATH": os.pathsep.join(ld_path_parts),
        }
    )
    return environment


def reference_cuda_library_dirs() -> list[Path]:
    directories = sorted(
        path for path in REFERENCE_NVIDIA_ROOT.glob("*/lib") if path.is_dir()
    )
    required = {"cublas", "cuda_runtime", "cudnn", "cusparse"}
    found = {path.parent.name for path in directories}
    missing = sorted(required - found)
    if missing:
        raise RuntimeError(
            f"read-only reference CUDA library directories missing: {missing}"
        )
    return directories


def git_output(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def prepare_source_snapshot() -> dict[str, Any]:
    head = git_output("rev-parse", "HEAD")
    tree = git_output("rev-parse", "HEAD^{tree}")
    status = git_output("status", "--porcelain=v1")
    if head != EXPECTED_HEAD:
        raise RuntimeError(f"source HEAD is {head}, expected {EXPECTED_HEAD}")

    if WORK_ROOT.exists():
        shutil.rmtree(WORK_ROOT)
    SOURCE_SNAPSHOT.mkdir(parents=True)
    archive = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"],
        cwd=REPO,
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as bundle:
        bundle.extractall(SOURCE_SNAPSHOT)

    lock_path = SOURCE_SNAPSHOT / "requirements/cpu.lock.txt"
    lines = lock_path.read_text(encoding="utf-8").splitlines(keepends=True)
    torch_lines = [line for line in lines if line.strip().lower().startswith("torch==")]
    if torch_lines != ["torch==2.5.1+cu124\n"]:
        raise RuntimeError(f"unexpected torch lock lines: {torch_lines!r}")
    NON_TORCH_LOCK.write_text(
        "".join(line for line in lines if line not in torch_lines), encoding="utf-8"
    )
    PYTEST_PLUGIN.write_text(PYTEST_PLUGIN_SOURCE, encoding="utf-8")
    cuda_library_dirs = reference_cuda_library_dirs()
    return {
        "head": head,
        "tree": tree,
        "status_entries": len(status.splitlines()),
        "status_sha256": sha256_bytes(status.encode("utf-8")),
        "git_archive_sha256": sha256_bytes(archive),
        "cpu_lock_sha256": sha256_file(lock_path),
        "non_torch_lock_sha256": sha256_file(NON_TORCH_LOCK),
        "reference_cuda_library_dirs": [os.fspath(path) for path in cuda_library_dirs],
        "reference_cuda_library_path_sha256": sha256_bytes(
            "".join(f"{path}\n" for path in cuda_library_dirs).encode("utf-8")
        ),
    }


def venv_python(arm: str) -> Path:
    return Path(ARMS[arm]["venv"]) / "bin/python"


def build_arm(arm: str, python311: str) -> None:
    spec = ARMS[arm]
    venv = Path(spec["venv"])
    setup_log = OUTPUT_DIR / f"torch-cpu-bridge-{arm}-setup.log"
    environment = base_environment()
    commands = [
        [python311, "-m", "venv", os.fspath(venv)],
        [
            venv_python(arm),
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--requirement",
            NON_TORCH_LOCK,
        ],
        [
            venv_python(arm),
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--index-url",
            str(spec["index"]),
            f"torch=={spec['torch']}",
        ],
        [venv_python(arm), "-m", "pip", "install", "--no-deps", "-e", "."],
    ]
    with setup_log.open("w", encoding="utf-8") as combined:
        for index, command in enumerate(commands, start=1):
            rendered = command_text(command)
            COMMANDS.append(
                f"cd {shlex.quote(os.fspath(SOURCE_SNAPSHOT))} && {rendered}"
            )
            combined.write(f"\n### command {index}: {rendered}\n")
            combined.flush()
            process = subprocess.Popen(
                [os.fspath(part) for part in command],
                cwd=SOURCE_SNAPSHOT,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if process.stdout is None:
                raise RuntimeError("setup stdout pipe was not created")
            for line in process.stdout:
                sys.stdout.write(line)
                combined.write(line)
            return_code = process.wait()
            if return_code != 0:
                raise RuntimeError(
                    f"arm {arm} setup command failed with exit {return_code}: {rendered}"
                )


def pip_freeze(arm: str) -> dict[str, Any]:
    completed = run_capture(
        [venv_python(arm), "-m", "pip", "freeze"],
        cwd=SOURCE_SNAPSHOT,
        env=base_environment(),
    )
    content = completed.stdout.encode("utf-8")
    destination = OUTPUT_DIR / f"torch-cpu-bridge-{arm}-pip-freeze.txt"
    destination.write_bytes(content)
    non_torch_lines = [
        line
        for line in completed.stdout.splitlines()
        if not re.match(r"(?i)^torch(?:==|\s*@)", line.strip())
    ]
    non_torch_content = "".join(f"{line}\n" for line in non_torch_lines).encode()
    return {
        "path": os.fspath(destination),
        "sha256": sha256_bytes(content),
        "non_torch_sha256": sha256_bytes(non_torch_content),
        "line_count": len(completed.stdout.splitlines()),
        "non_torch_lines": non_torch_lines,
    }


def run_arm_measurement(arm: str) -> tuple[int, dict[str, Any]]:
    raw_path = OUTPUT_DIR / f"torch-cpu-bridge-{arm}-raw.json"
    checkpoint_dir = WORK_ROOT / f"checkpoints-{arm}"
    log_path = OUTPUT_DIR / f"torch-cpu-bridge-{arm}-measurement.log"
    command = [
        venv_python(arm),
        Path(__file__).resolve(),
        "--measure-arm",
        arm,
        "--output-json",
        raw_path,
        "--checkpoint-dir",
        checkpoint_dir,
    ]
    return_code = run_logged(
        command,
        cwd=SOURCE_SNAPSHOT,
        env=base_environment(),
        log_path=log_path,
        check=False,
    )
    if raw_path.exists():
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "status": "error",
            "error": f"measurement exited {return_code} without writing {raw_path}",
        }
        write_json(raw_path, payload)
    return return_code, payload


def run_focused_tests(arm: str) -> dict[str, Any]:
    result_path = OUTPUT_DIR / f"torch-cpu-bridge-{arm}-focused-tests.json"
    log_path = OUTPUT_DIR / f"torch-cpu-bridge-{arm}-focused-tests.log"
    environment = base_environment()
    environment["TORCH_BRIDGE_PYTEST_JSON"] = os.fspath(result_path)
    environment["PYTHONPATH"] = os.pathsep.join(
        [os.fspath(WORK_ROOT), os.fspath(SOURCE_SNAPSHOT / "src")]
    )
    command = [
        venv_python(arm),
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-ra",
        "-p",
        "no:cacheprovider",
        "-p",
        "torch_bridge_pytest_plugin",
        *FOCUSED_TEST_NODES,
    ]
    return_code = run_logged(
        command,
        cwd=SOURCE_SNAPSHOT,
        env=environment,
        log_path=log_path,
        check=False,
    )
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
    else:
        result = {
            "selected_node_ids": [],
            "passed_node_ids": [],
            "failed_node_ids": [],
            "skipped_node_ids": [],
            "collection_error_nodes": ["pytest plugin did not write result"],
            "pytest_exit_code": return_code,
        }
    result["process_return_code"] = return_code
    result["exact_command"] = command_text(command)
    result["selected_node_ids_sha256"] = sha256_bytes(
        "".join(f"{node}\n" for node in result["selected_node_ids"]).encode()
    )
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    missing_operator_patterns = (
        r"Could not run .* with arguments from the 'CPU' backend",
        r"not implemented for ['\"]?CPU",
        r"No such operator",
        r"operator .* does not exist",
    )
    result["missing_cpu_operator_detected"] = any(
        re.search(pattern, log_text, flags=re.IGNORECASE)
        for pattern in missing_operator_patterns
    )
    write_json(result_path, result)
    return result


def run_cross_check(
    consumer: str, origin: str, origin_raw: Path, origin_checkpoints: Path
) -> dict[str, Any]:
    output = OUTPUT_DIR / f"torch-cpu-bridge-{consumer}-loads-{origin}.json"
    log = OUTPUT_DIR / f"torch-cpu-bridge-{consumer}-loads-{origin}.log"
    command = [
        venv_python(consumer),
        Path(__file__).resolve(),
        "--cross-check-arm",
        consumer,
        "--origin-arm",
        origin,
        "--origin-json",
        origin_raw,
        "--checkpoint-dir",
        origin_checkpoints,
        "--output-json",
        output,
    ]
    return_code = run_logged(
        command,
        cwd=SOURCE_SNAPSHOT,
        env=base_environment(),
        log_path=log,
        check=False,
    )
    payload = (
        json.loads(output.read_text(encoding="utf-8"))
        if output.exists()
        else {"status": "error", "error": f"cross-check exited {return_code}"}
    )
    payload["process_return_code"] = return_code
    return payload


def run_checkpoint_comparison() -> dict[str, Any]:
    output = OUTPUT_DIR / "torch-cpu-bridge-checkpoint-comparison.json"
    log = OUTPUT_DIR / "torch-cpu-bridge-checkpoint-comparison.log"
    command = [
        venv_python("B"),
        Path(__file__).resolve(),
        "--compare-checkpoints",
        "--checkpoint-a",
        WORK_ROOT / "checkpoints-A",
        "--checkpoint-b",
        WORK_ROOT / "checkpoints-B",
        "--output-json",
        output,
    ]
    return_code = run_logged(
        command,
        cwd=SOURCE_SNAPSHOT,
        env=base_environment(),
        log_path=log,
        check=False,
    )
    payload = (
        json.loads(output.read_text(encoding="utf-8"))
        if output.exists()
        else {"status": "error", "error": f"checkpoint compare exited {return_code}"}
    )
    payload["process_return_code"] = return_code
    return payload


def max_abs_difference(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return float("inf")
    return max((abs(float(a) - float(b)) for a, b in zip(left, right)), default=0.0)


def compare_results(
    results: Mapping[str, dict[str, Any]],
    freezes: Mapping[str, dict[str, Any]],
    tests: Mapping[str, dict[str, Any]],
    crosses: Mapping[str, dict[str, Any]],
    checkpoint_comparison: dict[str, Any],
) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]]]:
    checks: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"criterion": name, "passed": bool(passed), "detail": detail})

    a, b = results["A"], results["B"]
    add_check(
        "both arm measurements completed",
        a.get("status") == b.get("status") == "ok",
        f"A={a.get('status')}; B={b.get('status')}",
    )
    if a.get("status") != "ok" or b.get("status") != "ok":
        return False, checks, rows

    metadata_a, metadata_b = a["torch_metadata"], b["torch_metadata"]
    add_check(
        "semantic version remains 2.5.1",
        metadata_a["semantic_version"] == metadata_b["semantic_version"] == "2.5.1",
        f"A={metadata_a['version']}; B={metadata_b['version']}",
    )
    add_check(
        "CUDA disabled in both arms",
        not metadata_a["cuda_available"] and not metadata_b["cuda_available"],
        f"CUDA_VISIBLE_DEVICES={metadata_a['cuda_visible_devices']!r}/{metadata_b['cuda_visible_devices']!r}",
    )
    add_check(
        "used API surface identical",
        a["api_surface_sha256"] == b["api_surface_sha256"],
        f"{a['api_surface_sha256']} / {b['api_surface_sha256']}",
    )
    non_torch_equal = freezes["A"]["non_torch_lines"] == freezes["B"]["non_torch_lines"]
    add_check(
        "non-torch pip freeze identical",
        non_torch_equal,
        f"SHA256={freezes['A']['non_torch_sha256']} / {freezes['B']['non_torch_sha256']}",
    )
    tensor_delta = max_abs_difference(
        a["tensor_roundtrip"]["reopened_values"],
        b["tensor_roundtrip"]["reopened_values"],
    )
    add_check(
        "tensor creation and serialization/reopen",
        a["tensor_roundtrip"]["roundtrip_exact"]
        and b["tensor_roundtrip"]["roundtrip_exact"]
        and tensor_delta <= THRESHOLD_FLOAT32,
        f"max_abs={tensor_delta:.12g}",
    )

    models_a = {item["id"]: item for item in a["models"]}
    models_b = {item["id"]: item for item in b["models"]}
    schema_ok = set(models_a) == set(models_b) == set(MODEL_IDS)
    numeric_ok = True
    labels_ok = True
    checkpoint_ok = True
    optimizer_ok = True
    state_value_ok = True

    checkpoint_models = checkpoint_comparison.get("models", {})
    for model_id in MODEL_IDS:
        ma, mb = models_a[model_id], models_b[model_id]
        state_compare = checkpoint_models.get(model_id, {})
        initial_state_delta = float(state_compare.get("initial_state_max_abs", float("inf")))
        final_state_delta = float(state_compare.get("model_state_max_abs", float("inf")))
        for stage in ("initial_state", "checkpoint_state"):
            for field, label in (
                ("keys_sha256", "state keys"),
                ("shapes_sha256", "state shapes"),
                ("values_sha256", "state values"),
            ):
                left = ma[stage][field]
                right = mb[stage][field]
                delta = (
                    initial_state_delta if stage == "initial_state" else final_state_delta
                )
                rows.append(
                    {
                        "check": f"{model_id} {stage} {label}",
                        "a": left,
                        "b": right,
                        "delta": delta if field == "values_sha256" else None,
                        "passed": left == right
                        or (field == "values_sha256" and delta <= THRESHOLD_FLOAT32),
                    }
                )
                if field == "values_sha256":
                    state_value_ok &= bool(
                        left == right or delta <= THRESHOLD_FLOAT32
                    )

        schema_ok &= all(
            ma[stage][field] == mb[stage][field]
            for stage in ("initial_state", "checkpoint_state")
            for field in ("keys_sha256", "shapes_sha256", "dtypes_sha256")
        )
        optimizer_ok &= ma["optimizer"]["class"] == mb["optimizer"]["class"]
        optimizer_ok &= ma["optimizer"]["learning_rates"] == mb["optimizer"]["learning_rates"]
        optimizer_ok &= ma["optimizer_step_completed"] and mb["optimizer_step_completed"]

        for stage in ("pre", "post", "checkpoint_eval"):
            oa, ob = ma[stage]["output"], mb[stage]["output"]
            output_delta = max_abs_difference(oa["values"], ob["values"])
            loss_delta = abs(float(ma[stage]["loss"]) - float(mb[stage]["loss"]))
            shape_dtype_equal = oa["shape"] == ob["shape"] and oa["dtype"] == ob["dtype"]
            stage_labels_equal = ma[stage].get("labels") == mb[stage].get("labels")
            numeric_stage_ok = output_delta <= THRESHOLD_FLOAT32 and loss_delta <= THRESHOLD_FLOAT32
            rows.extend(
                [
                    {
                        "check": f"{model_id} {stage} output",
                        "a": oa["sha256"],
                        "b": ob["sha256"],
                        "delta": output_delta,
                        "passed": shape_dtype_equal and numeric_stage_ok,
                    },
                    {
                        "check": f"{model_id} {stage} loss",
                        "a": ma[stage]["loss_sha256"],
                        "b": mb[stage]["loss_sha256"],
                        "delta": loss_delta,
                        "passed": loss_delta <= THRESHOLD_FLOAT32,
                    },
                ]
            )
            numeric_ok &= numeric_stage_ok and shape_dtype_equal
            labels_ok &= stage_labels_equal

        rows.append(
            {
                "check": f"{model_id} gradients",
                "a": ma["gradients"]["values_sha256"],
                "b": mb["gradients"]["values_sha256"],
                "delta": None,
                "passed": ma["gradients"]["values_sha256"]
                == mb["gradients"]["values_sha256"],
            }
        )
        numeric_ok &= (
            ma["gradients"]["values_sha256"] == mb["gradients"]["values_sha256"]
        )
        checkpoint_ok &= ma["checkpoint"]["roundtrip_state_exact"]
        checkpoint_ok &= mb["checkpoint"]["roundtrip_state_exact"]
        checkpoint_ok &= state_compare.get("schema_equal", False)
        checkpoint_ok &= final_state_delta <= THRESHOLD_FLOAT32
        rows.append(
            {
                "check": f"{model_id} checkpoint bytes",
                "a": ma["checkpoint"]["sha256"],
                "b": mb["checkpoint"]["sha256"],
                "delta": None,
                "passed": ma["checkpoint"]["sha256"] == mb["checkpoint"]["sha256"],
            }
        )

    add_check("identical model API/state schemas", schema_ok, "keys, shapes, dtypes, output shapes")
    add_check(
        "state values equivalent",
        state_value_ok,
        f"checkpoint comparator status={checkpoint_comparison.get('status')}",
    )
    add_check("optimizer creation and one step", optimizer_ok, "AdamW class/LR and step completion")
    add_check(
        "predictions and losses within fixed threshold",
        numeric_ok,
        f"float32 max-absolute threshold={THRESHOLD_FLOAT32}",
    )
    add_check("predicted labels identical", labels_ok, "all classification stages")
    add_check("checkpoint round-trip and A/B state comparison", checkpoint_ok, "in-arm reopen plus cross-arm schema/value check")

    selected_same = tests["A"]["selected_node_ids"] == tests["B"]["selected_node_ids"]
    new_b_failures = sorted(
        set(tests["B"]["failed_node_ids"]) - set(tests["A"]["failed_node_ids"])
    )
    collection_clean = not tests["A"]["collection_error_nodes"] and not tests["B"]["collection_error_nodes"]
    missing_operator_clean = not tests["A"]["missing_cpu_operator_detected"] and not tests["B"]["missing_cpu_operator_detected"]
    add_check(
        "focused hosted-CPU node set identical",
        selected_same,
        f"A={tests['A'].get('selected')}; B={tests['B'].get('selected')}",
    )
    add_check(
        "no new focused failed node IDs in B",
        not new_b_failures,
        "none" if not new_b_failures else ", ".join(new_b_failures),
    )
    add_check("focused collection has no errors", collection_clean, "both arms")
    add_check("no missing CPU operator detected", missing_operator_clean, "model probes and focused pytest logs")

    cross_ok = all(
        payload.get("status") == "ok"
        and payload.get("all_outputs_within_threshold") is True
        and payload.get("all_labels_identical") is True
        for payload in crosses.values()
    )
    add_check("cross-wheel checkpoint loading", cross_ok, "A loads B and B loads A")
    return all(check["passed"] for check in checks), checks, rows


def short_hash(value: object) -> str:
    text = str(value)
    return f"`{text}`"


def generate_report(
    *,
    provenance: dict[str, Any],
    results: Mapping[str, dict[str, Any]],
    freezes: Mapping[str, dict[str, Any]],
    tests: Mapping[str, dict[str, Any]],
    crosses: Mapping[str, dict[str, Any]],
    checkpoint_comparison: dict[str, Any],
    checks: Sequence[dict[str, Any]],
    rows: Sequence[dict[str, Any]],
    passed: bool,
) -> None:
    script = Path(__file__).resolve()
    generated = datetime.now(UTC).isoformat()
    verdict = "PASS" if passed else "FAIL"
    lines = [
        "# Owner Decision 3 — PyTorch 2.5.1 cu124-vs-CPU bridge\n",
        f"**Verdict: {verdict}**\n",
        f"**Generated (UTC):** `{generated}`  ",
        f"**Source:** `git archive {provenance['head']}` (tree `{provenance['tree']}`; live worktree edits excluded)  ",
        f"**Generator:** `{script}`  ",
        f"**Generator SHA256:** `{sha256_file(script)}`  ",
        "**Campaign posture:** M4 paused; M5–M10 no-go; `promotion_allowed=false`; `performance_status=unknown`.\n",
        "This is a deterministic environment/API/numerical bridge on CPU paths. It is not a training sweep, benchmark rerun, throughput comparison, or scientific-performance validation. CUDA was disabled in both arms, and MambaSL/FK-MAD numerical execution was excluded. No requirement, workflow, source, test, or project metadata file was changed.\n",
        "## Fixed design and acceptance criteria\n",
        f"- Python 3.11; seed `{SEED}`; `torch.set_num_threads(1)`; `torch.set_num_interop_threads(1)`; `OMP_NUM_THREADS=1`; deterministic algorithms enabled.",
        "- A: `torch==2.5.1+cu124` from the official `cu124` index; B: `torch==2.5.1+cpu` from the official `cpu` index.",
        "- The exact `requirements/cpu.lock.txt` content minus its single torch line was installed with `--no-deps` into both environments. Each torch wheel was also installed with `--no-deps`; this is necessary to preserve the mandated one-distribution difference instead of allowing the cu124 wheel to add `nvidia-*` distributions absent from the CPU lock.",
        "- The project was installed with `pip install --no-deps -e .` from a `/tmp` `git archive` snapshot of the frozen SHA.",
        "- Both arms received the same `LD_LIBRARY_PATH` pointing at the read-only CUDA shared-library directories in the reference venv. This allows the cu124 wheel to import on this host without installing extra distributions into either arm; CUDA execution remained disabled.",
        f"- Float32 acceptance threshold was fixed before execution at max absolute difference `<= {THRESHOLD_FLOAT32}`; predicted labels must be identical.",
        "- The focused test subset is selected entirely from the hosted-CPU partition. The full hosted partition was not run.",
        "\n## Exact commands\n",
        "The top-level rerun command is:\n",
        "```bash",
        f"python3.11 {script}",
        "```\n",
        "Commands executed by that generator (absolute paths retained):\n",
        "```text",
        *COMMANDS,
        "```\n",
        "## Provenance and environment identity\n",
        "| Measurement | A — cu124 wheel | B — CPU wheel |",
        "|---|---|---|",
    ]
    for label, key in (
        ("Python", "python"),
        ("torch.__version__", "version"),
        ("Semantic version", "semantic_version"),
        ("torch.version.cuda", "cuda_build"),
        ("torch git version", "git_version"),
        ("CUDA available", "cuda_available"),
        ("Torch build-config SHA256", "build_config_sha256"),
    ):
        lines.append(
            f"| {label} | {short_hash(results['A']['torch_metadata'][key])} | {short_hash(results['B']['torch_metadata'][key])} |"
        )
    lines.extend(
        [
            f"| `pip freeze` SHA256 | `{freezes['A']['sha256']}` | `{freezes['B']['sha256']}` |",
            f"| non-torch freeze SHA256 | `{freezes['A']['non_torch_sha256']}` | `{freezes['B']['non_torch_sha256']}` |",
            f"| `pip freeze` artifact | `{freezes['A']['path']}` | `{freezes['B']['path']}` |",
            "",
            f"- Source archive SHA256: `{provenance['git_archive_sha256']}`",
            f"- Live checkout status entries excluded from the archive: `{provenance['status_entries']}` (porcelain SHA256 `{provenance['status_sha256']}`)",
            f"- Shared read-only CUDA library-path manifest SHA256: `{provenance['reference_cuda_library_path_sha256']}`",
            "- Shared read-only CUDA library directories: " + ", ".join(f"`{path}`" for path in provenance["reference_cuda_library_dirs"]),
            f"- CPU lock SHA256: `{provenance['cpu_lock_sha256']}`",
            f"- Derived non-torch lock SHA256: `{provenance['non_torch_lock_sha256']}`",
            "",
            "## Tensor creation and serialization/reopen\n",
            "| Check | A | B | Max absolute delta | Result |",
            "|---|---|---|---:|---|",
        ]
    )
    tensor_a, tensor_b = results["A"]["tensor_roundtrip"], results["B"]["tensor_roundtrip"]
    tensor_delta = max_abs_difference(tensor_a["reopened_values"], tensor_b["reopened_values"])
    lines.extend(
        [
            f"| Tensor value SHA256 | `{tensor_a['value_sha256']}` | `{tensor_b['value_sha256']}` | `{tensor_delta:.12g}` | {'PASS' if tensor_delta <= THRESHOLD_FLOAT32 else 'FAIL'} |",
            f"| Serialized bytes SHA256 | `{tensor_a['serialized_sha256']}` | `{tensor_b['serialized_sha256']}` | n/a | {'PASS' if tensor_a['serialized_sha256'] == tensor_b['serialized_sha256'] else 'DIFF'} |",
            f"| In-arm reopen exact | `{tensor_a['roundtrip_exact']}` | `{tensor_b['roundtrip_exact']}` | `0` | {'PASS' if tensor_a['roundtrip_exact'] and tensor_b['roundtrip_exact'] else 'FAIL'} |",
            "",
            "## Per-check A-vs-B comparison\n",
            "Hashes are SHA256 over canonical ordered key/shape/dtype payloads or raw contiguous tensor bytes. A hash difference is accompanied by the measured maximum absolute tensor/output/loss delta where applicable.\n",
            "| Check | A hash/value | B hash/value | Numeric delta | Result |",
            "|---|---|---|---:|---|",
        ]
    )
    for row in rows:
        delta = "n/a" if row["delta"] is None else f"{float(row['delta']):.12g}"
        lines.append(
            f"| `{row['check']}` | `{row['a']}` | `{row['b']}` | `{delta}` | {'PASS' if row['passed'] else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "## Output API, shape, dtype, labels, and optimizer summary\n",
            "| Model path | Task | Output shape/dtype (A / B) | Predicted labels (A / B) | Optimizer |",
            "|---|---|---|---|---|",
        ]
    )
    models_a = {item["id"]: item for item in results["A"]["models"]}
    models_b = {item["id"]: item for item in results["B"]["models"]}
    for model_id in MODEL_IDS:
        ma, mb = models_a[model_id], models_b[model_id]
        shape_dtype = (
            f"`{ma['pre']['output']['shape']}/{ma['pre']['output']['dtype']}` / "
            f"`{mb['pre']['output']['shape']}/{mb['pre']['output']['dtype']}`"
        )
        lines.append(
            f"| `{model_id}` | `{ma['task']}` | {shape_dtype} | `{ma['pre'].get('labels')}` / `{mb['pre'].get('labels')}` | `{ma['optimizer']['class']}` |"
        )

    lines.extend(
        [
            "",
            "## Focused hosted-CPU import and smoke tests\n",
            "This is not the full hosted partition and not an actual GitHub runner image baseline. It is the same focused, dataset-free node selection under both wheels.\n",
            "| Measurement | A | B |",
            "|---|---:|---:|",
            f"| Selected nodes | {tests['A'].get('selected', 0)} | {tests['B'].get('selected', 0)} |",
            f"| Passed nodes | {len(tests['A']['passed_node_ids'])} | {len(tests['B']['passed_node_ids'])} |",
            f"| Failed nodes | {len(tests['A']['failed_node_ids'])} | {len(tests['B']['failed_node_ids'])} |",
            f"| Skipped nodes | {len(tests['A']['skipped_node_ids'])} | {len(tests['B']['skipped_node_ids'])} |",
            f"| Collection errors | {len(tests['A']['collection_error_nodes'])} | {len(tests['B']['collection_error_nodes'])} |",
            f"| Selected-node manifest SHA256 | `{tests['A']['selected_node_ids_sha256']}` | `{tests['B']['selected_node_ids_sha256']}` |",
            "",
            f"- A failed node IDs: `{tests['A']['failed_node_ids'] or 'none'}`",
            f"- B failed node IDs: `{tests['B']['failed_node_ids'] or 'none'}`",
            f"- New B failed node IDs relative to A: `{sorted(set(tests['B']['failed_node_ids']) - set(tests['A']['failed_node_ids'])) or 'none'}`",
            "",
            "## Checkpoint round-trip and cross-wheel reopen\n",
            "Each model checkpoint contains the initial state, post-step model state, optimizer state, exact model kwargs, and fixed input/target. It was reopened in-arm, then loaded by the opposite wheel.\n",
            "| Direction | Status | Outputs within 1e-7 | Labels identical |",
            "|---|---|---|---|",
            f"| B loads A checkpoints | `{crosses['B-loads-A'].get('status')}` | `{crosses['B-loads-A'].get('all_outputs_within_threshold')}` | `{crosses['B-loads-A'].get('all_labels_identical')}` |",
            f"| A loads B checkpoints | `{crosses['A-loads-B'].get('status')}` | `{crosses['A-loads-B'].get('all_outputs_within_threshold')}` | `{crosses['A-loads-B'].get('all_labels_identical')}` |",
            "",
            "## Acceptance decision\n",
            "| Criterion | Result | Evidence |",
            "|---|---|---|",
        ]
    )
    for check in checks:
        lines.append(
            f"| {check['criterion']} | **{'PASS' if check['passed'] else 'FAIL'}** | {check['detail']} |"
        )
    lines.extend(
        [
            "",
            f"## Verdict — {verdict}\n",
            (
                "**PASS.** Under the fixed CPU-only instrument, changing only the PyTorch wheel build from `2.5.1+cu124` to `2.5.1+cpu` produced no acceptance-breaking API, state-schema, prediction, loss, label, optimizer-step, checkpoint, or focused-test difference. This authorizes only the later owner-controlled lock-pin step; it does not itself change a lock or workflow."
                if passed
                else "**FAIL.** The bridge did not satisfy every predeclared criterion. Do not restore the cu124 wheel to a hosted workflow merely to make installation appear successful; inspect the failing rows above and stop before any lock/workflow change."
            ),
            "",
            "## Scope limits\n",
            "- No CUDA kernel/backend equivalence was measured; both runs had `CUDA_VISIBLE_DEVICES=\"\"`.",
            "- MambaSL and FK-MAD numerical execution were excluded as required.",
            "- No external dataset, `data/` path, M4 canary, training sweep, or full hosted suite was used.",
            "- This result cannot be cited as model-quality, convergence, performance, throughput, or campaign-promotion evidence.",
            "- The host is local, not a GitHub-hosted image; the hosted-image baseline remains a separate measurement.",
            "",
            "## Raw generated artifacts\n",
        ]
    )
    for path in sorted(OUTPUT_DIR.glob("torch-cpu-bridge-*")):
        if path == REPORT_PATH or path == script or not path.is_file():
            continue
        lines.append(f"- `{path}` — SHA256 `{sha256_file(path)}`")
    REPORT_PATH.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def generate_failure_report(error: BaseException, provenance: dict[str, Any] | None) -> None:
    script = Path(__file__).resolve()
    source = (
        f"`{provenance['head']}`" if provenance is not None else "not established"
    )
    REPORT_PATH.write_text(
        "\n".join(
            [
                "# Owner Decision 3 — PyTorch 2.5.1 cu124-vs-CPU bridge",
                "",
                "**Verdict: FAIL**",
                "",
                f"The generator stopped with `{type(error).__name__}: {error}`.",
                f"Source: {source}",
                f"Generator: `{script}`",
                f"Generator SHA256: `{sha256_file(script)}`",
                "",
                "No requirement, workflow, source, test, or pyproject change was made. Do not put the cu124 wheel back into the hosted workflow merely to hide this failure.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def tensor_bytes(tensor: Any) -> bytes:
    import torch

    value = tensor.detach().cpu().contiguous()
    try:
        return value.numpy().tobytes(order="C")
    except TypeError:
        return value.view(torch.uint8).numpy().tobytes(order="C")


def length_delimited_hash(chunks: Iterable[bytes]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(len(chunk).to_bytes(8, "little"))
        digest.update(chunk)
    return digest.hexdigest()


def state_hashes(state: Mapping[str, Any]) -> dict[str, Any]:
    keys = sorted(state)
    shapes = {key: list(state[key].shape) for key in keys}
    dtypes = {key: str(state[key].dtype) for key in keys}
    values_sha = length_delimited_hash(
        chunk
        for key in keys
        for chunk in (key.encode("utf-8"), tensor_bytes(state[key]))
    )
    return {
        "tensor_count": len(keys),
        "keys_sha256": sha256_bytes(canonical_json_bytes(keys)),
        "shapes_sha256": sha256_bytes(canonical_json_bytes(shapes)),
        "dtypes_sha256": sha256_bytes(canonical_json_bytes(dtypes)),
        "values_sha256": values_sha,
    }


def cloned_state(state: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def output_record(tensor: Any) -> dict[str, Any]:
    values = tensor.detach().cpu().contiguous()
    return {
        "shape": list(values.shape),
        "dtype": str(values.dtype),
        "sha256": sha256_bytes(tensor_bytes(values)),
        "values": [float(value) for value in values.reshape(-1).tolist()],
        "finite": bool(values.isfinite().all().item()),
    }


def loss_record(loss: Any) -> tuple[float, str]:
    value = loss.detach().cpu().reshape(1)
    return float(value.item()), sha256_bytes(tensor_bytes(value))


def seed_everything(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_torch() -> Any:
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.set_default_dtype(torch.float32)
    return torch


def model_specs() -> list[dict[str, Any]]:
    import torch

    from offshore_dl.models.convtimenet import ConvTimeNetModel
    from offshore_dl.models.deeponet import DeepONetModel
    from offshore_dl.models.lstm import LSTMModel
    from offshore_dl.models.patchtst import PatchTSTModel
    from offshore_dl.models.tcn import TCNModel

    definitions: list[dict[str, Any]] = [
        {
            "id": "lstm_classification",
            "class": LSTMModel,
            "kwargs": {
                "task": "classification", "n_vars": 3, "n_classes": 4,
                "window_size": 16, "hidden_size": 8, "num_layers": 1,
                "dropout": 0.0, "bidirectional": True, "lr": 0.001,
                "weight_decay": 0.0001,
            },
            "shape": (2, 16, 3),
            "targets": torch.tensor([0, 3], dtype=torch.long),
        },
        {
            "id": "convtimenet_classification",
            "class": ConvTimeNetModel,
            "kwargs": {
                "task": "classification", "n_vars": 3, "n_classes": 4,
                "window_size": 16, "d_model": 8, "d_ff": 16,
                "patch_size": 4, "patch_stride": 2, "dw_ks": [3],
                "dropout": 0.0, "fc_dropout": 0.0, "lr": 0.001,
                "weight_decay": 0.0001,
            },
            "shape": (2, 16, 3),
            "targets": torch.tensor([1, 2], dtype=torch.long),
        },
        {
            "id": "deeponet_forecasting",
            "class": DeepONetModel,
            "kwargs": {
                "task": "forecasting", "n_vars": 3, "horizon": 4,
                "window_size": 16, "rank": 8, "branch_hidden": [16],
                "trunk_hidden": [16], "dropout": 0.0, "lr": 0.0005,
                "weight_decay": 0.0001,
            },
            "shape": (2, 16, 3),
            "targets": torch.linspace(0.25, -0.25, steps=8).reshape(2, 4),
        },
        {
            "id": "patchtst_classification",
            "class": PatchTSTModel,
            "kwargs": {
                "task": "classification", "n_vars": 3, "n_classes": 4,
                "window_size": 16, "patch_len": 4, "stride": 2,
                "d_model": 16, "n_heads": 4, "n_layers": 1, "d_ff": 32,
                "dropout": 0.0, "lr": 0.0001, "weight_decay": 0.01,
            },
            "shape": (2, 16, 3),
            "targets": torch.tensor([2, 0], dtype=torch.long),
        },
        {
            "id": "tcn_forecasting",
            "class": TCNModel,
            "kwargs": {
                "task": "forecasting", "n_vars": 3, "horizon": 4,
                "window_size": 16, "n_channels": 8, "n_layers": 2,
                "kernel_size": 3, "dropout": 0.0, "lr": 0.001,
                "weight_decay": 0.0001,
            },
            "shape": (2, 16, 3),
            "targets": torch.linspace(-0.1, 0.3, steps=8).reshape(2, 4),
        },
    ]
    for index, spec in enumerate(definitions):
        count = 1
        for dimension in spec["shape"]:
            count *= dimension
        spec["input"] = torch.linspace(-1.0, 1.0, steps=count).reshape(spec["shape"])
        spec["seed"] = 4200 + index
    return definitions


def gradient_hashes(model: Any) -> dict[str, Any]:
    gradients: dict[str, Any] = {}
    for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0]):
        gradients[name] = (
            None if parameter.grad is None else parameter.grad.detach().cpu().clone()
        )
    schema = {
        name: None
        if value is None
        else {"shape": list(value.shape), "dtype": str(value.dtype)}
        for name, value in gradients.items()
    }
    chunks: list[bytes] = []
    finite = True
    for name, value in gradients.items():
        chunks.append(name.encode("utf-8"))
        if value is None:
            chunks.append(b"<none>")
        else:
            chunks.append(tensor_bytes(value))
            finite &= bool(value.isfinite().all().item())
    return {
        "schema_sha256": sha256_bytes(canonical_json_bytes(schema)),
        "values_sha256": length_delimited_hash(chunks),
        "finite": finite,
    }


def stage_record(model: Any, output: Any, loss: Any) -> dict[str, Any]:
    loss_value, loss_sha = loss_record(loss)
    labels = (
        output.detach().argmax(dim=-1).cpu().tolist()
        if model.task == "classification"
        else None
    )
    return {
        "output": output_record(output),
        "loss": loss_value,
        "loss_sha256": loss_sha,
        "labels": labels,
    }


def measure_one_model(spec: dict[str, Any], checkpoint_dir: Path) -> dict[str, Any]:
    import torch

    seed_everything(spec["seed"])
    model = spec["class"](**spec["kwargs"]).cpu().train()
    initial_state = cloned_state(model.state_dict())
    optimizer = model.configure_optimizers()
    optimizer.zero_grad(set_to_none=True)
    model_input = spec["input"].clone()
    targets = spec["targets"].clone()

    pre_output = model(model_input)
    pre_loss = model.loss_from_outputs(pre_output, targets)
    pre = stage_record(model, pre_output, pre_loss)
    pre_loss.backward()
    gradients = gradient_hashes(model)
    optimizer.step()
    optimizer_step_completed = True

    post_output = model(model_input)
    post_loss = model.loss_from_outputs(post_output, targets)
    post = stage_record(model, post_output, post_loss)
    checkpoint_state = cloned_state(model.state_dict())

    payload = {
        "model_id": spec["id"],
        "kwargs": spec["kwargs"],
        "initial_state": initial_state,
        "model_state": checkpoint_state,
        "optimizer_state": optimizer.state_dict(),
        "input": model_input.detach().cpu(),
        "targets": targets.detach().cpu(),
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    checkpoint_bytes = buffer.getvalue()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{spec['id']}.pt"
    checkpoint_path.write_bytes(checkpoint_bytes)

    reopened = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=False)
    seed_everything(spec["seed"] + 1000)
    restored = spec["class"](**spec["kwargs"]).cpu()
    restored.load_state_dict(reopened["model_state"], strict=True)
    restored_optimizer = restored.configure_optimizers()
    restored_optimizer.load_state_dict(reopened["optimizer_state"])
    roundtrip_state_exact = all(
        torch.equal(restored.state_dict()[key].cpu(), checkpoint_state[key])
        for key in checkpoint_state
    )
    model.eval()
    restored.eval()
    with torch.no_grad():
        original_eval_output = model(model_input)
        restored_eval_output = restored(model_input)
        restored_eval_loss = restored.loss_from_outputs(restored_eval_output, targets)
    checkpoint_eval = stage_record(restored, restored_eval_output, restored_eval_loss)
    checkpoint_eval["same_as_original_in_arm"] = bool(
        torch.equal(original_eval_output, restored_eval_output)
    )

    parameter_shapes = {
        name: list(parameter.shape)
        for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0])
    }
    return {
        "id": spec["id"],
        "task": model.task,
        "class": f"{model.__class__.__module__}.{model.__class__.__name__}",
        "constructor_signature_source": f"{spec['class'].__module__}.{spec['class'].__name__}",
        "kwargs": spec["kwargs"],
        "input_shape": list(model_input.shape),
        "input_dtype": str(model_input.dtype),
        "input_sha256": sha256_bytes(tensor_bytes(model_input)),
        "targets_sha256": sha256_bytes(tensor_bytes(targets)),
        "parameter_shapes_sha256": sha256_bytes(canonical_json_bytes(parameter_shapes)),
        "initial_state": state_hashes(initial_state),
        "pre": pre,
        "gradients": gradients,
        "optimizer": {
            "class": f"{optimizer.__class__.__module__}.{optimizer.__class__.__name__}",
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
            "weight_decays": [group["weight_decay"] for group in optimizer.param_groups],
        },
        "optimizer_step_completed": optimizer_step_completed,
        "post": post,
        "checkpoint_state": state_hashes(checkpoint_state),
        "checkpoint_eval": checkpoint_eval,
        "checkpoint": {
            "path": os.fspath(checkpoint_path),
            "sha256": sha256_bytes(checkpoint_bytes),
            "bytes": len(checkpoint_bytes),
            "roundtrip_state_exact": roundtrip_state_exact,
            "roundtrip_optimizer_state_entries": len(restored_optimizer.state),
        },
    }


def measure_arm(arm: str, output_json: Path, checkpoint_dir: Path) -> int:
    try:
        torch = configure_torch()
        import numpy as np

        build_config = torch.__config__.show()
        api_surface = {
            name: bool(value)
            for name, value in {
                "torch.tensor": callable(torch.tensor),
                "torch.save": callable(torch.save),
                "torch.load": callable(torch.load),
                "torch.use_deterministic_algorithms": callable(torch.use_deterministic_algorithms),
                "torch.nn.LSTM": callable(torch.nn.LSTM),
                "torch.nn.Conv1d": callable(torch.nn.Conv1d),
                "torch.nn.functional.grid_sample": callable(torch.nn.functional.grid_sample),
                "torch.optim.AdamW": callable(torch.optim.AdamW),
            }.items()
        }
        tensor = torch.linspace(-2.0, 2.0, steps=24, dtype=torch.float32).reshape(2, 3, 4)
        tensor_buffer = io.BytesIO()
        torch.save(tensor, tensor_buffer)
        tensor_serialized = tensor_buffer.getvalue()
        reopened = torch.load(
            io.BytesIO(tensor_serialized), map_location="cpu", weights_only=True
        )
        tensor_roundtrip = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "value_sha256": sha256_bytes(tensor_bytes(tensor)),
            "serialized_sha256": sha256_bytes(tensor_serialized),
            "serialized_bytes": len(tensor_serialized),
            "roundtrip_exact": bool(torch.equal(tensor, reopened)),
            "reopened_values": [float(value) for value in reopened.reshape(-1).tolist()],
        }

        models = [measure_one_model(spec, checkpoint_dir) for spec in model_specs()]
        payload = {
            "status": "ok",
            "arm": arm,
            "source_head": EXPECTED_HEAD,
            "torch_metadata": {
                "version": torch.__version__,
                "semantic_version": torch.__version__.split("+", 1)[0],
                "cuda_build": torch.version.cuda,
                "git_version": torch.version.git_version,
                "debug": torch.version.debug,
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_device_count": int(torch.cuda.device_count()),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "ld_library_path": os.environ.get("LD_LIBRARY_PATH"),
                "num_threads": torch.get_num_threads(),
                "num_interop_threads": torch.get_num_interop_threads(),
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "build_config_sha256": sha256_bytes(build_config.encode()),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "platform": platform.platform(),
            },
            "api_surface": api_surface,
            "api_surface_sha256": sha256_bytes(canonical_json_bytes(api_surface)),
            "tensor_roundtrip": tensor_roundtrip,
            "models": models,
        }
        write_json(output_json, payload)
        return 0
    except Exception as error:  # noqa: BLE001 - canary must still emit evidence
        write_json(
            output_json,
            {
                "status": "error",
                "arm": arm,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        print(f"ARM {arm} FAIL: {type(error).__name__}: {error}")
        return 1


def cross_check_arm(
    consumer: str,
    origin: str,
    origin_json: Path,
    checkpoint_dir: Path,
    output_json: Path,
) -> int:
    try:
        torch = configure_torch()
        origin_payload = json.loads(origin_json.read_text(encoding="utf-8"))
        origin_models = {item["id"]: item for item in origin_payload["models"]}
        results = []
        all_within = True
        all_labels = True
        for spec in model_specs():
            checkpoint = torch.load(
                checkpoint_dir / f"{spec['id']}.pt",
                map_location="cpu",
                weights_only=False,
            )
            seed_everything(spec["seed"] + 2000)
            model = spec["class"](**checkpoint["kwargs"]).cpu()
            model.load_state_dict(checkpoint["model_state"], strict=True)
            optimizer = model.configure_optimizers()
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            model.eval()
            with torch.no_grad():
                output = model(checkpoint["input"])
                loss = model.loss_from_outputs(output, checkpoint["targets"])
            stage = stage_record(model, output, loss)
            expected = origin_models[spec["id"]]["checkpoint_eval"]
            output_delta = max_abs_difference(
                stage["output"]["values"], expected["output"]["values"]
            )
            loss_delta = abs(float(stage["loss"]) - float(expected["loss"]))
            labels_equal = stage.get("labels") == expected.get("labels")
            within = output_delta <= THRESHOLD_FLOAT32 and loss_delta <= THRESHOLD_FLOAT32
            all_within &= within
            all_labels &= labels_equal
            results.append(
                {
                    "id": spec["id"],
                    "output_sha256": stage["output"]["sha256"],
                    "expected_output_sha256": expected["output"]["sha256"],
                    "output_max_abs": output_delta,
                    "loss_abs": loss_delta,
                    "labels_identical": labels_equal,
                    "within_threshold": within,
                    "optimizer_state_entries": len(optimizer.state),
                }
            )
        payload = {
            "status": "ok",
            "consumer_arm": consumer,
            "origin_arm": origin,
            "all_outputs_within_threshold": all_within,
            "all_labels_identical": all_labels,
            "models": results,
        }
        write_json(output_json, payload)
        return 0 if all_within and all_labels else 1
    except Exception as error:  # noqa: BLE001 - canary must still emit evidence
        write_json(
            output_json,
            {
                "status": "error",
                "consumer_arm": consumer,
                "origin_arm": origin,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        return 1


def compare_state_tensors(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    keys_equal = list(left) == list(right)
    common = sorted(set(left) & set(right))
    shapes_equal = keys_equal and all(left[key].shape == right[key].shape for key in common)
    dtypes_equal = keys_equal and all(left[key].dtype == right[key].dtype for key in common)
    max_abs = 0.0
    exact = keys_equal and shapes_equal and dtypes_equal
    for key in common:
        a, b = left[key].detach().cpu(), right[key].detach().cpu()
        if a.shape != b.shape:
            max_abs = float("inf")
            exact = False
            continue
        exact &= bool(torch.equal(a, b))
        if a.numel() == 0:
            continue
        if a.is_floating_point() or a.is_complex():
            delta = float((a.to(torch.float64) - b.to(torch.float64)).abs().max().item())
        else:
            delta = 0.0 if torch.equal(a, b) else float("inf")
        max_abs = max(max_abs, delta)
    return {
        "keys_equal": keys_equal,
        "shapes_equal": shapes_equal,
        "dtypes_equal": dtypes_equal,
        "schema_equal": keys_equal and shapes_equal and dtypes_equal,
        "exact": exact,
        "max_abs": max_abs,
        "left_hashes": state_hashes(left),
        "right_hashes": state_hashes(right),
    }


def compare_checkpoints(checkpoint_a: Path, checkpoint_b: Path, output_json: Path) -> int:
    try:
        torch = configure_torch()
        models: dict[str, Any] = {}
        all_schema = True
        all_within = True
        for model_id in MODEL_IDS:
            left = torch.load(
                checkpoint_a / f"{model_id}.pt", map_location="cpu", weights_only=False
            )
            right = torch.load(
                checkpoint_b / f"{model_id}.pt", map_location="cpu", weights_only=False
            )
            initial = compare_state_tensors(left["initial_state"], right["initial_state"])
            final = compare_state_tensors(left["model_state"], right["model_state"])
            schema_equal = initial["schema_equal"] and final["schema_equal"]
            within = initial["max_abs"] <= THRESHOLD_FLOAT32 and final["max_abs"] <= THRESHOLD_FLOAT32
            all_schema &= schema_equal
            all_within &= within
            models[model_id] = {
                "schema_equal": schema_equal,
                "initial_state_exact": initial["exact"],
                "initial_state_max_abs": initial["max_abs"],
                "model_state_exact": final["exact"],
                "model_state_max_abs": final["max_abs"],
                "initial_state_a": initial["left_hashes"],
                "initial_state_b": initial["right_hashes"],
                "model_state_a": final["left_hashes"],
                "model_state_b": final["right_hashes"],
            }
        payload = {
            "status": "ok",
            "all_schema_equal": all_schema,
            "all_values_within_threshold": all_within,
            "models": models,
        }
        write_json(output_json, payload)
        return 0 if all_schema and all_within else 1
    except Exception as error:  # noqa: BLE001 - canary must still emit evidence
        write_json(
            output_json,
            {"status": "error", "error_type": type(error).__name__, "error": str(error)},
        )
        return 1


def orchestrate() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, Any] | None = None
    try:
        provenance = prepare_source_snapshot()
        python311 = shutil.which("python3.11")
        if python311 is None:
            raise RuntimeError("python3.11 executable not found")

        for arm in ("A", "B"):
            build_arm(arm, python311)
        freezes = {arm: pip_freeze(arm) for arm in ("A", "B")}
        arm_runs = {arm: run_arm_measurement(arm) for arm in ("A", "B")}
        results = {arm: arm_runs[arm][1] for arm in ("A", "B")}
        failed_measurements = {
            arm: result.get("error", "unknown measurement error")
            for arm, result in results.items()
            if result.get("status") != "ok"
        }
        if failed_measurements:
            raise RuntimeError(f"arm measurement failure: {failed_measurements}")
        tests = {arm: run_focused_tests(arm) for arm in ("A", "B")}

        crosses: dict[str, dict[str, Any]] = {}
        checkpoint_comparison: dict[str, Any] = {"status": "not-run", "models": {}}
        if results["A"].get("status") == results["B"].get("status") == "ok":
            crosses["B-loads-A"] = run_cross_check(
                "B",
                "A",
                OUTPUT_DIR / "torch-cpu-bridge-A-raw.json",
                WORK_ROOT / "checkpoints-A",
            )
            crosses["A-loads-B"] = run_cross_check(
                "A",
                "B",
                OUTPUT_DIR / "torch-cpu-bridge-B-raw.json",
                WORK_ROOT / "checkpoints-B",
            )
            checkpoint_comparison = run_checkpoint_comparison()
        else:
            crosses = {
                "B-loads-A": {"status": "not-run"},
                "A-loads-B": {"status": "not-run"},
            }

        passed, checks, rows = compare_results(
            results, freezes, tests, crosses, checkpoint_comparison
        )
        generate_report(
            provenance=provenance,
            results=results,
            freezes=freezes,
            tests=tests,
            crosses=crosses,
            checkpoint_comparison=checkpoint_comparison,
            checks=checks,
            rows=rows,
            passed=passed,
        )
        print(f"RESULT torch-cpu-bridge: {'PASS' if passed else 'FAIL'}")
        print(f"report={REPORT_PATH}")
        return 0 if passed else 1
    except Exception as error:  # noqa: BLE001 - canary must still emit evidence
        generate_failure_report(error, provenance)
        print(f"RESULT torch-cpu-bridge: FAIL ({type(error).__name__}: {error})")
        print(f"report={REPORT_PATH}")
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--measure-arm", choices=("A", "B"))
    mode.add_argument("--cross-check-arm", choices=("A", "B"))
    mode.add_argument("--compare-checkpoints", action="store_true")
    parser.add_argument("--origin-arm", choices=("A", "B"))
    parser.add_argument("--origin-json", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--checkpoint-a", type=Path)
    parser.add_argument("--checkpoint-b", type=Path)
    parser.add_argument("--output-json", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.measure_arm:
        if args.output_json is None or args.checkpoint_dir is None:
            raise SystemExit("--measure-arm requires --output-json and --checkpoint-dir")
        return measure_arm(args.measure_arm, args.output_json, args.checkpoint_dir)
    if args.cross_check_arm:
        if (
            args.origin_arm is None
            or args.origin_json is None
            or args.checkpoint_dir is None
            or args.output_json is None
        ):
            raise SystemExit(
                "--cross-check-arm requires --origin-arm, --origin-json, --checkpoint-dir, and --output-json"
            )
        return cross_check_arm(
            args.cross_check_arm,
            args.origin_arm,
            args.origin_json,
            args.checkpoint_dir,
            args.output_json,
        )
    if args.compare_checkpoints:
        if args.checkpoint_a is None or args.checkpoint_b is None or args.output_json is None:
            raise SystemExit(
                "--compare-checkpoints requires --checkpoint-a, --checkpoint-b, and --output-json"
            )
        return compare_checkpoints(args.checkpoint_a, args.checkpoint_b, args.output_json)
    return orchestrate()


if __name__ == "__main__":
    raise SystemExit(main())
