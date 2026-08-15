#!/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/bin/python
from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path("/home/samarone/Documents/final_msc_prh-rrv1-main")
PYTHON = REPO / ".venv/bin/python"
EXPECTED_FULL = 3_561
EXPECTED_EXCLUDED = 47
EXPECTED_SELECTED = 3_514
MAMBA_MODULES = ("tests/test_fkmad.py", "tests/test_mambasl.py")


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect(label: str, targets: list[str], environment: dict[str, str]) -> tuple[int, int, list[str]]:
    command = [
        os.fspath(PYTHON),
        "-m",
        "pytest",
        *targets,
        "-qq",
        "--collect-only",
        "--no-header",
        "-p",
        "no:cacheprovider",
    ]
    print(f"command[{label}]=" + " ".join(command))
    completed = subprocess.run(
        command,
        cwd=REPO,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    combined = completed.stdout + completed.stderr
    summary_matches = re.findall(r"(?P<count>\d+) tests? collected", combined)
    if not summary_matches:
        print(combined)
        raise RuntimeError(f"{label} collection summary was not found")
    node_ids = [line for line in completed.stdout.splitlines() if line.startswith("tests/")]
    error_matches = re.findall(r"(?P<count>\d+) errors?", combined)
    errors = max((int(value) for value in error_matches), default=0)
    count = int(summary_matches[-1])
    print(f"collection[{label}].returncode={completed.returncode}")
    print(f"collection[{label}].count={count}")
    print(f"collection[{label}].errors={errors}")
    print(f"collection[{label}].node_ids={len(node_ids)}")
    if completed.returncode != 0:
        print(combined)
    return count, errors, node_ids


def check(label: str, actual: object, expected: object) -> bool:
    passed = actual == expected
    print(f"CHECK {label}: {'PASS' if passed else 'FAIL'} (actual={actual!r}, expected={expected!r})")
    return passed


def main() -> int:
    script = Path(__file__).resolve()
    print("Phase 6 hosted-CPU no-Mamba partition validation")
    print(f"script={script}")
    print(f"script_sha256={sha256_file(script)}")
    print(f"repo={REPO}")
    print(f"python_executable={sys.executable}")
    print(f"python={platform.python_version()}")
    print(f"platform={platform.platform()}")
    print(f"pytest={importlib.metadata.version('pytest')}")
    print("excluded_modules=" + ",".join(MAMBA_MODULES))

    base_environment = os.environ.copy()
    base_environment["PYTHONDONTWRITEBYTECODE"] = "1"
    base_environment["PYTHONPATH"] = os.fspath(REPO / "src")

    full_count, full_errors, _ = collect("full", ["tests"], base_environment)
    excluded_count, excluded_errors, _ = collect(
        "mamba-excluded", list(MAMBA_MODULES), base_environment
    )

    with tempfile.TemporaryDirectory(prefix="rrv1-nomamba-") as temporary:
        stub_root = Path(temporary)
        for package in ("mamba_ssm", "causal_conv1d"):
            package_root = stub_root / package
            package_root.mkdir()
            (package_root / "__init__.py").write_text(
                f'raise ImportError("simulated absent {package} (hosted-cpu partition validation)")\n',
                encoding="utf-8",
            )
        no_mamba_environment = base_environment.copy()
        no_mamba_environment["PYTHONPATH"] = (
            os.fspath(stub_root) + os.pathsep + os.fspath(REPO / "src")
        )
        blocker = subprocess.run(
            [os.fspath(PYTHON), "-c", "import mamba_ssm"],
            cwd=REPO,
            env=no_mamba_environment,
            check=False,
            capture_output=True,
            text=True,
        )
        blocker_active = blocker.returncode != 0 and "simulated absent mamba_ssm" in blocker.stderr
        print(f"no_mamba_blocker_active={blocker_active}")
        selected_count, selected_errors, selected_nodes = collect(
            "simulated-no-mamba",
            ["tests", *[f"--ignore={module}" for module in MAMBA_MODULES]],
            no_mamba_environment,
        )

    selected_manifest = "".join(f"{node}\n" for node in selected_nodes).encode("utf-8")
    print(f"selected_node_manifest_sha256={sha256_bytes(selected_manifest)}")
    print(f"expected_remainder={full_count - excluded_count}")

    checks = (
        check("full suite count", full_count, EXPECTED_FULL),
        check("full suite collection errors", full_errors, 0),
        check("Mamba exclusion count", excluded_count, EXPECTED_EXCLUDED),
        check("Mamba exclusion collection errors", excluded_errors, 0),
        check("no-Mamba blocker", blocker_active, True),
        check("selected no-Mamba count", selected_count, EXPECTED_SELECTED),
        check("selected no-Mamba collection errors", selected_errors, 0),
        check("partition arithmetic", full_count - excluded_count, selected_count),
        check("selected node-id count", len(selected_nodes), selected_count),
    )
    passed = all(checks)
    print(f"RESULT hosted-cpu-partition: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"RESULT hosted-cpu-partition: FAIL ({type(error).__name__}: {error})")
        raise
