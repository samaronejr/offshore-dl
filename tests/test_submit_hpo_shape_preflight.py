from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _write_executable(path: Path, body: str) -> None:
    _ = path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


def _passing_receipt(models: dict[str, dict[str, object]]) -> str:
    return json.dumps(
        {"input_shape": [2, 14, 81], "models": models, "status": "pass"},
        sort_keys=True,
    )


def _run_submission(
    tmp_path: Path,
    receipt: str,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    executable_dir = tmp_path / "bin"
    executable_dir.mkdir()
    order_log = tmp_path / "order.log"
    _write_executable(
        executable_dir / "python",
        "#!/usr/bin/env bash\n"
        "if [[ \"${1:-}\" == \"-c\" ]]; then exec \"${TEST_PYTHON}\" \"$@\"; fi\n"
        "printf 'preflight\\n' >>\"${ORDER_LOG}\"\n"
        "printf '%s\\n' \"${PREFLIGHT_RECEIPT}\"\n",
    )
    _write_executable(
        executable_dir / "sbatch",
        "#!/usr/bin/env bash\nprintf 'sbatch\\n' >>\"${ORDER_LOG}\"\n",
    )
    manifest = tmp_path / "models.txt"
    _ = manifest.write_text("lstm\n", encoding="utf-8")
    environment = os.environ.copy()
    environment.update(
        {
            "CAMPAIGN_ID": "shape-preflight-order",
            "DRY_RUN": "0",
            "LOG_DIR": str(tmp_path / "logs"),
            "MANIFEST": str(manifest),
            "ORDER_LOG": str(order_log),
            "OUTPUT_DIR": str(tmp_path / "results"),
            "PATH": f"{executable_dir}:{environment['PATH']}",
            "PREFLIGHT_RECEIPT": receipt,
            "PROJECT": str(REPOSITORY_ROOT),
            "STORAGE_DIR": str(tmp_path / "storage"),
            "TEST_PYTHON": sys.executable,
            "USE_CONTAINER": "0",
        }
    )
    completed = subprocess.run(
        ["bash", "scripts/submit_hpo_3w_array.sh"],
        cwd=REPOSITORY_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return completed, order_log


def test_array_submission_runs_shape_preflight_before_sbatch(tmp_path: Path) -> None:
    # Given: a valid receipt whose model map was serialized with sorted keys.
    model_names = ("lstm", "deeponet", "patchtst", "convtimenet", "mambasl", "fkmad")
    receipt = _passing_receipt({name: {} for name in model_names})

    # When: the real array submission launcher reaches its submission boundary.
    completed, order_log = _run_submission(tmp_path, receipt)

    # Then: shape compatibility is proven before any sbatch process starts.
    assert completed.returncode == 0, completed.stderr
    assert order_log.read_text(encoding="utf-8").splitlines() == [
        "preflight",
        "sbatch",
    ]


@pytest.mark.parametrize(
    "model_names",
    [
        ("lstm", "deeponet", "patchtst", "convtimenet", "mambasl"),
        (
            "lstm",
            "deeponet",
            "patchtst",
            "convtimenet",
            "mambasl",
            "fkmad",
            "unexpected",
        ),
    ],
    ids=("missing", "extra"),
)
def test_array_submission_rejects_non_exact_preflight_model_set(
    tmp_path: Path,
    model_names: tuple[str, ...],
) -> None:
    # Given: a passing receipt with a missing or extra model-map member.
    receipt = _passing_receipt({name: {} for name in model_names})

    # When: the launcher validates the preflight receipt before submission.
    completed, order_log = _run_submission(tmp_path, receipt)

    # Then: malformed membership fails closed before sbatch.
    assert completed.returncode != 0
    assert order_log.read_text(encoding="utf-8").splitlines() == ["preflight"]


def test_array_submission_validates_explicit_model_order_separately(
    tmp_path: Path,
) -> None:
    # Given: exact model-map membership but an explicitly invalid execution order.
    model_names = ("lstm", "deeponet", "patchtst", "convtimenet", "mambasl", "fkmad")
    receipt_payload = json.loads(
        _passing_receipt({name: {} for name in model_names})
    )
    receipt_payload["model_order"] = sorted(model_names)

    # When: the launcher validates the distinct model_order field.
    completed, order_log = _run_submission(
        tmp_path,
        json.dumps(receipt_payload, sort_keys=True),
    )

    # Then: map key order remains irrelevant while the explicit order fails closed.
    assert completed.returncode != 0
    assert order_log.read_text(encoding="utf-8").splitlines() == ["preflight"]
