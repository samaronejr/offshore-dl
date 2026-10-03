"""Exercise the shell launcher without containers, models, or network access."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path


def test_mlflow_launcher_uses_supported_tracking_defaults(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command in ("bash", "dirname", "date", "tail"):
        executable = shutil.which(command)
        assert executable is not None
        (bin_dir / command).symlink_to(executable)
    for command, body in {
        "docker": 'printf "%s\\n" "$*" >> "$LAUNCHER_CALLS"\n',
        "curl": "exit 0\n",
        "sleep": "exit 0\n",
    }.items():
        executable = bin_dir / command
        executable.write_text("#!/bin/sh\n" + body)
        executable.chmod(0o755)

    calls_path = tmp_path / "calls.txt"
    env = os.environ.copy()
    env.pop("BASH_ENV", None)
    env.pop("ENV", None)
    env.update(PATH=str(bin_dir), LAUNCHER_CALLS=str(calls_path))
    result = subprocess.run(
        [str(root / "scripts/run_mlflow_tracked.sh")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    compose = ["compose", "-f", "docker/docker-compose.yml"]
    assert [shlex.split(line) for line in calls_path.read_text().splitlines()] == [
        [*compose, "up", "mlflow", "-d"],
        [
            *compose, "run", "--rm", "train", "python",
            "scripts/run_production_3w_features.py", "--device", "cuda",
        ],
        [
            *compose, "run", "--rm", "train", "python",
            "scripts/run_production_ganymede.py", "--device", "cuda",
        ],
    ]
