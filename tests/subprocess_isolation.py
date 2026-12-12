"""Run a test body in a fresh subprocess so it cannot poison forked children.

Some tests initialize torch's CUDA context or autograd engine in the pytest
process (real training, ``torch.cuda`` probes, real backward passes). Any later
test that ``fork()``s a child - notably ``scripts/run_m4_smoke.py``'s supervised
cell - inherits that state and dies with ``CUDA error: initialization error``
or ``RuntimeError: Unable to handle autograd's threading in combination with
fork-based multiprocessing``.

``isolated_in_subprocess`` re-invokes pytest on the test's own nodeid in a
subprocess. The real body runs only inside the child (flag env var set), so
the parent pytest process never touches torch runtime state. The parent test
fails iff the subprocess pytest exits non-zero, with the child's output
attached for debugging.
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
from pathlib import Path

_FLAG = "OFFSHORE_DL_TEST_ISOLATED_SUBPROCESS"
_ROOT = Path(__file__).resolve().parents[1]
_TIMEOUT_SECONDS = 900


def isolated_in_subprocess(fn):
    """Decorator: run the wrapped test in a fresh ``python -m pytest`` child."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if os.environ.get(_FLAG) == "1":
            return fn(*args, **kwargs)
        # PYTEST_CURRENT_TEST looks like "tests/test_x.py::test_y[p] (call)".
        nodeid = os.environ["PYTEST_CURRENT_TEST"].rsplit(" ", 1)[0]
        env = dict(os.environ)
        env[_FLAG] = "1"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                nodeid,
            ],
            cwd=_ROOT,
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
        )
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        assert result.returncode == 0, (
            f"isolated subprocess run of {nodeid} exited "
            f"{result.returncode}\n{result.stdout}\n{result.stderr}"
        )

    return wrapper
