PYTHON ?= python
RUFF ?= ruff
export PYTHONPATH := $(CURDIR)/src:$(CURDIR)
export PYTHONDONTWRITEBYTECODE := 1
export CUDA_VISIBLE_DEVICES :=
export HF_HUB_OFFLINE := 1
export TRANSFORMERS_OFFLINE := 1
export OFFSHORE_DL_TEST_EXECUTION_POLICY := synthetic-cpu
export PYTEST_PLUGINS := scripts.ci.pytest_execution_policy
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1

.PHONY: help check-imports test lint
help:
	@printf '%s\n' 'check-imports  Verify this checkout and interpreter' \
	    'test           Run offline synthetic CPU tests (raw pytest status)' \
	    'lint           Run Ruff on source, scripts and tests'

check-imports:
	@$(PYTHON) -c 'from pathlib import Path; import sys, offshore_dl; p = Path(offshore_dl.__file__).resolve(); print(sys.executable, p); sys.exit(p != Path("src/offshore_dl/__init__.py").resolve())'

# Use the reviewed resource boundaries, never the failure baseline, for selection.
define CPU_TEST
import json, os, sys
from pathlib import Path
root = Path("tests/partitions")
lines = (root / "hosted_cpu_py311.txt").read_text().splitlines()
groups = json.loads((root / "hosted_cpu_ownership.json").read_text())["groups"]
args = ["--" + line.replace(" ", "=", 1) for line in lines if line and not line.startswith("#")]
for group in groups:
    if group["owner"] == "scientific":
        args.extend("--deselect=" + node for node in group["node_ids"])
os.execv(sys.executable, [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", *args])
endef
export CPU_TEST

test: check-imports
	@$(PYTHON) -c "$$CPU_TEST"

lint:
	$(RUFF) check --no-cache src scripts tests
