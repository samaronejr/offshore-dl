---
id: S01-UAT
parent: S01
milestone: M002
written: 2026-03-15
---

# S01: Docker GPU Pipeline — Build, Run, Verify — UAT

**Milestone:** M002
**Written:** 2026-03-15

## UAT Type

- UAT mode: artifact-driven
- Why this mode is sufficient: All slice deliverables produce verifiable machine-readable outputs — image existence, test pass counts, and GPU memory metrics in `results/lstm/cdf.json`. No human-subjective judgment is required. The result JSON is the ground truth.

## Preconditions

1. The build machine has NVIDIA GPU with driver ≥ 525.60.13 (CUDA 12.4+ host driver)
2. `nvidia-container-toolkit` is installed and the Docker daemon can see the GPU
3. Working directory is the project root (same as this worktree: `/home/samarone/Documents/final_msc_prh/.gsd/worktrees/M002`)
4. `docker` daemon is running and the current user has permission to run `docker` commands
5. At least 25GB free disk space (image is ~18.5GB)

## Smoke Test

```bash
docker run --rm --gpus all offshore-dl:train python -c \
  "import torch; print('CUDA:', torch.cuda.is_available()); import offshore_dl; print('Package: OK')"
```
**Expected:** Prints `CUDA: True` and `Package: OK`. If CUDA is False, GPU passthrough is broken. If Package import fails, pip install in the image is broken.

---

## Test Cases

### 1. Docker image exists and is tagged correctly

```bash
docker images offshore-dl --format "{{.Repository}}:{{.Tag}} {{.Size}}"
```

1. Run the command above.
2. **Expected:** Output contains `offshore-dl:train` with size roughly 18-20GB. Image must exist before any downstream tests run.

---

### 2. Docker build succeeds from project root

```bash
docker build -t offshore-dl:train -f docker/Dockerfile .
```

1. Run from project root.
2. Wait for build to complete (first build ~5 min; cached rebuild ~30s).
3. **Expected:** Command exits 0. Final lines show `Successfully tagged offshore-dl:train`. No `ERROR` or `pip install` failures in the output.

**Failure signal:** Any `pip install` error in the build log means a dependency in `pyproject.toml [fm]` or the base `[project.dependencies]` is pinned to an unavailable version. Check the CUDA/PyTorch version compatibility matrix.

---

### 3. GPU passthrough works inside container

```bash
docker run --rm --gpus all offshore-dl:train python -c "import torch; print(torch.cuda.is_available())"
```

1. Run the command above.
2. **Expected:** Prints `True`. The RTX 3090 (or equivalent) must be visible to PyTorch inside the container.

**Edge case — no GPU available:** Without `--gpus all` or without nvidia-container-toolkit, this prints `False`. The fix is to install nvidia-container-toolkit on the host and restart the Docker daemon, not to change the Dockerfile.

---

### 4. All 214 tests pass inside container

```bash
docker run --rm --gpus all \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/results:/app/results" \
  -v "$(pwd)/mlruns:/app/mlruns" \
  offshore-dl:train pytest tests/ --tb=short -q
```

Or equivalently via the convenience wrapper:
```bash
scripts/docker_run.sh pytest tests/ --tb=short -q
```

1. Run either command.
2. **Expected:** `214 passed` (or more if new tests were added). Zero failures. Up to 2 warnings are acceptable (known deprecation warnings from dependencies).

**Failure signal:** If pytest is missing (`ModuleNotFoundError: No module named 'pytest'`), the Dockerfile `[dev]` extras are not installed. Rebuild the image.

---

### 5. GPU training produces non-zero GPU memory metric

```bash
docker run --rm --gpus all \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/results:/app/results" \
  -v "$(pwd)/mlruns:/app/mlruns" \
  offshore-dl:train \
  python -m offshore_dl.run_experiment --model lstm --dataset cdf --device cuda --max-epochs 3
```

Then inspect the result:
```bash
cat results/lstm/cdf.json | python3 -c \
  "import json,sys; r=json.load(sys.stdin); gpu=r['cost']['gpu_memory_peak_mb_mean']; print(f'GPU peak: {gpu} MB'); assert gpu > 0, 'GPU memory is 0 — device passthrough bug!'"
```

1. Run the training command (takes ~1 minute for 3 epochs on CDF).
2. Run the inspection command on the resulting JSON.
3. **Expected:** Prints `GPU peak: 127.48 MB` (or similar non-zero value). The assert must pass. Wall time should be < 5s for 3 epochs on CDF.

**Failure signal — GPU memory is 0.0:** The ExperimentRunner is not using cfg.device. Check `src/offshore_dl/training/experiment.py` line ~195; it must read `getattr(self.cfg, "device", "cpu")`, not `"cpu"`.

---

### 6. docker_run.sh convenience wrapper works

```bash
bash -n scripts/docker_run.sh  # syntax check
ls -la scripts/docker_run.sh   # must be executable
```

1. Run syntax check — must exit 0.
2. Check executable bit — must show `-rwxrwxr-x` or similar (+x).
3. Run a simple command through the wrapper:
   ```bash
   scripts/docker_run.sh python -c "import offshore_dl; print('OK')"
   ```
4. **Expected:** Prints the `docker run` invocation line (`▸ Running: docker run ...`), then `OK`.

---

### 7. Failure-path diagnostic command works without GPU

```bash
docker run --rm offshore-dl:train python -c \
  "import torch; print('CUDA:', torch.cuda.is_available()); \
   print('Torch:', torch.__version__); \
   import offshore_dl; print('Package: OK')"
```

1. Run **without** `--gpus all`.
2. **Expected:** Prints `CUDA: False`, `Torch: 2.10.0+cu128` (or similar), `Package: OK`. This verifies that even without GPU, the diagnostic surfaces the right information and doesn't raise an ImportError.

---

## Edge Cases

### Missing GPU driver / nvidia-container-toolkit not installed

1. Run `docker run --rm --gpus all offshore-dl:train nvidia-smi`.
2. **Expected failure:** Docker prints an error about missing runtime or unknown flag `--gpus`. This indicates the host nvidia-container-toolkit setup is broken, not the image.
3. Workaround: Install nvidia-container-toolkit (`apt-get install -y nvidia-container-toolkit && systemctl restart docker`).

---

### HuggingFace token not set

1. Run `scripts/docker_run.sh python -c "print('HF_TOKEN ok')"` without `HF_TOKEN` in environment.
2. **Expected:** Command runs normally. The wrapper conditionally adds `-e HF_TOKEN` only when the host env var is set. Absence is not an error.
3. HF_TOKEN is only needed when downloading gated models (TimesFM 2.5, TiRex) — S02 scope.

---

### Read-only data mount — writing to /app/data inside container

1. Run `scripts/docker_run.sh bash -c "touch /app/data/test_write 2>&1 || echo 'READ_ONLY: expected'"`.
2. **Expected:** Prints `READ_ONLY: expected`. The data volume is mounted `:ro` — any attempt to write to `/app/data` inside the container must fail.
3. All experiment outputs must go to `/app/results`, `/app/mlruns`, or `/app/reports`.

---

## Failure Signals

- **`CUDA: False`** in smoke test with `--gpus all` → nvidia-container-toolkit not installed or GPU driver version mismatch
- **`gpu_memory_peak_mb_mean: 0.0`** in result JSON → ExperimentRunner device hardcoded to "cpu" (D#32 bug, should be fixed; check experiment.py line ~195)
- **`ModuleNotFoundError: No module named 'pytest'`** → Dockerfile missing `[dev]` extras in train stage (D#34)
- **`ModuleNotFoundError: No module named 'offshore_dl'`** → `pip install -e .` failed in Docker build; check pyproject.toml syntax
- **`pip._internal.exceptions.InstallationError`** during build → dependency version conflict; check that chronos-forecasting, accelerate, einops are compatible with the installed torch version
- **`docker: Error response from daemon: could not select device driver "" with capabilities`** → nvidia-container-toolkit not configured; run `nvidia-ctk runtime configure --runtime=docker && systemctl restart docker`

## Requirements Proved By This UAT

- **R013** (Dual-Compute Support) — PASS: Docker image builds, GPU training works, result JSON contains non-zero GPU metrics. This UAT directly validates the Docker half of R013.

## Not Proven By This UAT

- Singularity compatibility (`singularity pull docker://`) — S04 scope
- TimesFM and TiRex running inside Docker — S02 scope
- Full-scale training (208k windows, StratifiedGroupKFoldCV) — S03 scope
- Multi-horizon sweeps (7d/14d/30d/90d) and per-well mode — S03 scope
- NACAD HPC Slurm job execution — S04 scope

## Notes for Tester

- The image must be **rebuilt** on each new machine — there is no registry push yet. Run `docker build -t offshore-dl:train -f docker/Dockerfile .` on the target machine before the test cases.
- First build downloads ~8GB of CUDA/PyTorch layers; subsequent builds use Docker layer cache and take ~30s.
- `scripts/docker_run.sh` auto-detects the project root from its own location (`dirname "$0"/..`), so it works from any subdirectory.
- GPU memory of 127 MB for 3-epoch LSTM/CDF is a light baseline. PatchTST and DeepONet with attention will use significantly more. Expect 2-8 GB for full-scale runs.
- The `mlruns/` volume mount enables MLflow UI (`mlflow ui --backend-store-uri mlruns/`) on the host after a container run.
