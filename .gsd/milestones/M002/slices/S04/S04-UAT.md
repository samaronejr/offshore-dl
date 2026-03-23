---
id: S04
parent: M002
milestone: M002
uat_type: artifact-driven
---

# S04: Singularity & NACAD HPC Integration — UAT

**Milestone:** M002
**Written:** 2026-03-16

## UAT Type

- UAT mode: artifact-driven (local syntax/structure) + human-experience (NACAD runtime execution)
- Why this mode is sufficient: Scripts are write-once-run-remotely infrastructure. Local verification proves correctness of logic, mount patterns, env var handling, and Slurm directives. Full runtime verification on NACAD requires an operator to submit a real Slurm job — this is documented as the deferred human UAT component and is outside what can be automated locally.

## Preconditions

**For local UAT (artifact-driven):**
- Working directory is the project root (where `scripts/` exists)
- `docker_run.sh` exists as the reference mount pattern

**For NACAD UAT (human-experience — deferred):**
- NACAD account with GPU allocation
- `offshore-dl:train` Docker image pushed to GHCR, or `.sif` file transferred via `docker save`
- HuggingFace token available (for TimesFM/TiRex model downloads)
- HF model cache pre-downloaded on login node (compute nodes may lack internet)

## Smoke Test

```bash
# Quick structural check — all scripts exist, parse, and are executable
bash -n scripts/push_to_registry.sh && \
bash -n scripts/singularity_run.sh && \
bash -n scripts/nacad_job.slurm && \
bash -n scripts/nacad_job_3w.slurm && \
test -x scripts/push_to_registry.sh && \
test -x scripts/singularity_run.sh && \
echo "✓ Smoke test passed"
```

**Expected:** `✓ Smoke test passed` with exit code 0.

## Test Cases

### 1. All Scripts Pass Bash Syntax Validation

```bash
bash -n scripts/push_to_registry.sh
echo "push_to_registry: $?"
bash -n scripts/singularity_run.sh
echo "singularity_run: $?"
bash -n scripts/nacad_job.slurm
echo "nacad_job: $?"
bash -n scripts/nacad_job_3w.slurm
echo "nacad_job_3w: $?"
```

**Expected:** Each `bash -n` exits 0. No "syntax error" output. All four echo lines show exit code 0.

---

### 2. Shell Scripts Are Executable

```bash
test -x scripts/push_to_registry.sh && echo "push_to_registry: executable"
test -x scripts/singularity_run.sh && echo "singularity_run: executable"
```

**Expected:** Both lines print. Neither Slurm script needs to be executable (submitted via `sbatch`).

---

### 3. singularity_run.sh Mirrors docker_run.sh — All 5 Bind Mounts Present

```bash
grep -c '\-\-bind' scripts/singularity_run.sh
```

**Expected:** Output is `5` (or higher). The five mounts are:
1. `data/:/app/data:ro` — input data (read-only)
2. `results/:/app/results` — experiment outputs
3. `mlruns/:/app/mlruns` — MLflow tracking
4. `reports/:/app/reports` — generated reports
5. `~/.cache/huggingface:/app/.cache/huggingface` — HF model cache

```bash
grep '\-\-bind' scripts/singularity_run.sh
```

**Expected:** Each line contains a bind path that corresponds to one of the five volumes in `docker_run.sh`.

---

### 4. singularity_run.sh Handles HF_TOKEN Securely

```bash
grep 'SINGULARITYENV_HF_TOKEN\|APPTAINERENV_HF_TOKEN' scripts/singularity_run.sh
```

**Expected:** At least one line shows the env prefix pattern. HF_TOKEN should NOT appear as a bare variable in a `--env` flag.

```bash
# Confirm token is never echoed
grep -n 'echo.*HF_TOKEN\|print.*HF_TOKEN' scripts/singularity_run.sh
```

**Expected:** No output (token is never echoed in logs).

---

### 5. singularity_run.sh Has Operator Visibility Features

```bash
# ▸ echo before exec
grep -n '▸' scripts/singularity_run.sh
```

**Expected:** At least one line containing `▸` — the command echo before `exec`. Shows the full singularity command, SIF path, and bind mounts.

```bash
# Runtime detection message
grep -n 'apptainer\|singularity' scripts/singularity_run.sh | grep 'echo\|RUNTIME'
```

**Expected:** Lines showing that the script detects and prints which runtime it found.

---

### 6. singularity_run.sh Uses --no-home for venv Isolation

```bash
grep '\-\-no-home' scripts/singularity_run.sh
```

**Expected:** `--no-home` flag present. This prevents `~/.local/lib/python3.x` from shadowing `/opt/venv` packages inside the container.

---

### 7. singularity_run.sh Fails with Clear Error if SIF Not Found

```bash
# Simulate missing SIF image
SIF_IMAGE=/nonexistent/path.sif bash scripts/singularity_run.sh echo test 2>&1 || true
```

**Expected:** Error message containing the SIF path that was checked, a suggestion to pull the image, and a non-zero exit code. Script does NOT proceed to exec.

---

### 8. push_to_registry.sh Fails with Clear Error if GITHUB_USER Unset

```bash
unset GITHUB_USER
bash scripts/push_to_registry.sh 2>&1 || true
```

**Expected:** Error message containing "GITHUB_USER is not set" and example of how to set it. Non-zero exit code. No docker commands run.

---

### 9. push_to_registry.sh Contains Air-Gapped Fallback Documentation

```bash
grep -A5 'docker save\|air-gapped' scripts/push_to_registry.sh
```

**Expected:** Lines showing the `docker save | gzip` command and `scp` transfer pattern. The fallback may be in a comment block.

---

### 10. Slurm Scripts Reference singularity_run.sh

```bash
grep 'singularity_run.sh' scripts/nacad_job.slurm
grep 'singularity_run.sh' scripts/nacad_job_3w.slurm
```

**Expected:** Each script has at least one line calling `singularity_run.sh` (via `bash`). The scripts compose the runner; they don't call `singularity exec` directly.

---

### 11. Slurm Scripts Have Correct GPU Resource Requests

```bash
grep '#SBATCH.*gres=gpu' scripts/nacad_job.slurm
grep '#SBATCH.*gres=gpu' scripts/nacad_job_3w.slurm
grep '#SBATCH.*time' scripts/nacad_job.slurm
grep '#SBATCH.*time' scripts/nacad_job_3w.slurm
```

**Expected:**
- Both scripts have `--gres=gpu:1`
- `nacad_job.slurm` has `--time=04:00:00`
- `nacad_job_3w.slurm` has `--time=24:00:00`

---

### 12. Slurm Scripts Log to Per-Job Files

```bash
grep '#SBATCH.*output\|#SBATCH.*error' scripts/nacad_job.slurm
grep '#SBATCH.*output\|#SBATCH.*error' scripts/nacad_job_3w.slurm
```

**Expected:** Both scripts have `--output=logs/nacad_%j.out` and `--error=logs/nacad_%j.err` where `%j` is the Slurm job ID.

---

### 13. TiRex V100 Incompatibility Is Documented

```bash
grep -i 'tirex\|V100\|compute capability' scripts/nacad_job.slurm
grep -i 'tirex\|V100\|compute capability' scripts/nacad_job_3w.slurm
```

**Expected:** Both Slurm scripts contain inline documentation about TiRex requiring CUDA compute capability ≥ 8.0, and V100 having capability 7.0. Should include the workaround (exclude TiRex from `--models`).

---

### 14. HF Cache Pre-Download Guidance Documented

```bash
grep -A5 'HuggingFace\|huggingface_hub\|pre-download\|snapshot_download' scripts/nacad_job.slurm
```

**Expected:** Inline documentation showing how to pre-download models on the login node before submitting the job. Should include a Python one-liner using `huggingface_hub.snapshot_download`.

---

### 15. Failure Propagation — set -euo pipefail Present

```bash
grep 'set -euo pipefail' scripts/push_to_registry.sh
grep 'set -euo pipefail' scripts/singularity_run.sh
```

**Expected:** Both shell scripts have `set -euo pipefail`. This ensures early exit on unset variables (`-u`), pipe failures (`-p`), and command errors (`-e`).

Note: Slurm scripts have `set -euo pipefail` in the job body (not as `#SBATCH` directives).

---

### 16. [NACAD RUNTIME — Deferred Human UAT] End-to-End Slurm Job Execution

This test case requires NACAD access and cannot be verified locally.

**Preconditions:**
1. `offshore-dl_train.sif` exists at project root (pulled from GHCR or transferred via `docker save`)
2. HF model cache pre-downloaded on login node
3. `results/`, `mlruns/`, `reports/` directories exist in project root

**Steps:**
1. SSH to NACAD login node
2. `cd` to project root
3. Verify partition: `sinfo -s` — update `#SBATCH --partition=` if needed
4. Submit: `sbatch scripts/nacad_job.slurm`
5. Monitor: `squeue -u $USER`
6. After completion: `cat logs/nacad_<JOBID>.out | head -20`

**Expected:**
- Job reaches RUNNING state (not immediately FAILED)
- `.out` file opens with `nvidia-smi` GPU summary showing GPU name and memory
- `▸ Container runtime: apptainer` (or `singularity`) visible in `.out`
- `▸ Running: apptainer exec --nv --no-home ...` line visible in `.out`
- Python training output appears after mount setup
- At least one result JSON written to `results/`

---

## Edge Cases

### Missing SIF Image Path

If `SIF_IMAGE` is not set and `offshore-dl_train.sif` is not in the project root:

```bash
# From project root with no .sif file present
bash scripts/singularity_run.sh echo test 2>&1 || true
```

**Expected:** Error message with the default expected path and pull instructions. Exit code 1. No container started.

---

### Neither Apptainer nor Singularity Installed

```bash
# Simulate missing runtime (in a temp wrapper)
PATH="" bash scripts/singularity_run.sh echo test 2>&1 || true
```

**Expected:** Error message: "Neither 'apptainer' nor 'singularity' found in PATH" with installation link. Exit code 1.

---

### HF_TOKEN Not Set (graceful passthrough)

```bash
# Unset token — script should not fail just because token is absent
unset HF_TOKEN
# (Would exec into container if SIF existed — the --env prefix lines are conditional)
grep 'if.*HF_TOKEN' scripts/singularity_run.sh
```

**Expected:** `if [[ -n "${HF_TOKEN:-}" ]]` guard present — token passthrough is conditional, not a hard requirement. Script proceeds without it.

---

### Slurm Job with Wrong Partition

If `nacad_job.slurm` is submitted to a partition that doesn't exist:

**Expected (Slurm behavior):** `sbatch` returns an error immediately: "Partition `gpu` not found". Job never starts. Fix: update `#SBATCH --partition=` to the correct NACAD partition name.

---

## Failure Signals

- `bash -n` exits non-zero → syntax error in that script; check the error line number
- `grep -c '--bind' scripts/singularity_run.sh` returns < 5 → a mount was dropped; check which `docker_run.sh` volume is missing
- `grep 'gres=gpu'` finds nothing in a Slurm script → GPU resource not requested; job will run on CPU-only node
- No `logs/nacad_<JOBID>.out` after job completes → log directory didn't exist or path was wrong; check `mkdir -p logs` ran before the job body
- nvidia-smi in `.out` shows "No devices were found" → GPU passthrough failed; check `--nv` flag and module loads on NACAD
- Job fails immediately with "Partition not found" → update `#SBATCH --partition=` to NACAD's actual GPU partition name
- TiRex CUDA capability error in `.err` → use `--models lstm deeponet patchtst chronos timesfm` to exclude TiRex on V100 nodes

## Requirements Proved By This UAT

- **R013 (Dual-Compute Support)** — Locally: syntax validation proves structural correctness of Singularity scripts mirroring Docker patterns. On NACAD: test case 16 proves actual GPU training on HPC via Slurm.
- **R020 (Singularity Definition File)** — `singularity pull docker://` approach is fully specified; dedicated .def file not needed. Test cases 3–9 prove the runner's correctness.

## Not Proven By This UAT

- **Actual NACAD execution** — Test case 16 requires operator access to NACAD. Local UAT proves structural correctness but not runtime behavior.
- **HF model download on air-gapped nodes** — Requires NACAD internet policy verification; the pre-download guidance is documented but not tested locally.
- **TiRex exclusion on V100** — Cannot test GPU capability detection locally without a V100 node.
- **`dvc repro` inside Singularity** — End-to-end DVC pipeline inside the container on HPC is not covered here.

## Notes for Tester

**For local verification:** All test cases 1–15 can be run on any machine with bash. No Singularity or Docker required — these are pure syntax and structural checks.

**For NACAD (test case 16):**
- Start with a small test: `sbatch scripts/nacad_job.slurm` but first modify the command to `run_production_ganymede.py --device cuda --models lstm --horizons 7` for a fast smoke run
- `squeue -u $USER --start` shows estimated start time
- If the job is PENDING for >1 hour, check if the partition needs a different `#SBATCH --qos=` directive
- NACAD may require `module load singularity` or `module load apptainer` before the container runtime is available; add to the Slurm script's module section if needed

**Partition name is a known placeholder:** The most common reason for immediate job failure is wrong partition name. Always run `sinfo -s` first and update `nacad_job.slurm` and `nacad_job_3w.slurm` accordingly.
