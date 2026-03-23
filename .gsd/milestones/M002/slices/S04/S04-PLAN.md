# S04: Singularity & NACAD HPC Integration

**Goal:** The Docker image is pullable via `singularity pull docker://` and a complete set of HPC job scripts exists for running production experiments on NACAD.

**Demo:** `bash -n scripts/singularity_run.sh && bash -n scripts/nacad_job.slurm` passes; scripts mirror docker_run.sh mount patterns; an operator can push the image, pull it on NACAD, and submit a Slurm job using the provided scripts.

## Must-Haves

- `scripts/push_to_registry.sh` — tags and pushes `offshore-dl:train` to GHCR (with `docker save` fallback for air-gapped HPC)
- `scripts/singularity_run.sh` — wraps `singularity exec --nv` with identical bind mounts to `docker_run.sh`, handles `SINGULARITYENV_`/`APPTAINERENV_` env var prefixes, detects `apptainer` vs `singularity`
- `scripts/nacad_job.slurm` — Slurm batch script for Ganymede production sweep (4h walltime, 1 GPU, 40G RAM)
- `scripts/nacad_job_3w.slurm` — Slurm batch script for full 3W training (24h walltime)
- All scripts pass `bash -n` syntax validation
- TiRex V100 incompatibility documented in Slurm scripts (compute capability 7.0 < required 8.0)
- HF model cache pre-download guidance documented (compute nodes may lack internet)

## Proof Level

- This slice proves: operational
- Real runtime required: yes (on NACAD — not available locally; scripts are verified locally for syntax only)
- Human/UAT required: yes (operator must execute on NACAD to complete full verification)

## Verification

Scripts are write-once-run-remotely, so local verification is syntax + structural correctness:

```bash
# All scripts parse without syntax errors
bash -n scripts/push_to_registry.sh
bash -n scripts/singularity_run.sh
bash -n scripts/nacad_job.slurm
bash -n scripts/nacad_job_3w.slurm

# All shell scripts are executable
test -x scripts/push_to_registry.sh
test -x scripts/singularity_run.sh

# singularity_run.sh mirrors all 5 docker_run.sh volume mounts as --bind
grep -c '\-\-bind' scripts/singularity_run.sh  # expect ≥5

# Slurm scripts reference singularity_run.sh
grep -q 'singularity_run.sh' scripts/nacad_job.slurm
grep -q 'singularity_run.sh' scripts/nacad_job_3w.slurm

# NACAD Slurm scripts have GPU resource requests
grep -q 'gres=gpu' scripts/nacad_job.slurm
grep -q 'gres=gpu' scripts/nacad_job_3w.slurm

# TiRex V100 warning documented
grep -qi 'tirex\|V100\|compute capability' scripts/nacad_job.slurm

# Diagnostic: singularity_run.sh echoes command before exec (operator visibility)
grep -q '▸' scripts/singularity_run.sh

# Failure path: set -euo pipefail in shell scripts ensures early exit
grep -q 'set -euo pipefail' scripts/singularity_run.sh
grep -q 'set -euo pipefail' scripts/push_to_registry.sh
```

## Observability / Diagnostics

- **Slurm job logs:** `logs/nacad_%j.out` and `logs/nacad_%j.err` capture all stdout/stderr per job; `%j` is replaced by the Slurm job ID
- **GPU status on job start:** Slurm scripts print `nvidia-smi` GPU summary at launch — visible in the `.out` log
- **Singularity runner echo:** `singularity_run.sh` echoes the full exec command with `▸` prefix before running — operator can confirm mount paths and flags
- **Runtime detection:** `singularity_run.sh` prints whether it found `apptainer` or `singularity` — diagnoses missing runtime before job fails
- **Failure visibility:** Slurm `--error` directive separates stderr into dedicated `.err` files; `set -euo pipefail` in shell scripts ensures early exit on errors with non-zero exit codes propagated
- **Redaction:** `HF_TOKEN` is passed via `SINGULARITYENV_`/`APPTAINERENV_` prefix mechanism (never echoed in logs); `push_to_registry.sh` documents `--password-stdin` usage (no token in command line)

## Integration Closure

- Upstream surfaces consumed: `docker/Dockerfile` (image tag `offshore-dl:train`), `scripts/docker_run.sh` (mount pattern template), `scripts/run_production_ganymede.py` and `scripts/run_production_3w.py` (commands invoked by Slurm jobs)
- New wiring introduced in this slice: `singularity_run.sh` as the Singularity equivalent of `docker_run.sh`; Slurm scripts compose `singularity_run.sh` + production Python scripts
- What remains before the milestone is truly usable end-to-end: S05 (publication output refresh) is the only remaining slice; NACAD execution is manual operator work

## Tasks

- [x] **T01: Write Singularity runner, registry push, and NACAD Slurm scripts** `est:45m`
  - Why: This is the entire slice — 4 shell/Slurm scripts that enable HPC execution. All follow the established `docker_run.sh` pattern with Singularity-specific translations (--bind instead of -v, --nv instead of --gpus all, SINGULARITYENV_ prefix for env vars). No Python code changes needed.
  - Files: `scripts/push_to_registry.sh`, `scripts/singularity_run.sh`, `scripts/nacad_job.slurm`, `scripts/nacad_job_3w.slurm`
  - Do:
    1. Write `push_to_registry.sh`: tag image for GHCR, `docker push`, include `docker save | gzip` fallback section for air-gapped transfer, document one-time `docker login ghcr.io` step
    2. Write `singularity_run.sh`: detect apptainer vs singularity binary, translate all 5 docker_run.sh volume mounts to `--bind` flags, handle `SINGULARITYENV_HF_TOKEN` / `APPTAINERENV_HF_TOKEN` env var passthrough, use `--nv` for GPU, pass `--no-home` to avoid `~/.local` Python shadowing, accept arbitrary command args like docker_run.sh does
    3. Write `nacad_job.slurm`: `#SBATCH` directives (--partition=gpu, --gres=gpu:1, --mem=40G, --cpus-per-task=8, --time=04:00:00), module loads if needed, call singularity_run.sh with `run_production_ganymede.py`, redirect logs to `logs/nacad_%j.{out,err}`, document TiRex V100 incompatibility and HF cache pre-download requirement
    4. Write `nacad_job_3w.slurm`: same structure, --time=24:00:00, call `run_production_3w.py`
    5. `chmod +x` shell scripts, run `bash -n` on all 4 files
  - Verify: `bash -n scripts/push_to_registry.sh && bash -n scripts/singularity_run.sh && bash -n scripts/nacad_job.slurm && bash -n scripts/nacad_job_3w.slurm` exits 0; `grep -c '\-\-bind' scripts/singularity_run.sh` returns ≥5
  - Done when: All 4 scripts exist, pass syntax validation, singularity_run.sh mirrors docker_run.sh mounts, Slurm scripts have correct SBATCH directives and invoke singularity_run.sh

## Files Likely Touched

- `scripts/push_to_registry.sh` (new)
- `scripts/singularity_run.sh` (new)
- `scripts/nacad_job.slurm` (new)
- `scripts/nacad_job_3w.slurm` (new)
