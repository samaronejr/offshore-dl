---
estimated_steps: 5
estimated_files: 4
---

# T01: Write Singularity runner, registry push, and NACAD Slurm scripts

**Slice:** S04 — Singularity & NACAD HPC Integration
**Milestone:** M002

## Description

Create 4 scripts that bridge the existing Docker-based pipeline to NACAD's Singularity/Slurm HPC environment. No Python code changes — the existing `docker_run.sh` pattern, production scripts (`run_production_ganymede.py`, `run_production_3w.py`), and container image (`offshore-dl:train`, 18.7 GB, CUDA 12.4.1, Python 3.11 venv at `/opt/venv`) all remain unchanged. This task translates Docker conventions to Singularity/Slurm conventions.

## Steps

1. **Write `scripts/push_to_registry.sh`**
   - Set variables: `GHCR_REPO` (default `ghcr.io/${GITHUB_USER}/offshore-dl`), `IMAGE_TAG` (default `train`)
   - Tag local image: `docker tag offshore-dl:train ${GHCR_REPO}:${IMAGE_TAG}`
   - Push: `docker push ${GHCR_REPO}:${IMAGE_TAG}`
   - Add commented-out fallback section for air-gapped transfer:
     ```bash
     # Fallback: docker save offshore-dl:train | gzip > offshore-dl_train.tar.gz
     # scp offshore-dl_train.tar.gz nacad:/scratch/$USER/
     # On NACAD: singularity build offshore-dl_train.sif docker-archive:///scratch/$USER/offshore-dl_train.tar.gz
     ```
   - Add header comment documenting one-time `docker login ghcr.io -u USERNAME --password-stdin <<< $GITHUB_PAT` prerequisite
   - `chmod +x`

2. **Write `scripts/singularity_run.sh`**
   - Auto-detect container runtime: try `apptainer` first, fall back to `singularity`, error if neither found
   - Set `PROJECT_ROOT` same way as docker_run.sh: `$(cd "$(dirname "$0")/.." && pwd)`
   - Set `SIF_PATH` (default `${PROJECT_ROOT}/offshore-dl_train.sif`; overridable via `$SIF_IMAGE`)
   - Translate all 5 docker_run.sh volume mounts to `--bind` flags:
     - `"${PROJECT_ROOT}/data:/app/data:ro"`
     - `"${PROJECT_ROOT}/results:/app/results"`
     - `"${PROJECT_ROOT}/mlruns:/app/mlruns"`
     - `"${PROJECT_ROOT}/reports:/app/reports"`
     - `"${HF_CACHE_DIR:-${HOME}/.cache/huggingface}:/app/.cache/huggingface"`
   - GPU passthrough: `--nv` flag
   - Env var passthrough: detect runtime name and export `SINGULARITYENV_HF_TOKEN` or `APPTAINERENV_HF_TOKEN` from host `$HF_TOKEN` if set
   - Add `--no-home` to prevent `~/.local` Python shadowing the venv
   - Pass all remaining `"$@"` as the command (same pattern as docker_run.sh)
   - Echo the command being run (same `▸` prefix style as docker_run.sh)
   - `chmod +x`

3. **Write `scripts/nacad_job.slurm`**
   - SBATCH directives:
     ```
     #SBATCH --job-name=offshore-ganymede
     #SBATCH --partition=gpu
     #SBATCH --nodes=1
     #SBATCH --ntasks-per-node=1
     #SBATCH --gres=gpu:1
     #SBATCH --cpus-per-task=8
     #SBATCH --mem=40G
     #SBATCH --time=04:00:00
     #SBATCH --output=logs/nacad_%j.out
     #SBATCH --error=logs/nacad_%j.err
     ```
   - `mkdir -p logs` before anything else
   - Set `PROJECT_ROOT` to `$SLURM_SUBMIT_DIR` (standard Slurm practice — job submitted from project root)
   - Comment block documenting:
     - NACAD partition name may differ — check with `sinfo`
     - TiRex requires compute capability ≥8.0; V100 is 7.0 — TiRex will fail on V100 nodes; use A100 partition if available or pass `--models lstm deeponet patchtst chronos timesfm` to exclude TiRex
     - HF model cache must be pre-populated on login node: `singularity exec --nv $SIF python -c "from huggingface_hub import snapshot_download; snapshot_download('google/timesfm-1.0-200m-pytorch')"` (compute nodes may lack internet)
   - Call: `bash "${PROJECT_ROOT}/scripts/singularity_run.sh" python scripts/run_production_ganymede.py --device cuda`
   - Print job summary (start time, hostname, GPU info via `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`)

4. **Write `scripts/nacad_job_3w.slurm`**
   - Same structure as `nacad_job.slurm` but:
     - `--job-name=offshore-3w`
     - `--time=24:00:00` (3W full dataset takes longer)
     - Calls `run_production_3w.py --device cuda` instead
     - Comment that 3W training on full dataset (208k+ windows) may need batch size tuning

5. **Syntax-validate all 4 scripts**
   - Run `bash -n` on each file — must exit 0
   - Verify `grep -c '\-\-bind' scripts/singularity_run.sh` returns ≥5
   - Verify Slurm scripts reference `singularity_run.sh`
   - Verify `--gres=gpu` present in both Slurm scripts

## Must-Haves

- [ ] `push_to_registry.sh` tags and pushes to GHCR with `docker save` fallback documented
- [ ] `singularity_run.sh` translates all 5 docker_run.sh mounts to `--bind`, uses `--nv` for GPU, detects apptainer vs singularity, passes `--no-home`, handles HF_TOKEN via runtime-appropriate env prefix
- [ ] `nacad_job.slurm` has correct SBATCH directives (GPU, 4h, 40G), invokes singularity_run.sh with run_production_ganymede.py
- [ ] `nacad_job_3w.slurm` has correct SBATCH directives (GPU, 24h, 40G), invokes singularity_run.sh with run_production_3w.py
- [ ] All 4 files pass `bash -n` syntax validation
- [ ] TiRex V100 incompatibility documented in Slurm scripts

## Verification

- `bash -n scripts/push_to_registry.sh && bash -n scripts/singularity_run.sh && bash -n scripts/nacad_job.slurm && bash -n scripts/nacad_job_3w.slurm` — all exit 0
- `test -x scripts/push_to_registry.sh && test -x scripts/singularity_run.sh` — shell scripts are executable
- `grep -c '\-\-bind' scripts/singularity_run.sh` returns ≥5
- `grep -q 'singularity_run.sh' scripts/nacad_job.slurm && grep -q 'singularity_run.sh' scripts/nacad_job_3w.slurm`
- `grep -q 'gres=gpu' scripts/nacad_job.slurm && grep -q 'gres=gpu' scripts/nacad_job_3w.slurm`
- `grep -qi 'V100\|compute capability\|tirex' scripts/nacad_job.slurm`

## Inputs

- `scripts/docker_run.sh` — the template to mirror; all 5 volume mount paths, the `--gpus all` → `--nv` translation, the HF_TOKEN passthrough pattern, the `PROJECT_ROOT` derivation, the `"$@"` command passthrough
- `scripts/run_production_ganymede.py` — the Python script invoked by `nacad_job.slurm`; accepts `--device cuda`, `--models`, `--dry-run` args
- `scripts/run_production_3w.py` — the Python script invoked by `nacad_job_3w.slurm`; accepts `--device cuda`, `--max-epochs` args
- Docker image tag is `offshore-dl:train` (18.7 GB, CUDA 12.4.1, Python 3.11 venv at `/opt/venv/bin`)
- S01 Forward Intelligence: Python venv at `/opt/venv`, `PATH="/opt/venv/bin:$PATH"` set in image, data mount is read-only

## Observability Impact

- **New log surfaces:** Slurm `logs/nacad_%j.out` and `logs/nacad_%j.err` files capture per-job stdout/stderr with job ID in filename
- **Runtime echo:** `singularity_run.sh` prints the full command with `▸` prefix and reports which runtime binary was detected — diagnosable without re-running
- **GPU summary at launch:** Slurm scripts print `nvidia-smi` query at job start — GPU name and memory visible in `.out` log
- **Failure state:** `set -euo pipefail` ensures non-zero exit propagation; Slurm captures exit code in accounting (`sacct -j <jobid>`)
- **Token safety:** HF_TOKEN passed via `SINGULARITYENV_`/`APPTAINERENV_` prefix — never echoed in command output

## Expected Output

- `scripts/push_to_registry.sh` — executable shell script for GHCR image push with air-gapped fallback
- `scripts/singularity_run.sh` — executable Singularity wrapper mirroring docker_run.sh's interface
- `scripts/nacad_job.slurm` — Slurm batch script for Ganymede production sweep (4h)
- `scripts/nacad_job_3w.slurm` — Slurm batch script for 3W production training (24h)
