# S04: Singularity & NACAD HPC Integration — Research

**Date:** 2026-03-16

## Summary

S04 is a well-understood integration slice with one non-trivial prerequisite: the `offshore-dl:train` Docker image (18.7 GB) exists only on the local build machine, and NACAD cannot pull from a registry that doesn't yet exist. The slice therefore has two mandatory steps before any Singularity work can proceed: (1) push the image to a public or authenticated registry (Docker Hub or GHCR), then (2) pull it on NACAD with `singularity pull docker://`. Singularity's `docker://` protocol translates Docker layers directly to a `.sif` archive; no separate `.def` file is needed unless the registry is inaccessible (in which case `singularity build` from `docker-archive://path.tar.gz` is the fallback).

The Slurm job script requires only standard `#SBATCH` directives and the same bind-mount pattern already used in `docker_run.sh` — just expressed as `--bind` flags. No code changes are needed in the Python package or experiment scripts; they already accept `--device cuda` and work inside containers.

Local Singularity/Apptainer is not installed (`neither singularity nor apptainer found` on the build machine), so the verification loop is: push → pull on NACAD → exec smoke test → submit job → verify result file appears. All verification happens remotely.

## Recommendation

**Registry push first, then pull.** Use GHCR (GitHub Container Registry) since it's free, requires only a GitHub PAT, and avoids Docker Hub rate limits on large pulls. The push step is a one-time cost; subsequent pulls on NACAD and any other HPC node become trivial. The `docker save` fallback (produce a `.tar.gz` and `scp` to NACAD) is documented as a plan-B for restricted network environments but should not be the primary path — it requires 18 GB of disk I/O twice and NACAD's `/scratch` quota may be tight.

The `.def` file (R020) is explicitly deferred and unnecessary: `singularity pull docker://` covers the use case cleanly, and building from a `.def` on NACAD would require internet access there anyway.

## Implementation Landscape

### Key Files

- `docker/Dockerfile` — existing, no changes needed; the image that produces the `.sif` is already built
- `scripts/docker_run.sh` — the template to mirror for `singularity_run.sh`; volume mount mapping is 1:1 with Singularity `--bind`
- `configs/base.yaml` — has `device: "cuda"` as default; no changes needed for HPC runs
- `scripts/run_production_ganymede.py` — the script to run on HPC for the "at least one model trains" criterion
- `scripts/run_production_3w.py` — same; full 3W training can run on HPC

### Files to Create

| File | Purpose |
|------|---------|
| `scripts/push_to_registry.sh` | Tags and pushes `offshore-dl:train` to GHCR; documents the one-time registry setup |
| `scripts/singularity_run.sh` | Wraps `singularity exec --nv` with bind mounts matching `docker_run.sh`; accepts same command args |
| `scripts/nacad_job.slurm` | Slurm batch script with `#SBATCH` directives for NACAD GPU queue; runs one Ganymede production sweep as the verification job |
| `scripts/nacad_job_3w.slurm` | Slurm batch script for full 3W training (longer walltime budget) |

### Singularity Bind Mount Translation

`docker_run.sh` mounts:
```
-v "${PROJECT_ROOT}/data:/app/data:ro"
-v "${PROJECT_ROOT}/results:/app/results"
-v "${PROJECT_ROOT}/mlruns:/app/mlruns"
-v "${PROJECT_ROOT}/reports:/app/reports"
-v "${HF_CACHE_DIR}:/app/.cache/huggingface"
```

Singularity equivalent:
```
--bind "${PROJECT_ROOT}/data:/app/data:ro"
--bind "${PROJECT_ROOT}/results:/app/results"
--bind "${PROJECT_ROOT}/mlruns:/app/mlruns"
--bind "${PROJECT_ROOT}/reports:/app/reports"
--bind "${HF_CACHE_DIR}:/app/.cache/huggingface"
```

The `--nv` flag (GPU passthrough) is the Singularity equivalent of `--gpus all`. Apptainer uses the same flag.

### Image Transfer Strategy

**Primary (preferred):** Push to GHCR
```bash
# Tag for GHCR
docker tag offshore-dl:train ghcr.io/<github-username>/offshore-dl:train

# Push (requires: docker login ghcr.io -u <username> -p <PAT>)
docker push ghcr.io/<github-username>/offshore-dl:train
```

Then on NACAD:
```bash
singularity pull offshore-dl_train.sif docker://ghcr.io/<github-username>/offshore-dl:train
```

**Fallback (no registry access):**
```bash
# On local machine
docker save offshore-dl:train | gzip > offshore-dl_train.tar.gz  # ~7-9 GB compressed
scp offshore-dl_train.tar.gz nacad:/scratch/$USER/

# On NACAD
singularity build offshore-dl_train.sif docker-archive:///scratch/$USER/offshore-dl_train.tar.gz
```

### Slurm Script Structure

The `nacad_job.slurm` should:
- Target the GPU partition (NACAD typically has `gpu` or `nvidia` queue)
- Request 1 GPU node, 1 GPU, appropriate CPU/RAM (recommend: `--gres=gpu:1`, `--mem=40G`, `--cpus-per-task=8`)
- Set walltime: 4h for Ganymede sweep (all models, 1 horizon, smoke), 24h for full production sweep
- `cd` to `$PROJECT_ROOT` and invoke `scripts/singularity_run.sh` with the experiment command
- Redirect stdout/stderr to `logs/nacad_%j.out`

NACAD-specific `#SBATCH` directives (common COPPE HPC patterns):
```bash
#SBATCH --partition=gpu          # or nvidia — confirm with NACAD docs
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --job-name=offshore-dl
#SBATCH --output=logs/nacad_%j.out
#SBATCH --error=logs/nacad_%j.err
```

### Build Order

1. **Write `scripts/push_to_registry.sh`** (unblocks everything — image must be reachable by NACAD)
2. **Write `scripts/singularity_run.sh`** (can be done in parallel; can be tested mentally against docker_run.sh template)
3. **Write `scripts/nacad_job.slurm`** and `scripts/nacad_job_3w.slurm`
4. **Verification loop on NACAD** — push → pull → smoke test → submit → check result file

### Verification Approach

```bash
# Step 1: Registry push (local machine)
bash scripts/push_to_registry.sh

# Step 2: Pull on NACAD (SSH to NACAD)
singularity pull offshore-dl_train.sif docker://ghcr.io/<username>/offshore-dl:train

# Step 3: Smoke test GPU access
singularity exec --nv offshore-dl_train.sif python -c "import torch; print('CUDA:', torch.cuda.is_available()); import offshore_dl; print('Package: OK')"
# Expected: CUDA: True, Package: OK

# Step 4: Submit verification job
sbatch scripts/nacad_job.slurm

# Step 5: Confirm result file exists after job completes
ls $PROJECT_ROOT/results/lstm/ganymede_h7_multi_well.json   # or equivalent production output
```

## Constraints

- **No local Singularity** — all Singularity testing must happen on NACAD; scripts must be written correctly the first time or iterated via SSH
- **18.7 GB Docker image** — compressed `.tar.gz` export is ~7-9 GB; NACAD `/scratch` quota must accommodate both the tarball and the `.sif` (~14-16 GB)
- **NACAD V100 GPU** — compute capability 7.0; TiRex requires ≥8.0 (A100). TiRex jobs will fail on V100 nodes — the Slurm script should note this and optionally target A100 partition if available, or skip TiRex in the HPC sweep
- **HF model cache** — TimesFM and Chronos download ~2-4 GB of weights on first run; NACAD compute nodes may not have internet access. Pre-download to `/scratch/$USER/.cache/huggingface` on a login node before submitting the batch job
- **Singularity vs Apptainer** — NACAD may use either; Apptainer is the successor. Commands are identical; the scripts should try `apptainer` first with `singularity` as alias fallback, or use whichever is available
- **HF_TOKEN** — required for gated TimesFM download; must be set as `SINGULARITYENV_HF_TOKEN` in the shell or `--env` flag in Singularity (not `-e` as in Docker)

## Common Pitfalls

- **`SINGULARITYENV_` prefix** — Singularity env var passthrough uses `SINGULARITYENV_<VAR>` prefix on the host (e.g., `export SINGULARITYENV_HF_TOKEN=$HF_TOKEN` then `singularity exec`), not `-e HF_TOKEN=...`; Apptainer uses `APPTAINERENV_<VAR>`. The `singularity_run.sh` wrapper must handle this.
- **Read-only container FS** — Singularity containers are read-only by default; `--bind` is essential for any write paths. The `/app/results`, `/app/mlruns`, `/app/reports` binds are required or the experiment will fail writing result JSONs.
- **venv activation not needed** — `/opt/venv/bin` is in `PATH` inside the image; `singularity exec` preserves the image's `ENV` settings, so `python` and `pip` resolve correctly without explicit activation.
- **`$HOME` passthrough** — Singularity automatically mounts `$HOME` into the container; if `~/.local` contains a different Python install, it could shadow the venv. Use `--no-home` or confirm `which python` inside the container resolves to `/opt/venv/bin/python`.
- **`/tmp` bind** — Singularity uses a per-job `tmpfs`; some Python libraries need `/tmp` writable. This is default behavior but worth confirming for the NACAD configuration.

## Open Risks

- **NACAD partition name unknown** — the Slurm script uses `--partition=gpu` as a placeholder; the actual queue name must be confirmed with NACAD documentation or `sinfo` on a login node
- **NACAD internet access on compute nodes** — if HPC compute nodes are firewalled, HF model downloads will fail silently; the HF cache must be pre-populated on a login node with internet access
- **`.sif` storage quota** — 14-16 GB `.sif` file on NACAD scratch may hit user quota; confirm with `quota` command on NACAD before pulling
- **CUDA driver on NACAD** — image requires driver ≥525.60.13 (CUDA 12.4.1); if NACAD V100 nodes run an older driver, the image may load but CUDA ops fail; a fallback `Dockerfile.cuda11` targeting CUDA 11.8 may be needed
