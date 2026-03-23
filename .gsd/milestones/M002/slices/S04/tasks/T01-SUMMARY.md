---
id: T01
parent: S04
milestone: M002
provides:
  - Singularity runner mirroring docker_run.sh with all 5 bind mounts, GPU passthrough, and HF_TOKEN handling
  - GHCR push script with air-gapped fallback documentation
  - Slurm batch scripts for Ganymede (4h) and 3W (24h) production runs on NACAD
key_files:
  - scripts/push_to_registry.sh
  - scripts/singularity_run.sh
  - scripts/nacad_job.slurm
  - scripts/nacad_job_3w.slurm
key_decisions:
  - Apptainer detected before Singularity (Apptainer is the community successor)
  - SINGULARITYENV_/APPTAINERENV_ prefix used for HF_TOKEN passthrough (avoids --env flag which varies across versions)
  - --no-home flag prevents ~/.local Python packages from shadowing /opt/venv in the container
patterns_established:
  - singularity_run.sh as the Singularity equivalent of docker_run.sh — same interface, same mount semantics
  - Slurm scripts compose singularity_run.sh + production Python scripts (not raw singularity exec)
observability_surfaces:
  - logs/nacad_%j.out and logs/nacad_%j.err for per-job stdout/stderr
  - nvidia-smi GPU summary printed at job start in .out logs
  - singularity_run.sh echoes full command with ▸ prefix for operator visibility
  - Runtime detection printed (apptainer vs singularity)
duration: 15m
verification_result: passed
completed_at: 2026-03-16
blocker_discovered: false
---

# T01: Write Singularity runner, registry push, and NACAD Slurm scripts

**Created 4 scripts bridging Docker pipeline to NACAD Singularity/Slurm HPC: registry push, Singularity runner, and 2 Slurm batch jobs.**

## What Happened

Wrote all 4 scripts following docker_run.sh as the authoritative template:

1. **`push_to_registry.sh`** — Tags and pushes `offshore-dl:train` to GHCR. Requires `GITHUB_USER` env var. Documents one-time `docker login` prerequisite and includes commented air-gapped fallback via `docker save` + `scp` + `singularity build`.

2. **`singularity_run.sh`** — Direct Singularity/Apptainer equivalent of docker_run.sh. Auto-detects `apptainer` vs `singularity` binary. Translates all 5 volume mounts to `--bind` flags (data:ro, results, mlruns, reports, HF cache). Uses `--nv` for GPU, `--no-home` to prevent venv shadowing, and passes HF_TOKEN via runtime-appropriate env prefix (`SINGULARITYENV_` or `APPTAINERENV_`). Accepts arbitrary `$@` command passthrough.

3. **`nacad_job.slurm`** — Slurm batch for Ganymede sweep: 1 GPU, 8 CPUs, 40G RAM, 4h wall time. Documents TiRex V100 incompatibility (compute capability 7.0 < 8.0 required), HF cache pre-download steps, and partition name customization. Prints GPU info at job start.

4. **`nacad_job_3w.slurm`** — Same structure for 3W full dataset: 24h wall time, documents 208k+ window training considerations and batch size tuning.

## Verification

All checks passed:

```
bash -n scripts/push_to_registry.sh          ✓
bash -n scripts/singularity_run.sh           ✓
bash -n scripts/nacad_job.slurm              ✓
bash -n scripts/nacad_job_3w.slurm           ✓
test -x scripts/push_to_registry.sh          ✓
test -x scripts/singularity_run.sh           ✓
grep -c '--bind' singularity_run.sh → 5      ✓
singularity_run.sh referenced in both .slurm ✓
gres=gpu in both .slurm                      ✓
TiRex/V100 documented in nacad_job.slurm     ✓
▸ echo in singularity_run.sh                 ✓
set -euo pipefail in shell scripts           ✓
```

**Slice-level verification status (T01 is the only task in S04 — all must pass):**
- ✅ All 4 scripts parse without syntax errors
- ✅ Shell scripts are executable
- ✅ singularity_run.sh has ≥5 --bind flags
- ✅ Slurm scripts reference singularity_run.sh
- ✅ Slurm scripts have gres=gpu
- ✅ TiRex/V100 warning documented
- ✅ ▸ echo for operator visibility
- ✅ set -euo pipefail for failure propagation

## Diagnostics

- **Job logs:** After Slurm submission, check `logs/nacad_<JOBID>.out` and `.err`
- **GPU verify:** First lines of `.out` will show `nvidia-smi` GPU name + memory
- **Runtime issues:** `singularity_run.sh` prints which runtime it found; error message if neither is available
- **Token issues:** HF_TOKEN is never echoed; verify passthrough by checking model downloads succeed inside the container

## Deviations

None.

## Known Issues

- Scripts are locally syntax-validated only; full runtime validation requires NACAD access (documented in slice plan as requiring operator UAT)
- Slurm partition name `gpu` is a placeholder — operator must verify with `sinfo` on NACAD

## Files Created/Modified

- `scripts/push_to_registry.sh` — GHCR push script with air-gapped fallback (new)
- `scripts/singularity_run.sh` — Singularity/Apptainer wrapper mirroring docker_run.sh (new)
- `scripts/nacad_job.slurm` — Slurm batch for Ganymede production sweep, 4h (new)
- `scripts/nacad_job_3w.slurm` — Slurm batch for 3W production training, 24h (new)
- `.gsd/milestones/M002/slices/S04/S04-PLAN.md` — Added Observability/Diagnostics section and diagnostic verification steps
- `.gsd/milestones/M002/slices/S04/tasks/T01-PLAN.md` — Added Observability Impact section
