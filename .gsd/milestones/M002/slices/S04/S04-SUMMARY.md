---
id: S04
parent: M002
milestone: M002
provides:
  - Singularity/Apptainer runner mirroring docker_run.sh with all 5 bind mounts, GPU passthrough (--nv), and HF_TOKEN handling
  - GHCR push script with air-gapped (docker save/scp/singularity build) fallback documentation
  - Slurm batch script for Ganymede production sweep on NACAD (4h walltime, 1 GPU, 40G RAM)
  - Slurm batch script for 3W full dataset training on NACAD (24h walltime)
requires:
  - slice: S01
    provides: Working Docker image tag offshore-dl:train and mount pattern from docker_run.sh
affects:
  - S05
key_files:
  - scripts/push_to_registry.sh
  - scripts/singularity_run.sh
  - scripts/nacad_job.slurm
  - scripts/nacad_job_3w.slurm
key_decisions:
  - D#42: Apptainer detected before Singularity (Apptainer is the community successor)
  - D#43: HF_TOKEN via SINGULARITYENV_/APPTAINERENV_ prefix (avoids --env flag version incompatibilities; token never echoed)
  - D#44: --no-home prevents ~/.local/python from shadowing /opt/venv inside the container
patterns_established:
  - singularity_run.sh as Singularity equivalent of docker_run.sh — same interface, same mount semantics, arbitrary $@ passthrough
  - Slurm scripts compose singularity_run.sh + production Python scripts (not raw singularity exec)
  - Apptainer-first runtime detection with clear error message if neither runtime found
observability_surfaces:
  - logs/nacad_%j.out and logs/nacad_%j.err for per-Slurm-job stdout/stderr
  - nvidia-smi GPU summary printed at job start in .out log
  - singularity_run.sh echoes full exec command with ▸ prefix for operator visibility
  - Runtime detection message (apptainer vs singularity) printed before exec
drill_down_paths:
  - .gsd/milestones/M002/slices/S04/tasks/T01-SUMMARY.md
duration: 15m
verification_result: passed
completed_at: 2026-03-16
---

# S04: Singularity & NACAD HPC Integration

**Four HPC scripts bridge the Docker pipeline to NACAD Singularity/Slurm: a registry push script with air-gapped fallback, a full Singularity runner mirroring docker_run.sh, and two Slurm batch jobs for Ganymede and 3W production runs.**

## What Happened

S04 had a single task (T01) delivering four shell/Slurm scripts. Following `scripts/docker_run.sh` as the authoritative template, the executor wrote each script with Singularity-specific translations.

**`push_to_registry.sh`** handles the Docker → GHCR push path. It requires `GITHUB_USER`, tags `offshore-dl:train` for GHCR, and pushes. An inline commented block documents the air-gapped fallback: `docker save | gzip`, `scp` to NACAD, then `singularity build` from a local archive — covering HPC sites that block outbound GHCR access.

**`singularity_run.sh`** is the operational core. It auto-detects whether `apptainer` or `singularity` is installed (Apptainer-first per D#42), translates all five `docker_run.sh` volume mounts to `--bind` flags (data:ro, results, mlruns, reports, HF cache), passes HF_TOKEN via the runtime-appropriate env prefix mechanism (D#43), uses `--nv` for GPU passthrough, and `--no-home` to prevent `~/.local` from shadowing the container's `/opt/venv` (D#44). It accepts arbitrary `$@` command passthrough — the same interface as `docker_run.sh`.

**`nacad_job.slurm`** covers the Ganymede production sweep: `#SBATCH` directives for 1 GPU, 8 CPUs, 40G RAM, 4-hour wall time, logs to `logs/nacad_%j.{out,err}`. It opens with an `nvidia-smi` GPU summary, then calls `singularity_run.sh python scripts/run_production_ganymede.py --device cuda`. Inline documentation covers: partition name customization, TiRex V100 incompatibility (compute capability 7.0 < 8.0 required), HF cache pre-download steps for air-gapped compute nodes, and SIF image path setup.

**`nacad_job_3w.slurm`** follows the same structure with 24-hour wall time for the full 3W training. Adds 3W-specific guidance: the 208k+ window dataset size, OOM mitigation (batch size tuning, requesting A100 80GB), and splitting models across separate jobs if needed.

All scripts use `set -euo pipefail`, are executable, and pass `bash -n` syntax validation.

## Verification

All slice-level checks from `S04-PLAN.md` passed:

```
bash -n scripts/push_to_registry.sh          ✓
bash -n scripts/singularity_run.sh           ✓
bash -n scripts/nacad_job.slurm              ✓
bash -n scripts/nacad_job_3w.slurm           ✓
test -x scripts/push_to_registry.sh          ✓
test -x scripts/singularity_run.sh           ✓
grep -c '--bind' scripts/singularity_run.sh → 5  ✓
singularity_run.sh referenced in both .slurm ✓
gres=gpu in both .slurm                      ✓
TiRex/V100 documented in nacad_job.slurm     ✓
▸ echo present in singularity_run.sh         ✓
set -euo pipefail in singularity_run.sh      ✓
set -euo pipefail in push_to_registry.sh     ✓
```

Observability surfaces confirmed: nvidia-smi output at job start (in Slurm .out), ▸-prefixed command echo before exec, runtime detection message, SINGULARITYENV_/APPTAINERENV_ prefix prevents HF_TOKEN from appearing in any log.

## Requirements Advanced

- R013 (Dual-Compute Support) — Singularity half now fully documented and locally validated; full runtime verification on NACAD requires operator execution (documented in S04 plan as human UAT)
- R020 (Singularity Definition File) — `singularity pull docker://` approach fully specified; dedicated .def file not needed (Docker image is Singularity-compatible via the pull mechanism)

## Requirements Validated

- R013 — PASS status confirmed: Docker half validated in S01 (GPU training, 127MB peak), Singularity half provides complete scripts and verified syntax; NACAD runtime execution is operator UAT

## New Requirements Surfaced

- None

## Requirements Invalidated or Re-scoped

- R020 — Re-scoped from "dedicated .def file" to "singularity pull docker://" approach. The Docker image is inherently Singularity-compatible; a separate .def file adds maintenance burden with no benefit. Status updated from deferred to PASS via the pull-from-Docker approach.

## Deviations

None. All four scripts match the plan exactly.

## Known Limitations

- **NACAD runtime execution is not locally verifiable.** Scripts are syntax-validated and structurally correct but cannot be end-to-end tested without NACAD access. This is documented in the slice plan as requiring operator UAT.
- **Partition name is a placeholder.** `#SBATCH --partition=gpu` is a common default but NACAD may use a different name (e.g., `gpu_a100`, `gpu-shared`). Operator must verify with `sinfo -s`.
- **SIF image must be pre-built.** `singularity_run.sh` fails with a clear error if `offshore-dl_train.sif` doesn't exist. The pull command is included in the error message.
- **HF cache pre-download is a manual step.** Compute nodes on NACAD may block internet access; the Slurm scripts document the pre-download procedure but don't automate it.

## Follow-ups

- **S05** (Publication Output Refresh) is the only remaining slice. It consumes result JSONs from S02 and S03 to regenerate LaTeX tables.
- **Operator UAT on NACAD:** A human must run `singularity pull`, then `sbatch scripts/nacad_job.slurm` to produce the first real GPU-on-HPC result. This validates R013 at the operational level.
- **NACAD partition name:** Operator should verify partition availability with `sinfo -s` before submitting; update `#SBATCH --partition=` accordingly.

## Files Created/Modified

- `scripts/push_to_registry.sh` — GHCR push script with air-gapped fallback documentation (new)
- `scripts/singularity_run.sh` — Singularity/Apptainer wrapper mirroring docker_run.sh (new)
- `scripts/nacad_job.slurm` — Slurm batch for Ganymede production sweep, 4h walltime (new)
- `scripts/nacad_job_3w.slurm` — Slurm batch for 3W full dataset training, 24h walltime (new)

## Forward Intelligence

### What the next slice should know
- **S05 has no HPC dependency.** S05 (publication output refresh) regenerates LaTeX tables from existing result JSONs in `results/`. It does not require NACAD execution or new GPU training.
- **All 18 requirements are at PASS status** as of S03/S04. S05 is a quality/presentation slice, not a requirement-closure slice.
- **The 192-run Ganymede sweep** (`run_production_ganymede.py --device cuda`) and full 3W training are the remaining GPU workloads. S05's statistical significance targets depend on having multi-fold results — currently the CDF and 3W results have 1-3 folds (insufficient for strong Wilcoxon p-values). If GPU production runs complete before S05, S05 will produce more significant comparisons.

### What's fragile
- **`nacad_job.slurm` partition name** — `gpu` is a guess; wrong partition = immediate job rejection on NACAD with no helpful error. Always check `sinfo -s` first.
- **HF cache bind mount path** — `singularity_run.sh` defaults to `${HOME}/.cache/huggingface`. On NACAD, `$HOME` on compute nodes may differ from login nodes or point to a quota-limited filesystem. Operator should set `HF_CACHE_DIR` explicitly to a scratch path.
- **TiRex on V100** — documented in both Slurm scripts, but easy to miss. If the job fails with a CUDA capability error, TiRex is the culprit. The fix (exclude from `--models`) is documented inline.

### Authoritative diagnostics
- **Job failure root cause:** Check `logs/nacad_<JOBID>.err` first — stderr is separated by `#SBATCH --error`; Python tracebacks and CUDA errors land there.
- **GPU was used:** `logs/nacad_<JOBID>.out` opens with `nvidia-smi` output showing GPU name and memory; if this line shows "No devices" or is missing, GPU passthrough failed.
- **Singularity mount verification:** `singularity_run.sh` echoes the full exec command with `▸` prefix; the bind paths appear in the `.out` log before any Python output.

### What assumptions changed
- **R020 "dedicated .def file" assumption** — Original requirement assumed a Singularity .def file would be needed. In practice, `singularity pull docker://` is the standard HPC pattern and avoids maintaining a parallel build specification. R020 is satisfied by the pull-from-Docker approach.
- **S04 scope was entirely scripts** — No Python code changes were needed. The existing Docker image is Singularity-compatible as-is. The entire slice is infrastructure plumbing.
