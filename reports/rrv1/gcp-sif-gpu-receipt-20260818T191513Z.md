# rrv1 canonical SIF — GCP NVIDIA L4 technical receipt

**Verdict: `GCP_SIF_GPU_PASS`.**
**This is GCP evidence. It is NOT a SLURM receipt.**

## What happened on LPS first

SLURM job **17590 ran and failed**. It was **not** cancelled, altered, or resubmitted.

| field | value |
|---|---|
| JobName / Partition | `rrv1-gpu-smoke` / `gpu` |
| State / ExitCode | **FAILED** / `1:0` |
| Elapsed / Node | 00:01:04 / `caloba65` |
| Start / End | 2026-08-18T13:29:06 / 2026-08-18T13:30:10 |

The failure was an inability to **read** the redundant build-gate verifier copy at the
image's `/tmp`:

```
/usr/bin/sha256sum: /tmp/verify_gpu_runtime_environment.py: Permission denied
```

`--no-mount tmp` correctly exposed the path; the file simply was not readable by the
unprivileged LPS user.

**No SLURM completion receipt exists.** No supplement receipt exists. The original
materialization receipt (`sif-materialization-17588.json`, sha256
`c396b539…fb02`) remains **immutable and `incomplete`**, and is not claimed to have
been complete.

## Root cause, now directly observed

On GCP the same file was inspected unprivileged and **without sudo**:

```
/tmp/verify_gpu_runtime_environment.py   mode=700   size=10870
container identity: uid=1002(samarone)
read attempt: exit=0
```

The file is mode **0700** — owner-only. Under Docker the publisher ran as root and
could read it. Under LPS Singularity 3.8.4 (setuid, invoking uid 10077 against a
root-owned 0700 file) it could not. Under Apptainer 1.5.3 rootless user namespaces,
container-root maps onto the invoking user, so it reads. This is a **disclosed
packaging limitation of a redundant build-gate artifact**, not an environment defect.
It was diagnosed, not used as an acceptance gate.

## Authoritative verifiers — both passed

The Dockerfile copies the verifier twice: explicitly to `/tmp` (build gate) and again
as part of the whole `scripts/` tree under `/app`. The `/app/scripts` copy is
authoritative here.

| execution | path | sha256 | exit | lock |
|---|---|---|---|---|
| immutable in-image | `/app/scripts/ci/verify_gpu_runtime_environment.py` | `9122cad6…ee25` | **0** | matched |
| source-bound via canonical wrapper | `/app/scripts/ci/verify_gpu_runtime_environment.py` | `9122cad6…ee25` | **0** | matched |

Both files are **byte-identical**. Both ran on the SIF's own Python. Both read
`/app/requirements/gpu.lock.txt` from the **immutable SIF**. Both reported
`environment matches the committed GPU lock` (156 locked / 159 realized entries).

## L4 compiled-CUDA execution

The published extensions were compiled for SM 8.0/8.6; the L4 is **SM 8.9**. Imports
alone were not accepted as proof — real kernels were executed.

| fact | value |
|---|---|
| GPU / capability | NVIDIA L4 / **8.9** |
| GPU memory | 23,659,151,360 bytes |
| Driver | 580.173.02 |
| torch / CUDA | 2.5.1+cu124 / 12.4 |
| `selective_scan_cuda` | `/opt/venv/lib/python3.11/site-packages/selective_scan_cuda.cpython-311-x86_64-linux-gnu.so` |

| model | output | forward | loss | grad | grad recv | opt step |
|---|---|---|---|---|---|---|
| MambaSL | `[4, 10]` | finite | finite | finite | yes | yes |
| FK-MAD | `[2, 4]` | finite | finite | finite | yes | yes |

Constructors were taken verbatim from the reviewed `tests/test_mambasl.py` and
`tests/test_fkmad.py`; no arguments were invented.

**Exactly two synthetic AdamW steps occurred, one per model**, solely to drive the
compiled CUDA path end to end. `synthetic_optimizer_step_performed=true` and
`scientific_training_performed=false`. No dataset was read, no checkpoint written, no
throughput/timing/comparative performance recorded.

## SIF integrity

Transferred **without changing its bytes**, verified at every hop:

```
LPS      5987848192  58725317720bdc94b9debadfcc3abddd81d1e231b9237ba87a2b38b693a1d42b
relay    5987848192  58725317720bdc94b9debadfcc3abddd81d1e231b9237ba87a2b38b693a1d42b
GCP      5987848192  58725317720bdc94b9debadfcc3abddd81d1e231b9237ba87a2b38b693a1d42b
after    5987848192  58725317720bdc94b9debadfcc3abddd81d1e231b9237ba87a2b38b693a1d42b
```

Not rematerialized from GHCR. The LPS original was never modified.

## Status

This closes the GPU/runtime smoke **technically**, on GCP. It does **not** satisfy
issue #13's current SLURM-specific acceptance criterion, and is not represented as
SLURM success.

- **`SIF_SLURM_HOLD` remains.**
- **`M4_HOLD` remains.**
- **`promotion_allowed=false`.**

A separate reviewed environment-contract amendment would be required before GCP
evidence could replace the SLURM gate. That amendment is **not** opened here.
