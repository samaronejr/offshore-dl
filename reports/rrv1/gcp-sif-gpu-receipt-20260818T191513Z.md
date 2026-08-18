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

## Evidence structure

Three receipts, with distinct roles:

| file | role | sha256 |
|---|---|---|
| `gcp-sif-gpu-smoke-start-20260818T191513Z.json` | immutable source (start) | `f5c0535f…43ec` |
| `gcp-sif-gpu-smoke-completion-20260818T191513Z.json` | immutable source (completion) | `fd3cf2f1…3eaca` |
| `gcp-sif-gpu-receipt-20260818T191513Z.json` | **validator** | `d78b3e99…f9b9e` |

The validator is a **distinct object**, not a copy. An earlier revision of this PR
shipped a "consolidated" JSON that was byte-identical to the completion receipt
(same Git blob `ca87dace…eb94`); it therefore validated nothing. The validator now
hashes both source receipts, records their immutable Git blob identities, and
derives `GCP_SIF_GPU_PASS` from **22 structured acceptance checks**, each carrying
its observed and expected value so the verdict can be recomputed independently.
Flipping any single check to `false` forces `GCP_SIF_GPU_HOLD`.

## Limitations

### Receipt timestamp collision

Both source receipts record the same run timestamp, `20260818T191513Z`
(`started_utc` == `completed_utc`). **Their timestamp fields therefore do not
independently prove execution chronology.** No trustworthy retained source proves
distinct actual start and completion times, so those times are recorded as
unavailable rather than invented. The original receipts were not modified. This does
not invalidate the technical smoke — the SIF hash, verifier exits and model checks
stand on their own — but it is stated explicitly.

### Exact probe source not retained

`probe_source_retained=false`, `probe_source_sha256=null`,
`probe_invocation_retained=false`. The temporary smoke script was removed during
cleanup and the VM is `TERMINATED`; recovering it would require starting the VM,
which is out of scope. **No script was reconstructed and presented as the executed
one.** What the receipts do carry: the model constructors, input shapes, fixed seed,
and the resulting boolean checks. Constructor provenance is pinned by Git blob at the
runtime source commit `e1abd6d1…`:

- `tests/test_mambasl.py` → `147fe266362067d8ddfa648f5179d7727cab310d`
- `tests/test_fkmad.py` → `f05dde3e38f27a98cd62d880f0a69fd013cdc9d0`

### Apptainer package verification

`apptainer_1.5.3_amd64.deb`, 32,818,944 bytes, sha256
`82b0bdddf459087d202383360b8318d526ad6826c748a2f669913cc6aef9ee40`, from the official
`apptainer/apptainer` v1.5.3 GitHub release. **Upstream published no separate checksum
asset.** Integrity rests on a TLS download from the official release, a locally
recorded SHA256, and the asset size matching the GitHub API metadata. This is **not**
upstream checksum verification and is not claimed as such.

### Boot image identity corrected

The completion receipt recorded `c2d-dl-platform-ml-images`, which is a disk
**license**, not an image identity. The authoritative source image, from the read-only
disk API, is
`projects/ml-images/global/images/common-cu129-ubuntu-2204-nvidia-580-v20260818`
(image id `2812062039724899457`, `pd-balanced`, 120 GB). The original receipt was not
edited; the validator carries the correction.

### Redundant `/tmp` verifier

Mode `0700`, unreadable to the unprivileged LPS user. A redundant build-gate artifact,
diagnosed and **never** used as an acceptance gate.

## Conclusions

**Observed execution facts.** SIF `5987848192` bytes / `58725317…d42b`, identical
before and after. Both verifiers hash `9122cad6…ee25` and exited **0** with
`environment matches the committed GPU lock`. NVIDIA L4, compute capability **8.9**,
driver 580.173.02, torch 2.5.1+cu124 / CUDA 12.4. MambaSL `[4, 10]` and FK-MAD
`[2, 4]`, each finite through forward, loss and gradient, with a gradient received and
one synthetic AdamW step.

**Validator conclusion:** `GCP_SIF_GPU_PASS` (22/22 checks).

**Contractual conclusion:** this is **not SLURM evidence**. SLURM job **17590 ran and
failed** (`FAILED` / `1:0` on `caloba65`); it was not cancelled or resubmitted, and
**no SLURM completion receipt exists**. The SLURM-specific acceptance criterion is not
satisfied. **`SIF_SLURM_HOLD` remains.**

**Campaign conclusion:** **`M4_HOLD`**, **`promotion_allowed=false`**. No benchmark, no
dataset read, no checkpoint, no M4 work, no scientific claim promoted. No policy
amendment is included in this PR.
