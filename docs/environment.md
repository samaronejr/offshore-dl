# RRV1 execution environment

_Measured reference environment and provenance policy for campaign receipts, 2026-08-14._

---

## Measured reference

The reference virtual environment is `.venv` in the RRV1 worktree. It was measured at source commit `c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86` and repository tree `dd4d9f2126f208e00113ae953ad74ffa3b232123`.

| Component | Measured value |
| --- | --- |
| Python | `3.11.14` |
| PyTorch | `2.5.1+cu124` |
| PyTorch build CUDA | `12.4` |
| NVIDIA CUDA runtime wheel | `12.4.127` |
| GPU | NVIDIA GeForce RTX 3090, 24 GB |
| NVIDIA driver | `580.173.02` |
| Transformers | `5.15.0` |
| NumPy | `2.3.5` |
| scikit-learn | `1.8.0` |
| Optuna | `4.9.0` |
| MLflow | `3.15.1` |
| mamba-ssm | `2.3.1` |
| openpyxl | `3.1.5` |

Every receipt hashes the output of `python -m pip freeze`. The hash identifies the complete measured environment; the table above is a readable summary, not a substitute for that hash.

## TiRex pin

The RRV1 TiRex dependency is pinned to commit `2226da4c9fa298ff34ad5af05369851674d622e5`:

```text
tirex-ts @ git+https://github.com/NX-AI/tirex@2226da4c9fa298ff34ad5af05369851674d622e5
```

The measured package reports `tirex-ts==1.4.2`. Campaign environments must use the commit-pinned URL rather than the unpinned repository head.

## Execution venue policy

`scripts/ci/emit_receipt.py` writes a machine-checkable `venue` field. The venue is `hpc` if any of `SLURM_JOB_ID`, `SLURM_PARTITION`, or `SLURM_ARRAY_TASK_ID` is present in the process environment; otherwise it is `local`.

| Venue | Intended work | Receipt requirements |
| --- | --- | --- |
| `local` | M4 canaries on the local RTX 3090, where the required data are available | All three `slurm_*` fields must be JSON `null` |
| `hpc` | M5–M7 full campaign matrices | Capture the SLURM values supplied by the scheduler; unavailable values remain `null` |

Local M4 execution is an explicit campaign decision. It is not evidence that the M5–M7 matrices can be run locally.

## Null-field policy

Unknown provenance is represented by JSON `null`. It must never be replaced with `"unknown"`, an empty string, `0`, a local process ID, or another invented placeholder. A null value states that evidence was unavailable; a fabricated identifier falsely states that evidence existed.

Optional probes are fail-soft. For example, if `nvidia-smi` is absent or fails, `gpu_model` and `driver_version` are `null`, and the emitter writes a structured `receipt-optional-probe-unavailable` reason to standard error. Mandatory identity failures, such as an unreadable Git commit or a schema violation, fail the receipt command explicitly.

This host has no SLURM client and no Singularity or Apptainer executable. It is not executing the campaign inside a pinned container. Receipts emitted here therefore use:

```json
{"container_digest":null,"sif_sha256":null,"slurm_array_task_id":null,"slurm_job_id":null,"slurm_partition":null,"venue":"local"}
```

Docker is installed on the host, but the presence of a Docker executable is not a container identity. No digest is recorded unless the job actually runs in a known digest-pinned image. A canonical SIF cannot be built or measured on this host, so `sif_sha256` remains `null` rather than being inferred from another artifact.

## Receipt lifecycle

Start the receipt before campaign work, finish the same file after the process exits, and validate it before artifact validation:

```bash
PYTHONPATH=src CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv/bin/python scripts/ci/emit_receipt.py \
  --start --receipt /path/to/receipt.json \
  --campaign-id "$CAMPAIGN_ID" --job-id "$JOB_ID" --attempt 1

PYTHONPATH=src .venv/bin/python scripts/ci/emit_receipt.py \
  --finish --receipt /path/to/receipt.json --exit-code "$exit_code"

PYTHONPATH=src .venv/bin/python scripts/ci/emit_receipt.py \
  --validate /path/to/receipt.json
```

The start phase sets `started_utc` and leaves `finished_utc` and `exit_code` as `null`. The finish phase atomically replaces the same receipt with those two completion fields populated. Receipt JSON is canonical (`sort_keys=True`, compact stable separators, and `allow_nan=False`) so its SHA-256 can be referenced without serialization ambiguity by campaign evidence.

A prior campaign lacked a start-of-campaign receipt, and that provenance is permanently unrecoverable. No baseline was fabricated. Receipt creation is therefore a submit-preflight hard gate for new campaign jobs.
