# Proposal: GCP NVIDIA L4 as an authoritative RRV1 execution venue

**Status: `proposed`. `effective=false`. This is not an execution authorization.**

`SIF_SLURM_HOLD` remains · `M4_HOLD` remains · `promotion_allowed=false`.

## What this proposal does and does not claim

It **does not** reinterpret SLURM job **17590**, which `FAILED` with `ExitCode 1:0`
and produced no completion receipt. That remains immutable historical evidence.

It **does not** represent GCP as `local`, `hpc`, or `slurm`.

It **does** propose that, for a *future, explicitly revised* campaign, a reviewed GCP
execution contract may satisfy the GPU-readiness requirement that the current contract
expresses in SLURM-specific terms.

## Three separable results

**A. Historical LPS result.** SLURM `17590`: `FAILED`, `1:0`, node `caloba65`, no
completion receipt. Unchanged, not reinterpreted.

**B. Technical GCP result.** `GCP_SIF_GPU_PASS`, 22/22 acceptance checks
(`reports/rrv1/gcp-sif-gpu-receipt-20260818T191513Z.json`, sha256 `d78b3e99…f9b9e`,
blob `a76f91bd…944a`, merged in #25). NVIDIA L4 at compute capability 8.9, canonical
SIF hash stable before and after, compiled MambaSL and FK-MAD CUDA paths executed.

**C. Contract effect.** None yet. The technical evidence proves execution; it does not
by itself alter the active campaign contract. Only a new campaign revision whose
manifest explicitly selects the GCP execution contract would be affected. **Nothing
retroactive** — no existing campaign, manifest, or receipt changes.

**D. Campaign effect.** Even after ratification, M4 is *not* automatically authorized.
Dataset fingerprints and roots must still be validated for the new revision, the
manifest must be created or revised, canary manifests must pass, independent governance
remains required, and `promotion_allowed` remains `false`.

## Why the current surfaces cannot express this today

Measured against `main@d80aeb6a`:

| surface | current fact | consequence |
|---|---|---|
| `scripts/ci/emit_receipt.py` | `venue must be 'local' or 'hpc'` | GCP has no representable venue |
| same | `venue = "hpc" if any SLURM env var else "local"` | **a GCP run is silently classified `local`** |
| same | `local` venue requires all SLURM fields null | correct today, but leaves GCP indistinguishable from a laptop |
| `src/offshore_dl/campaigns/manifest.py` | `_ENVIRONMENT_FIELDS = {container_digest, sif_sha256, pip_freeze_sha256}` | exactly three fields |
| same | additional fields are **rejected** | GCP identity cannot be bolted on without a schema revision |
| same | `MANIFEST_SCHEMA_VERSION = 2`, receipt schema `2` | a revision, not a patch, is required |
| `scripts/campaign_ctl.py` | already carries `campaign_revision`, `revision_reason`, `environment_contract_sha256` | **the revision mechanism already exists and can be reused** |

The last row matters: this does not need new revision plumbing, only a new contract
object flowing through the existing one.

`reports/rrv1/preflight.md` is a historical report measured 2026-08-14 and is **not**
rewritten here.

## Proposed execution contract — machine identity only

Software identity has **exactly one authoritative owner**. The earlier draft
duplicated `container_digest` and `sif_sha256` into the execution contract while also
declaring `environment_contract` authoritative for them — two owners for one fact, with
no rule for disagreement. Both are now removed from the execution contract, which
instead **references** the environment contract by hash:

```
referenced environment_contract  = {container_digest, sif_sha256, pip_freeze_sha256}
environment_contract_sha256      = sha256:bd22a3bf7b0a3f9edf71e14316fb19afded95e0bf4b8b940d8402907dcdeb10f

proposed_execution_contract_sha256
                                 = sha256:9205bbe2a31f2ccc5185f9a40868b1f92b23cbdd76bac432c44d3d2325e5b9b2
```

| fact | authoritative owner |
|---|---|
| `container_digest`, `sif_sha256`, `pip_freeze_sha256` | `environment_contract` |
| OCI hierarchy detail, GPU lock, runtime source commit | technical validator evidence |
| machine + container-runtime identity | `execution_contract` |
| binding between them | `execution_contract.environment_contract_sha256` |

Both hashes are computed with the repository's own `_canonical_json` + `_sha256_text`
and verified against those functions, so a future implementation derives identical
values.

**Binding remains the exact instance ID** `7443716177155138345`. Any change of
instance, machine type, accelerator, boot image, driver, runtime, or referenced
environment contract requires a **new campaign revision**.

## GCP identity must be measured, not asserted

The earlier draft required "cloud identity" without saying how it is obtained — which
would have allowed a receipt to assert its own venue. Corrected:

- **Observed** identity comes only from the Compute Engine metadata server at
  `http://metadata.google.internal/computeMetadata/v1/` with header
  `Metadata-Flavor: Google`.
- **Expected** identity comes only from the immutable manifest.
- The emitter compares them and emits only on exact match, recording
  `expected_venue_identity`, `observed_venue_identity`, `venue_identity_matches` as
  **separate** fields.

Observed fields: `project_id`, `zone`, `instance_id`, `instance_name`, `machine_type`,
`boot_image`. Query properties: redirects disabled, bounded connect and total timeouts,
response-size limits, strict UTF-8 parsing, and **fail closed** on any unavailable,
malformed, or unexpected response.

**Environment variables, CLI arguments, config files, and manifest strings are never
accepted as observed identity.** A non-GCP host must not be able to emit a GCP receipt.

Optionally, a full-format Compute Engine instance identity token with a
campaign/attempt-specific audience may be used as **supplemental** attestation: verify
signature and issuer, record verified claims, token SHA256 and audience, and never
store the raw token or treat it as a mutable contract field.

## Venue is selected by the manifest, never by the environment

1. load immutable manifest → 2. read `execution_contract.venue` → 3. measure
venue-specific runtime identity → 4. compare expected vs observed → 5. emit only on
match.

SLURM variables remain *observations* for `venue=hpc`. Their **presence must not select
the venue**, and their **absence must not select `local`** — that inference is exactly
the defect that makes a GCP run masquerade as `local` today.

## Schema decision — explicit target versions

| | current | proposed |
|---|---|---|
| manifest schema | **2** | **3** |
| receipt schema | **2** | **3** |
| nested execution contract | — | **1** |

v2 manifests and receipts remain readable **byte-for-byte** and are never rewritten;
v2 semantics are **frozen**. `v2` cannot represent `venue=gcp`, and optional GCP fields
must **not** be back-fitted into v2. New GCP campaigns require manifest v3; new GCP
execution receipts require receipt v3, with an explicit manifest-driven venue.

## Implementation is required and is not done here

| surface | change | current blocker |
|---|---|---|
| `scripts/ci/emit_receipt.py` | add `gcp` venue; stop inferring venue from SLURM env alone; require explicit/manifest-driven venue; require cloud identity; keep SLURM fields null | venue set is `{local, hpc}`; non-SLURM ⇒ `local` |
| `src/offshore_dl/campaigns/manifest.py` | add `execution_contract` + `execution_contract_sha256` alongside `environment_contract` | extra fields rejected |
| `scripts/campaign_ctl.py` | carry and hash the execution contract through the existing revision path | revision knows only `environment_contract` |
| `tests/test_emit_receipt.py` | venue acceptance/rejection matrix | — |
| `tests/test_campaign_manifest.py` | execution-contract validation, hashing, revision gating | — |

### Acceptance matrix for the implementation PR — 55 checks

Grouped by the gap each closes:

- **Contract validity** — valid exact contract passes; missing `project_id`/`zone`/`instance_id`, wrong machine type / accelerator type / accelerator count / boot image / runtime version / runtime package hash / container digest all reject.
- **Measured identity (fail-closed)** — `metadata_server_unavailable_fails`, `metadata_server_timeout_fails`, `metadata_server_redirect_fails`, `metadata_response_without_google_flavor_fails`, and per-field mismatch failures for project, zone, instance id, instance name, machine type, boot image; plus `environment_variable_spoofing_cannot_satisfy_gcp_identity`, `cli_identity_spoofing_cannot_satisfy_gcp_identity`, `non_gcp_host_cannot_emit_gcp_receipt`.
- **Single-owner software identity** — `execution_contract_environment_hash_matches`, `execution_contract_environment_hash_mismatch_fails`, `container_digest_has_one_authoritative_owner`, `sif_sha256_has_one_authoritative_owner`, `duplicate_software_identity_fields_rejected`, `technical_validator_hash_mismatch_fails`, `technical_validator_contract_binding_mismatch_fails`.
- **Schema v3** — `v2_manifest_reads_unchanged`, `v2_receipt_reads_unchanged`, `v2_receipt_cannot_emit_gcp`, `v3_manifest_requires_execution_contract`, `v3_manifest_requires_execution_contract_hash`, `v3_receipt_requires_explicit_venue`, `v3_gcp_requires_measured_cloud_identity`, `v3_local_rejects_cloud_identity`, `v3_hpc_requires_scheduler_identity`, `v3_gcp_rejects_slurm_identity`, `schema_version_two_semantics_remain_frozen`.
- **Venue selection** — `venue_is_selected_by_manifest_not_environment`, `unexpected_slurm_environment_for_gcp_fails`, `missing_slurm_environment_for_hpc_fails`, `local_venue_requires_explicit_local_contract`, `gcp_metadata_on_local_contract_fails`.
- **Revision + compatibility** — any contract-field change changes the hash and requires a new campaign revision; v2 artifacts remain readable and unrewritten.

## Policy scope — deliberately narrow

GCP may serve as the authoritative GPU execution venue for **M4 canaries** and for
later revisions that explicitly adopt this contract. **No blanket M5–M10
authorization.** Each later family needs its own manifest revision and resource
feasibility decision.

A single bounded L4 smoke proves compiled-kernel execution. It proves **nothing** about
dataset capacity, full-cell memory feasibility, runtime duration, storage capacity, HPO
feasibility, convergence, metric equivalence, performance, or cost.

M4 canaries remain the next execution gate, after: proposal approval → schema
implementation → new manifest revision → dataset identity validation → governance
disposition. HPO, forecasting, FK-MAD confirmation, aggregation, and promotion remain
separately gated.

## Disclosed limitations carried forward

The timestamp collision in the GCP receipts; the unretained probe source; the Apptainer
checksum gap; the boot-image license correction; the mode-0700 `/tmp` verifier; and the
failed SLURM job 17590. All remain disclosed and none is resolved by this proposal.

## Ratification prerequisites

Owner review and merge of this proposal → implementation PR → new/revised manifest
selecting the GCP contract → dataset identity validation (#14) → independent governance
disposition (#17). Until all of these, `SIF_SLURM_HOLD` stands.
