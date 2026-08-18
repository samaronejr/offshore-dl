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

## Proposed execution contract

Distinct from `environment_contract` — deliberately **not** overloaded onto the
package contract, because the two answer different questions (*what software* vs
*what machine*).

```
proposed_execution_contract_sha256 =
sha256:8f03c850a5c93b87a57d6e2b8e44d212607c9958d608d0cd48488e647a409fa2
```

Computed with the repository's own `_canonical_json` + `_sha256_text`, so a future
implementation will derive the identical value. Full object in the JSON sidecar.

### Binding decision: exact instance ID

The first GCP revision binds to instance `7443716177155138345`, **not** to a machine
profile. Any replacement instance, machine type, GPU, boot image, driver, runtime,
SIF, or lock change requires a **new campaign revision**.

The looser alternative — binding to an approved profile such as "any `g2-standard-8`
with one L4" — was considered and rejected for the first revision. A profile binding
cannot distinguish two instances with different boot images or drivers, and the
evidence here is from exactly one machine. Profile binding may become reasonable once
several instances have been validated; it is not justified by a single smoke.

## Implementation is required and is not done here

| surface | change | current blocker |
|---|---|---|
| `scripts/ci/emit_receipt.py` | add `gcp` venue; stop inferring venue from SLURM env alone; require explicit/manifest-driven venue; require cloud identity; keep SLURM fields null | venue set is `{local, hpc}`; non-SLURM ⇒ `local` |
| `src/offshore_dl/campaigns/manifest.py` | add `execution_contract` + `execution_contract_sha256` alongside `environment_contract` | extra fields rejected |
| `scripts/campaign_ctl.py` | carry and hash the execution contract through the existing revision path | revision knows only `environment_contract` |
| `tests/test_emit_receipt.py` | venue acceptance/rejection matrix | — |
| `tests/test_campaign_manifest.py` | execution-contract validation, hashing, revision gating | — |

### Acceptance matrix for the implementation PR

Valid exact GCP contract passes. Each of these **must reject**: missing `project_id`;
missing `zone`; missing `instance_id`; wrong machine type; wrong accelerator type;
wrong accelerator count; wrong boot image; wrong runtime version; wrong runtime package
SHA256; wrong SIF hash; wrong container digest; GCP venue with non-null SLURM fields;
HPC venue without scheduler identity; `local` standing in for GCP. Additionally: any
contract-field change **must** change the contract hash and **must** require a new
campaign revision; existing schema-v2 manifests and receipts **must** remain readable
and unmodified.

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
