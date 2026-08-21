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
<!-- superseded (historical): environment_contract_sha256      = sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07 -->
<!-- historical provenance: superseded environment_contract_sha256 sha256:bd22a3bf7b0a3f9edf71e14316fb19afded95e0bf4b8b940 -->
Current state: all 21 execution-contract fields are measured. `container_runtime_binary_path` = `/usr/bin/apptainer`, `container_runtime_binary_sha256` = `sha256:2cbfdcbc53a0a1eb56a1327cc42c4cfbdb48beaa03b9a26547df9e4556d3b673`, `environment_contract_sha256` = `sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07`, complete `execution_contract_sha256` = `sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520`. The measurement gate is closed; a schema-v3 implementation exists in PR #29 and Task F passed against `a2f2a3cc5af1b45720518ea1e8b4e1af6b8f5a2c`. `effective=false`, `M4_HOLD` and `promotion_allowed=false` remain; `completed_unvalidated` was not exercised.

proposed_execution_contract_sha256
<!-- superseded (historical): = sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520 -->
<!-- historical provenance: superseded proposal execution_contract_sha256 sha256:52c2b572ac0a8669623322ed72bf12d40e54b29cde2aa96157d25f521c5d87b1 -->
Current state: all 21 execution-contract fields are measured. `container_runtime_binary_path` = `/usr/bin/apptainer`, `container_runtime_binary_sha256` = `sha256:2cbfdcbc53a0a1eb56a1327cc42c4cfbdb48beaa03b9a26547df9e4556d3b673`, `environment_contract_sha256` = `sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07`, complete `execution_contract_sha256` = `sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520`. The measurement gate is closed; a schema-v3 implementation exists in PR #29 and Task F passed against `a2f2a3cc5af1b45720518ea1e8b4e1af6b8f5a2c`. `effective=false`, `M4_HOLD` and `promotion_allowed=false` remain; `completed_unvalidated` was not exercised.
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

## Signed instance identity is mandatory, not supplemental

An earlier revision of this proposal did not require the identity token, while
simultaneously claiming a non-GCP host could not emit a GCP receipt. Those two
positions are incompatible: **an unauthenticated metadata endpoint can be emulated**,
so plain metadata fields cannot prove host authenticity.

For `venue=gcp` a **full-format Compute Engine instance identity token is required**:

- audience derived from `campaign_id + attempt_id + manifest_sha256`
- verify Google signature, issuer, audience, expiry and issued-at
- verify `project_id`, `zone`, `instance_id`, `instance_name` against the manifest
- **fail closed** when no service account is attached, the token is unavailable, or any
  claim mismatches

**The raw token is never persisted.** Only `identity_token_sha256`, audience, verified
issuer, verified claims, verification timestamp and verification status are recorded.

Plain metadata remains useful for *additional* measured attributes, read **only after**
the signed core identity verifies — it is not the proof.

## Every contract field has exactly one observed source

The earlier draft measured six metadata fields while the contract carried more, leaving
fields immutable but unmeasured. There is now a machine-readable matrix with **21 rules
for 21 fields — none missing, none orphaned**.

| field | observed source |
|---|---|
| `project_id`, `zone`, `instance_id`, `instance_name` | **verified signed identity-token claim** |
| `machine_type`, `boot_image` | metadata, read only after signed identity verifies |
| `accelerator_type` | live `nvidia-smi` inventory, normalized |
| `accelerator_count` | count of live `nvidia-smi` GPU rows |
| `compute_capability` | live CUDA runtime device-capability query |
| `driver_version` | live `nvidia-smi` query |
| `container_runtime`, `container_runtime_version` | resolved executable identity / live version output |
<!-- superseded (historical): | `container_runtime_binary_path`, `container_runtime_binary_sha256` | resolved path / SHA -->
Current state: all 21 execution-contract fields are measured. `container_runtime_binary_path` = `/usr/bin/apptainer`, `container_runtime_binary_sha256` = `sha256:2cbfdcbc53a0a1eb56a1327cc42c4cfbdb48beaa03b9a26547df9e4556d3b673`, `environment_contract_sha256` = `sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07`, complete `execution_contract_sha256` = `sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520`. The measurement gate is closed; a schema-v3 implementation exists in PR #29 and Task F passed against `a2f2a3cc5af1b45720518ea1e8b4e1af6b8f5a2c`. `effective=false`, `M4_HOLD` and `promotion_allowed=false` remain; `completed_unvalidated` was not exercised.
| `container_runtime_package_sha256` | installer-artifact provenance **only** — not a substitute for binary identity |
| `environment_contract_sha256` | manifest reference compared to the validated environment contract |
| `technical_validator_sha256` | hash of the actual tracked validator file |

Receipt fields: `expected_execution_identity`, `observed_execution_identity`,
`execution_identity_matches`, `execution_identity_measurement_sources`. Emission
requires every required measured field to match.

### `boot_image_id` removed

The mandatory in-guest metadata set does **not** measure the numeric image resource ID.
Rather than leave an immutable-but-unmeasured field, `boot_image_id` is **removed** from
the execution contract and retained only in the technical validator evidence. Re-adding
it would require a separately authenticated Compute API measurement with defined
permissions and fail-closed behaviour.

### Runtime binary identity is measured (Task F)

The package archive hash proves what was *downloaded*, not what *ran*. The contract
therefore carries `container_runtime_binary_path` and `container_runtime_binary_sha256`
— both **`null`**, because the prior GCP evidence never retained them and measuring
them would require starting the VM, which is out of scope.

They are now **measured on the host during Task F**: `container_runtime_binary_path` = `/usr/bin/apptainer` and `container_runtime_binary_sha256` = `sha256:2cbfdcbc53a0a1eb56a1327cc42c4cfbdb48beaa03b9a26547df9e4556d3b673`, so `activation_blocked_by_unmeasured_fields` is false.
They were **not** replaced with a manifest-supplied or reconstructed value. Measuring
them will change the execution-contract hash and therefore require a new contract
revision.

## v3 environment identity must be measured, not supplied

The active v2 emitter accepts container digest and SIF SHA256 as **command-line
values**. v2 semantics stay frozen, but v3 must not inherit that.

- manifest supplies **expected** `environment_contract`
- emitter computes `observed_sif_sha256` from the **actual `SIF_IMAGE` file used**
- emitter computes `observed_pip_freeze_sha256` from the **Python environment executing
  the attempt**
- the OCI container digest is bound through the reviewed technical validator or
  SIF-materialization provenance whose recorded SIF SHA256 equals the observed one
- CLI and environment may identify the **SIF path**; they may **never** supply observed
  digest values
- receipt records `expected_environment_contract`, `observed_environment_contract`,
  `environment_contract_matches` separately, and **fails before campaign execution** on
  any difference
- `execution_contract.environment_contract_sha256` must equal the canonical hash of the
  expected environment contract

## Two-phase execution-identity stability

Execution identity is measured at receipt **start** and verified again at **finish**:
`execution_identity_sha256_at_start`, `execution_identity_sha256_at_finish`,
`execution_identity_stable`. Equality is required for a successful finished receipt, so
a machine swapped mid-attempt is caught. **Not retroactive to v2.**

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

## Implementation and Task F status
Current state: all 21 execution-contract fields are measured. `container_runtime_binary_path` = `/usr/bin/apptainer`, `container_runtime_binary_sha256` = `sha256:2cbfdcbc53a0a1eb56a1327cc42c4cfbdb48beaa03b9a26547df9e4556d3b673`, `environment_contract_sha256` = `sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07`, complete `execution_contract_sha256` = `sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520`. The measurement gate is closed; a schema-v3 implementation exists in PR #29 and Task F passed against `a2f2a3cc5af1b45720518ea1e8b4e1af6b8f5a2c`. `effective=false`, `M4_HOLD` and `promotion_allowed=false` remain; `completed_unvalidated` was not exercised.

| surface | change | current blocker |
|---|---|---|
| `scripts/ci/emit_receipt.py` | add `gcp` venue; stop inferring venue from SLURM env alone; require explicit/manifest-driven venue; require cloud identity; keep SLURM fields null | venue set is `{local, hpc}`; non-SLURM ⇒ `local` |
| `src/offshore_dl/campaigns/manifest.py` | add `execution_contract` + `execution_contract_sha256` alongside `environment_contract` | extra fields rejected |
| `scripts/campaign_ctl.py` | carry and hash the execution contract through the existing revision path | revision knows only `environment_contract` |
| `tests/test_emit_receipt.py` | venue acceptance/rejection matrix | — |
| `tests/test_campaign_manifest.py` | execution-contract validation, hashing, revision gating | — |

### Acceptance matrix for the implementation PR — 90 checks

Grouped by the gap each closes:

- **Contract validity** — valid exact contract passes; missing `project_id`/`zone`/`instance_id`, wrong machine type / accelerator type / accelerator count / boot image / runtime version / runtime package hash / container digest all reject.
- **Measured identity (fail-closed)** — `metadata_server_unavailable_fails`, `metadata_server_timeout_fails`, `metadata_server_redirect_fails`, `metadata_response_without_google_flavor_fails`, and per-field mismatch failures for project, zone, instance id, instance name, machine type, boot image; plus `environment_variable_spoofing_cannot_satisfy_gcp_identity`, `cli_identity_spoofing_cannot_satisfy_gcp_identity`, `non_gcp_host_cannot_emit_gcp_receipt`.
- **Single-owner software identity** — `execution_contract_environment_hash_matches`, `execution_contract_environment_hash_mismatch_fails`, `container_digest_has_one_authoritative_owner`, `sif_sha256_has_one_authoritative_owner`, `duplicate_software_identity_fields_rejected`, `technical_validator_hash_mismatch_fails`, `technical_validator_contract_binding_mismatch_fails`.
- **Schema v3** — `v2_manifest_reads_unchanged`, `v2_receipt_reads_unchanged`, `v2_receipt_cannot_emit_gcp`, `v3_manifest_requires_execution_contract`, `v3_manifest_requires_execution_contract_hash`, `v3_receipt_requires_explicit_venue`, `v3_gcp_requires_measured_cloud_identity`, `v3_local_rejects_cloud_identity`, `v3_hpc_requires_scheduler_identity`, `v3_gcp_rejects_slurm_identity`, `schema_version_two_semantics_remain_frozen`.
- **Signed identity (11)** — token unavailable / signature / issuer / audience / expiry / project / zone / instance-id / instance-name failures, `raw_identity_token_is_never_persisted`, `non_gcp_metadata_emulation_cannot_satisfy_signed_identity`.
- **Per-field measurement (11)** — accelerator type/count, compute capability, driver, runtime executable/version/binary-hash failures, `runtime_package_hash_does_not_substitute_for_binary_hash`, `technical_validator_file_hash_mismatch_fails`, `unmeasured_contract_field_is_schema_error`, `every_contract_field_has_exactly_one_measurement_rule`.
- **Measured environment (12)** — `actual_sif_hash_is_measured`, `sif_hash_cli_spoofing_fails`, pip-freeze measurement/mismatch, missing SIF path, validator SIF/container/environment binding mismatches, `missing_container_to_sif_provenance_fails`, `expected_and_observed_environment_are_separate`, `environment_contract_match_is_required_before_execution`.
- **Stability (1)** — `execution_identity_drift_during_attempt_fails`.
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

## Publication pip-freeze evidence correction

The proposed environment identity `pip_freeze_sha256` was corrected from
`sha256:d58ddbae…1668d` to `sha256:f0613068…c9d5`. The original value is not
reproducible from the immutable OCI image; the corrected value was measured
independently from both the image and the SIF, whose raw pip-freeze outputs are
byte-identical (161 entries each, no drift). The exact original failure
mechanism is unknown because the retained publication artifact does not include
the freeze listing. See
`reports/rrv1/publication-pip-freeze-correction-32075597637.json`.

Corrected `environment_contract_sha256` = `sha256:157525bb…5f07`; corrected
<!-- historical provenance (superseded, runtime fields null): proposal `execution_contract_sha256` = `sha256:ed267e1b…ce98`. Activation -->
remains blocked and `effective=false`.

## Task F measurement closure

Task F passed against tested implementation commit `a2f2a3cc…` on the real GCP
L4 host. The two previously unmeasured fields are now measured
(`container_runtime_binary_path` = `/usr/bin/apptainer`,
`container_runtime_binary_sha256` = `sha256:2cbfdcbc…b673`), so
`all_execution_contract_fields_measured` is true,
`unmeasured_execution_contract_fields` is empty and
`activation_blocked_by_unmeasured_fields` is false. The complete
`execution_contract_sha256` is `sha256:da92e506…1520` over environment contract
`sha256:157525bb…5f07`.

The measurement blocker is closed. `effective` remains false pending governance
review and the later dataset/campaign gates; `M4_HOLD`, `m4_authorized=false`
and `promotion_allowed=false` are unchanged. The `completed_unvalidated`
transition was not exercised, so the full campaign lifecycle is not proven.
See `reports/rrv1/schema-v3-task-f-measurement-closure-20260820T235023Z.json`.

## Current state after Task F

A schema-v3 implementation exists in **draft PR #29**. Task F passed against
tested implementation commit `a2f2a3cc5af1b45720518ea1e8b4e1af6b8f5a2c`.

**All 21 execution-contract fields are measured**, including
`container_runtime_binary_path` = `/usr/bin/apptainer` and
`container_runtime_binary_sha256` = `sha256:2cbfdcbc53a0a1eb56a1327cc42c4cfbdb48beaa03b9a26547df9e4556d3b673`.
The referenced environment contract is `sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07` and the complete execution-contract
hash is `sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520`.

The **measurement gate is closed**. `effective` remains **false**: governance,
dataset and campaign gates remain, `M4_HOLD` stands and `promotion_allowed` is
false. The `completed_unvalidated` transition was **not** exercised, so the full
campaign lifecycle is not proven.

The earlier `sha256:d58ddbae...` pip-freeze value is superseded and retained only
as historical provenance; the measured identity is
`sha256:f0613068a56e7d6a408d2ce7c67ba39cf3926e177c428a0c61443537e621c9d5`.


### Current measured state

`environment_contract_sha256` = `sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07`

complete `execution_contract_sha256` = `sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520`

`container_runtime_binary_path` = `/usr/bin/apptainer`, `container_runtime_binary_sha256` = `sha256:2cbfdcbc53a0a1eb56a1327cc42c4cfbdb48beaa03b9a26547df9e4556d3b673`. All 21 fields measured; the
measurement gate is closed. Schema v3 is merged to main. Task F passed against
`a2f2a3cc5af1b45720518ea1e8b4e1af6b8f5a2c`. `effective=false`, `M4_HOLD`,
`promotion_allowed=false`; `completed_unvalidated` was not exercised.
