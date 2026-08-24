# Governance Binding Review for Issue #17

**Repository:** `samaronejr/offshore-dl`  
**Audit timestamp:** 2026-08-21 21:20:58 BRT (2026-08-22 00:20:58 UTC)  
**Governed source:** `e4b03de0a16030eae57e5417e198e860b69341ec` / tree `fea0cf1b31fb1d63e5591df2ef23e859df75d060`  
**Evidence carrier:** `fc2c076dd81ae6930e2ecf4b7cbcb8f811da9bdd` / tree `dc0d4d4d559c650b16f352a607aa699f00bdca35`  
**Final decision:** **REJECT — NON-COMPLIANT WITH THE STRICT BINDING REQUIREMENTS**

## Executive finding

The binding contains meaningful fail-closed engineering controls: exact Git source identity, valid GitHub PGP merge signatures, strict canonical manifest validation, dirty-worktree rejection, runtime/SIF SHA-256 identities, aggregate dataset fingerprints, and static policy flags that keep M4 and promotion disabled.

It nevertheless fails every mandatory audit axis when each axis is evaluated as a complete acceptance criterion. The decisive deficiencies are: Task F identity is not cryptographically bound to the final artifact hash; the “hosted baseline” is a known-failing pytest node set rather than a protected baseline model and immutable metrics; datasets are not split-hashed or Merkle-bound; artifact manifests use relative/local filesystem paths and do not include complete SBOM/MBOMs; the submitted eight probes are not the required eight and lack non-zero process-exit evidence; and Issue #17 still lacks the required named independent human engineering and scientific signatures.

This is an AI-assisted audit and therefore cannot itself satisfy Issue #17's human-signature requirement.

## Compliance matrix

| Audit axis | Verdict | Primary blocker |
|---|---:|---|
| Source Tree & Immutable Contracts | **FAIL** | general CPU/GPU Python dependency locks pin versions but not every distribution artifact hash |
| Task F Signed Identity Evidence | **FAIL** | signed audience binds campaign_id, attempt_id, and manifest_sha256 only |
| Hosted Baseline | **FAIL** | the baseline is a set of 28 inherited test failures, not a hosted baseline model |
| Dataset Immutability & Fingerprints | **FAIL** | no separate train, validation, and test split hashes are provided |
| Structural Validators | **FAIL** | submitted M4 validators validate produced result artifacts rather than proving universal pre-compute tensor validation |
| Complete MBOM/SBOM & Artifact Paths | **FAIL** | no complete SPDX/CycloneDX SBOM and no model BOM were found in submitted evidence |
| Eight Fail-Closed Negative Probes | **FAIL** | the submitted eight probes do not match the eight probes required by this review |
| Fail-Fast Order & Human Promotion | **FAIL** | identity/SIF/GPU measurement occurs after an accelerator host has already been allocated |

**Strict full compliance:** **0 / 8 mandatory axes**.

## Cryptographic verification log

```text
Git governed source
  commit                    e4b03de0a16030eae57e5417e198e860b69341ec
  tree                      fea0cf1b31fb1d63e5591df2ef23e859df75d060
  GitHub PGP verification   valid

Git evidence carrier
  commit                    fc2c076dd81ae6930e2ecf4b7cbcb8f811da9bdd
  tree                      dc0d4d4d559c650b16f352a607aa699f00bdca35
  GitHub PGP verification   valid

Task F canonical replay
  environment expected      sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07
  environment recomputed    sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07
  result                    PASS
  execution expected        sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520
  execution recomputed      sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520
  result                    PASS
  identity audience         urn:offshore-dl:rrv1:f7aad76037f1ce971f7d67ac1e5206cb10c0af5d408ec68e6ec4524c7b71d463
  audience replay           PASS
  signed audience fields    campaign_id, attempt_id, manifest_sha256
  artifact SHA-256          sha256:53732388cb817394b9818520a87d02e0209fc7bb175a3777d5619b65abfd0b32
  artifact in audience      NO
  raw token retained        NO
  final receipt signed      NO EVIDENCE

Hosted baseline artifact replay
  run                       32522383808
  archive SHA-256           d34f2d99ffc920f93f882c8762d0b028280591d00e29f744e100e2bedd84f04d
  source/tree               e4b03de0a16030eae57e5417e198e860b69341ec / fea0cf1b31fb1d63e5591df2ef23e859df75d060
  selected/passed/failed    4599 / 4566 / 28
  skipped                   5
  raw pytest exit           1
  measured == committed     28 == 28 (True)
  workflow verdict          pass
  signature/SBOM/MBOM files []
```

### Cryptographic interpretation

The Task F environment and execution contract hashes are internally consistent and reproducible. The identity audience also recomputes exactly. That proves the recorded Google identity-token audience was derived from the campaign, attempt, and manifest identities.

It does **not** prove non-repudiable authorship of the final Task F artifact. The artifact digest is added after the signed identity is measured, and the signed audience does not contain that digest. The raw token and signature bundle are not retained, so an independent reviewer cannot re-run signature verification. A hash of a discarded signed token is not a substitute for a verifiable signature over the completed receipt or artifact digest.

## Detailed findings

### 1. Source tree and immutable contracts — FAIL

The governed and evidence commits/trees are exact, GitHub reports valid PGP signatures, `main` is protected, and schema-v3 receipt emission rejects a dirty or drifted orchestration tree. Runtime, SIF, container, validator, environment-contract, and execution-contract digests are recorded.

Strict reproducibility is incomplete. Most CPU/GPU runtime dependencies are version-pinned but not distribution-byte hash-pinned, and the standard install paths do not universally use `--require-hashes`. The Dockerfile uses mutable apt repositories for unpinned OS packages. Only the campaign-selected configurations are included in the binding; there is no repository-wide SHA-256 inventory of all configuration/dependency contracts. Dataset provenance also discloses that the historical dirty generating worktree was unavailable and its state check was not executed.

### 2. Task F signed identity — FAIL

Google Compute Engine identity tokens were verified at start and finish, with stable claims and distinct token hashes. This is a useful machine-identity control.

The signature scope is insufficient. The canonical audience contains only `campaign_id`, `attempt_id`, and `manifest_sha256`; it does not contain the artifact SHA-256. The final artifact digest is calculated later. No PGP, Ed25519, Sigstore/Cosign, DSSE, or equivalent preserved signature covers the completed receipt and artifact digest. The raw signed token is intentionally discarded, and the artifact bytes are not part of the submitted repository evidence.

### 3. Hosted baseline — FAIL

The hosted run is reproducible as a test-environment measurement. The downloaded artifact independently verifies source/tree, lockfile and partition hashes, the raw pytest exit code, and exact equality of the measured and committed failed-node sets.

It is not a baseline model. The lane accepts success when the same 28 tests fail; the raw pytest process exited `1`. There are no baseline weights, protected model-registry digest, immutable metric manifest, or candidate-vs-baseline comparator requiring strict improvement. Evidence retention is configured for 30 days, not immutable preservation.

### 4. Dataset immutability — FAIL

The four aggregate fingerprints, read-only modes, denied write probes, entry/byte counts, and raw/output manifest comparisons are valuable controls.

The required split-level contract is absent: no separate SHA-256 values for train/validation/test and no Merkle root with leaf hashes over every file/record. Aggregate dataset fingerprints may detect changes if correctly implemented, but the submitted evidence does not expose a complete split-level proof or demonstrate the exact one-bit mutation rejection path requested here. Historical dirty-worktree provenance was also not reconstructable.

### 5. Structural validators — FAIL

Manifest validation is strict: canonical JSON, exact fields, source/tree equality, dataset fingerprint equality, path containment, and contract-hash checks. M4 result validators enforce many types, finite numeric values, dimensions, counts, and required fields.

The submitted evidence does not prove that all input tensors, metadata, and parameters are validated before any computational processing. The M4 validators operate on produced artifacts, and their own scope excludes scientific thresholds, model comparison, ranking, and promotion. The strict pre-compute requirement is therefore not met.

### 6. MBOM/SBOM and artifact paths — FAIL

Filesystem containment is stronger than a naïve path join: paths are resolved and rejected if they escape the attempt root, reducing traversal and symlink-escape risk.

The actual artifact contract is nevertheless relative by design. Examples include `random_forest/3w.json`, `convtimenet/3w.json`, and `lstm/cdf.json`. Results roots are host-local `/home/...` paths, not immutable versioned object-store or OCI URIs. No complete SBOM or MBOM enumerates weights, graphs, preprocessors, datasets, container layers, and software components with immutable content-addressed references.

### 7. Eight fail-closed negative probes — FAIL

The binding's own eight probes all record a rejected exception, but they are a different suite: dirty worktree, drifted commit, drifted tree, non-GCP venue, forged match booleans, drifted SIF/runtime identity, quarantined result root, and dataset fingerprint mismatch.

| # | Required probe | Submitted equivalent | Non-zero exit captured | Strict result |
|---:|---|---|:---:|:---:|
| 1 | contract mutation | forged receipt match booleans / drifted SIF-runtime identity | No | **FAIL** |
| 2 | corrupted or absent Task F signature | None | No | **FAIL** |
| 3 | dataset fingerprint mismatch | dataset fingerprint mismatch | No | **FAIL** |
| 4 | structural tensor/schema failure | None | No | **FAIL** |
| 5 | ambiguous or non-immutable artifact path | quarantined results root only | No | **FAIL** |
| 6 | candidate model below hosted baseline metrics | None | No | **FAIL** |
| 7 | validation/cell order alteration | None | No | **FAIL** |
| 8 | automatic promotion attempt | None | No | **FAIL** |

No submitted record provides the exact command, stdout/stderr, and non-zero process status for all eight required probes. Under a deterministic fail-closed acceptance rule, an unexecuted or non-evidenced probe is a failure, not a waiver.

### 8. Fail-fast ordering and promotion isolation — FAIL

Within schema-v3 receipt startup, clean-source and identity checks precede model execution. Static policy flags remain `effective=false`, `m4_authorized=false`, and `promotion_allowed=false`. The image publication workflow is manual, owner-constrained, and environment-gated.

This does not fully meet the requested architecture. GCP identity, SIF, runtime, and GPU checks execute only after an accelerator host exists; output validators necessarily run after computation; no execution-order mutation probe proves the validations cannot be moved later; and there is no demonstrated signed human authorization-token gate for model promotion. Most importantly, Issue #17 remains open pending two named independent human signatures.

## Final decision

**REJECT the final governance binding for approval under the supplied strict criteria.**

Required standing state:

```text
M4_HOLD_GOVERNANCE
effective=false
m4_authorized=false
promotion_allowed=false
Issue #17 remains OPEN
```

The existing binding should not be treated as authorization to launch M4, promote a model, or close Issue #17.

## Minimum remediation required before re-review

1. Produce a preserved DSSE/Sigstore-Cosign, Ed25519, or PGP attestation over the **completed** Task F receipt, including artifact digest, source commit/tree, manifest hash, contract hashes, dataset roots, executor identity, and timestamp. Preserve the certificate/public key and transparency-log or offline-verification bundle.
2. Store a baseline model and signed metric manifest in a protected immutable registry by digest; enforce metric-direction-aware strict candidate superiority before candidate acceptance.
3. Publish train/validation/test manifests with per-leaf SHA-256 values or Merkle roots and verify them before opening any dataset file or allocating accelerator compute.
4. Generate complete SPDX/CycloneDX SBOM and MBOM documents. Replace relative/local artifact references with immutable content-addressed URIs and reject symbolic links.
5. Hash-pin every external dependency artifact, use repository snapshots for OS packages, and publish a complete SHA-256 inventory for all governed configuration and dependency contracts.
6. Implement the exact eight requested end-to-end probes. Retain command, mutation, precondition, stdout/stderr, timestamp, and non-zero exit code for each.
7. Move cheap source/contract/data/schema checks to a controller stage before GPU allocation; require a protected-environment human approval plus a signed authorization object for any promotion.
8. Obtain the two named independent human signatures required by Issue #17. This AI-assisted report is not eligible as either signature.
