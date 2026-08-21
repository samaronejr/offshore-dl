# Candidate schema-v3 M4 dry-run — PR #30 head

`base_post_schema_v3_commit` = `c14939b5d28db26ceed456b6c66a38cb988e57a3`
`candidate_implementation_commit` = `c342ca75bead46a0bc0e15ff08ee1aeb19a8f5a4`
`candidate_implementation_tree` = `fb0934dc57a96e4a0520fc992ba0e48ff3166042`

**Candidate, not final.** PR #30 is unmerged; the final source binding is deferred
to its merge commit.

## Cell identities

| Cell | param_identity | config_hash |
|---|---|---|
| `3W-1` | `sha256:e6e82ebc7d553899ec3d6b45ea8bf4140c98458fddde3f9b182978bfd1b9fe54` | `sha256:693a297b64bf14275712fef6e10a606070477f46d22a81dc230893c703c8f220` |
| `3W-2` | `sha256:f9b3536d9b3d1319c4e082cf31f742532fabd648dcb2edc47e4e4cab0b7b12a9` | `sha256:dbdeef92d62b9974f721adb655113cbcdd6059839e2429ea1f8b8efe91dfcdca` |
| `CDF-1` | `sha256:8b44bf3a4061ac84ed7d1871ed2b739f622bb17b6a03876a765697df0abdb911` | `sha256:48bc2d0f4caa02bfe815b06211a36d14c4450994936ac402d1697cbd91081923` |
| `FC-1` | `sha256:fbaf7eaf123bdf4b9f71fef3135ab154cf2e72d0ce7950172c2903b573a17ba9` | `sha256:37e66ba51aad699261dbe93701f188dead8af049b916e7d21ea428ea756b087e` |
| `FC-2` | `sha256:668de86fefabe36590fdf0a29420ee7b0f392382e6d143109a17af59fd14ed89` | `sha256:1f23542d70981177db962a3805ae6e4d3d54b2ada27dcb5b410b918c80a4a596` |
| `FC-3` | `sha256:ecbde64617b43f6672db0f5359576a903c840a01296893d81a8401300b54d4f1` | `sha256:4dc7f170eceb702fc38eccf421ba96abacae63ae2ea928fc56987cd02fd7b652` |

## Candidate manifest content hashes

| Family | content_hash | Cells |
|---|---|---|
| `canary_fc` | `sha256:69d95e2f2b4559e0dd8949861c76d72f74cc8f8d6b15dc23f33cb13f58e5403c` | 3 |
| `canary_3w` | `sha256:124aac132d1234940810e215100cafa41cc6f300cf6f108acb2493bf3d877fd9` | 2 |
| `canary_cdf` | `sha256:9b0b3745e120a28a1221f89069a43213a9ed504a639af297be6b4a38840187c3` | 1 |

## Cell IDs

- `rrv1-canary_fc-20260821T140000Z/ganymede/lstm/forecasting/7/multi_well/na/42`
- `rrv1-canary_fc-20260821T140000Z/ganymede/lstm/forecasting/7/per_well/49%2F22-Z01Z/42`
- `rrv1-canary_fc-20260821T140000Z/volve/lstm/forecasting/7/multi_well/na/42`
- `rrv1-canary_3w-20260821T140000Z/3w/convtimenet/classification/na/na/na/42`
- `rrv1-canary_3w-20260821T140000Z/3w/random_forest/classification/na/na/na/42`
- `rrv1-canary_cdf-20260821T140000Z/cdf/lstm/anomaly/na/na/na/42`

## Negative probes

| Probe | Result | Boundary |
|---|---|---|
| 1_dirty_worktree | REJECT | ReceiptV3Error: receipt schema 3 requires a clean orchestration worktree |
| 2_drifted_source_commit | REJECT | SchemaValidationError: cell source_commit must match campaign header |
| 3_drifted_repository_tree | REJECT | SchemaValidationError: cell repository_tree_hash must match campaign header |
| 4_non_gcp_venue | REJECT | UnsupportedManifestVenueError: execution_contract.venue must be gcp for manifest schema  |
| 5_forged_receipt_match_booleans | REJECT | SchemaValidationError: execution_contract_sha256 does not match execution_contract |
| 6_drifted_sif_runtime_identity | REJECT | SchemaValidationError: environment_contract_sha256 does not match contract |
| 7_quarantined_results_root | REJECT | SchemaValidationError: results_root: results_root is a generic or quarantined historical |
| 8_dataset_fingerprint_mismatch | REJECT | SchemaValidationError: cell dataset_fingerprint must match campaign header |

All three temporary authorities were created inside `TemporaryDirectory` and
deleted after inspection. No cell was launched.

`m4_launch_authorized=false` · `promotion_allowed=false` · `effective=false`
