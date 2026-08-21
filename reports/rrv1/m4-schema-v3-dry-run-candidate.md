# Candidate schema-v3 M4 dry-run — corrected launcher identity bindings

`base_post_schema_v3_commit` = `c14939b5d28db26ceed456b6c66a38cb988e57a3`
`candidate_implementation_commit` = `c342ca75bead46a0bc0e15ff08ee1aeb19a8f5a4`
`candidate_implementation_tree` = `fb0934dc57a96e4a0520fc992ba0e48ff3166042`

**Candidate, not final.** PR #30 is unmerged; final binding is deferred to its
merge commit.

## Launcher-contract correction

The previous evidence recorded `--seed`, `--well-mode` and `--well`. **No launcher
in the six-cell set declares any of them**; the forecasting launchers declare the
plural `--modes` and `--wells`. Seed 42 is bound internally, not by CLI. All
identities below were recomputed; the earlier manifest hashes are superseded.

| Cell | launcher_arguments | seed_source |
|---|---|---|
| `FC-1` | `--models lstm --horizons 7 --modes multi_well --max-epochs 3 --device cuda --no-mlflow --preprocessing-profile A0_current_baseline --evaluation-track all_period` | `config_seed_via_build_experiment` |
| `FC-2` | `--models lstm --horizons 7 --modes per_well --wells 49/22-Z01Z --max-epochs 3 --device cuda --no-mlflow --preprocessing-profile A0_current_baseline --evaluation-track all_period` | `config_seed_via_build_experiment` |
| `FC-3` | `--models lstm --horizons 7 --modes multi_well --max-epochs 3 --device cuda --no-mlflow --preprocessing-profile A0_current_baseline --evaluation-track all_period` | `config_seed_via_build_experiment` |
| `3W-1` | `--models random_forest --device cpu --no-mlflow` | `internal_set_global_seed` |
| `3W-2` | `--models convtimenet --max-epochs 3 --batch-size 256 --device cuda --no-mlflow` | `internal_set_global_seed` |
| `CDF-1` | `--models lstm --max-epochs 3 --device cuda --no-mlflow` | `internal_set_global_seed` |

`--results-dir <ATTEMPT_ARTIFACT_ROOT>` is a routing template and is excluded
from both identity hashes.

## Cell identities

| Cell | param_identity | config_hash |
|---|---|---|
| `3W-1` | `sha256:1b84d5164176d62338d596b42f3f35792399d86dd04f559ba4ba3cc1ea614818` | `sha256:01fd7a8564c0915b324c6de91ecb34a4237619bdb37d98c103e3ae1b7c47d5b7` |
| `3W-2` | `sha256:f81bc11f1e26c4c8c837bf65f04a7afdc489990590615e834f0434cc3cbab34d` | `sha256:a936751e5fc8689343dab07a9a4d124b710e631cf2999df886a437b1889ddd78` |
| `CDF-1` | `sha256:c57f19a1fac7c4f720a4e9c8a7ba9ae0adb1c385c040906da79d55eb95454a87` | `sha256:9d9618e903c1f1d2ed8e5310a3a225a13c4c0825777196da145bb977e6142439` |
| `FC-1` | `sha256:24386810989f33bf0c2b2f258a4b1a94e3d7cae7dfcf1f4f43b5921c275fb32f` | `sha256:ef3ab42f7003b20d15af774faadbf7f25a56ed1a123afd5ac8bff0ba0562809b` |
| `FC-2` | `sha256:23e5be0949458d40d8a31018024364eabcad0fb04addfdaa04da6ad0307e6b6a` | `sha256:d8ffb975e54d44d99a6589d1655c8697d99f7b13d51de7af04258ea1fd5df3da` |
| `FC-3` | `sha256:95d45bd99363252b114c46449b86210b32efb2b1833feedd01dff7b9abc45b39` | `sha256:ace717c71c2a8bb8d4a1b1daed420ffe2d53e17ec2ceb829e14d00224baf2cb9` |

## Manifest content hashes

| Family | content_hash | Cells |
|---|---|---|
| `canary_fc` | `sha256:3faaab6c18c1bc2b8a95c2d356b191f15f036917b25240f22111710576f1261e` | 3 |
| `canary_3w` | `sha256:e8d93cd437f07b9850f8f1dd273596cef3c0878a335d47ad1213cbaa26d45f49` | 2 |
| `canary_cdf` | `sha256:f9203da6deae54d912a0b7ef2d945e671d3dbf9b9459c8f344c1bbcdec6dc844` | 1 |

## Cell IDs (verified semantically unchanged)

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
| 4_non_gcp_venue | REJECT | UnsupportedManifestVenueError: execution_contract.venue must be gcp for manifest |
| 5_forged_receipt_match_booleans | REJECT | SchemaValidationError: execution_contract_sha256 does not match execution_contra |
| 6_drifted_sif_runtime_identity | REJECT | SchemaValidationError: environment_contract_sha256 does not match contract |
| 7_quarantined_results_root | REJECT | SchemaValidationError: results_root: results_root is a generic or quarantined hi |
| 8_dataset_fingerprint_mismatch | REJECT | SchemaValidationError: cell dataset_fingerprint must match campaign header |

`m4_launch_authorized=false` · `promotion_allowed=false` · `effective=false`
