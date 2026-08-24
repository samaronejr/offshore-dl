# Governance Review: Issue #17 Final Binding

## Executive Summary

The final operative binding is reproducibly pinned to source commit `e4b03de0a16030eae57e5417e198e860b69341ec` and tree `fea0cf1b31fb1d63e5591df2ef23e859df75d060`, defines exactly six governed cells, and contains strong source, configuration, dataset, environment, and negative-probe integrity controls. However, the cells are bounded-epoch **production benchmark runs**, not legitimate early-CI smoke tests: they lack hard sample caps and per-cell wall-clock limits, one Random Forest cell uses the complete dataset with 500 unlimited-depth trees, and several launchers execute nested cross-validation and held-out scientific evaluation. fileciteturn68file0L2-L2 fileciteturn26file0L2-L2

The binding is currently fail-closed—no M4 cell has been launched, authorization and promotion flags remain false, and downstream HPO/FK-MAD/publication stages are separately controlled—but scientific approval cannot be issued until the smoke-test, metadata-isolation, and artifact-completeness contracts are revised. Issue #17 also requires signatures from named independent human reviewers and explicitly excludes AI-assisted review from satisfying that signature requirement; therefore, this determination must not be recorded as the required human scientific signature. fileciteturn23file0L69-L89

## Technical Evaluation Matrix

| Audit Dimension | Status (PASS / FAIL / REVISION) | Observed Evidence in Issue #17 | Required Mitigation |
|---|---|---|---|
| 1. Bounded Smoke Tests (6 Cells) | **FAIL** | The exact count of six cells is cryptographically bound. Five neural cells specify `max_epochs=3`, but no governed cell declares `N_samples ≤ 100` or a per-cell wall-clock timeout. `3W-1` declares `full_frozen_dataset=true` and no epoch/iteration analogue; its Random Forest configuration uses `n_estimators=500`, `max_depth=null`, and `n_jobs=-1`. The retry state machine increments attempt numbers without a maximum attempt count. fileciteturn68file0L2-L2 fileciteturn56file0L2-L2 fileciteturn26file0L2-L2 fileciteturn50file0L2-L2 | Add immutable `sample_cap`, `iteration_cap`, `timeout_seconds`, and `max_attempts` fields. Enforce `N ≤ 100`, neural epochs `≤ 3`, and a bounded estimator-specific RF budget before execution. |
| 2. Task/Model/Dataset Alignment | **FAIL** | The cells invoke production launchers. Forecasting cells perform temporal holdout, inner cross-validation, full-pool retraining, held-out evaluation, and metric reporting. The 3W path constructs every sample, runs five-fold inner CV, retrains on the full train pool, and reports accuracy/F1. CDF performs temporal holdout plus three-fold SlidingWindowCV. These are scientific evaluations, not minimal tensor-shape/loss/autograd checks. fileciteturn35file0L2-L2 fileciteturn33file0L2-L2 fileciteturn38file0L2-L2 | Introduce a dedicated six-cell smoke entrypoint operating on canonical toy slices and testing only data loading, tensor alignment, forward pass, finite loss, backward pass, gradient creation, optimizer step, serialization, and scikit-learn fit/predict mechanics. |
| 3. Smoke vs. Eval Disambiguation | **REVISION** | Partial safeguards exist: the families are named `canary_*`, the manifest note says the material is a candidate dry run rather than an authorized M4 campaign, MLflow is disabled in the bound arguments, and promotion remains false. However, neither the manifest cell schema nor forecasting campaign metadata defines the mandatory immutable `functional_smoke_test_only` classification. Outputs use normal scientific result schemas and contain test/CV metrics. fileciteturn67file0L2-L2 fileciteturn65file0L2-L2 fileciteturn66file0L2-L2 fileciteturn57file0L2-L2 | Add a typed, hash-bound purpose field and require it in manifests, execution receipts, logs, checkpoints, and output payloads. All leaderboard, model-card, HPO-summary, claim, and publication consumers must reject that value programmatically. |
| 4. Artifact Completeness Gating | **REVISION** | The validators deliberately avoid accuracy or loss **thresholds**, rankings, model comparison, and promotion decisions. Nevertheless, they require scientific metric structures: 3W requires finite accuracy and macro-F1, CDF recomputes anomaly metrics, and forecasting requires successful test metrics and CV/held-out evidence. The six governed artifact paths are result JSON files; serialized weights, a dedicated structured execution log, and an environment manifest are not members of the per-cell artifact contract. fileciteturn25file0L2-L2 fileciteturn54file0L2-L2 fileciteturn55file0L2-L2 | Define a binary smoke artifact bundle consisting of nonempty serialized weights, strict structured log, environment/provenance receipt, smoke-purpose tag, and completion receipt. Metrics must be absent or explicitly ignored by gate verdict logic. |
| 5. Isolation of Downstream Gates | **PASS** | The binding explicitly excludes Stage-1/Optuna HPO, alleged Stage-2 or ensemble execution, forecasting aggregation, FK-MAD multi-seed confirmation, and promotion validators. M4 authorization and promotion remain false, independent engineering and scientific human approvals are required, and the separate HPO/publication path requires actual, claim-grade, promotable evidence bound to repository identity, benchmark witness, selected configuration, and held-out identities. fileciteturn59file0L2-L2 fileciteturn62file0L2-L2 fileciteturn23file0L69-L89 | None for the logical separation itself. Preserve it and add explicit negative tests proving that a smoke-tagged artifact cannot enter any downstream gate. |

## Detailed Technical Analysis

### Smoke Test Execution Bounds

The binding correctly identifies exactly six run cells:

| Cell | Governed run | Existing bounds | Noncompliant exposure |
|---|---|---|---|
| `FC-1` | Ganymede LSTM, horizon 7, multi-well | Seed 42, one model/horizon/mode, `max_epochs=3`, MLflow disabled | No sample cap and no wall-clock timeout; the launcher performs temporal holdout, inner three-fold CV, full-pool retraining, and held-out evaluation. fileciteturn73file0L2-L2 fileciteturn35file0L2-L2 |
| `FC-2` | Ganymede LSTM, horizon 7, well `49/22-Z01Z` | Seed 42, selected well, `max_epochs=3`, MLflow disabled | No maximum number of windows or batches and no wall-clock timeout; still uses the production nested-evaluation path. fileciteturn73file0L2-L2 fileciteturn35file0L2-L2 |
| `FC-3` | Volve LSTM, horizon 7, multi-well | Seed 42, one model/horizon/mode, `max_epochs=3`, MLflow disabled | No sample cap or timeout; production holdout, cross-validation, retraining, and test-metric reporting remain active. fileciteturn57file0L2-L2 fileciteturn37file0L2-L2 |
| `3W-1` | 3W Random Forest classification | Seed 42, CPU, HPO disabled, MLflow disabled | `full_frozen_dataset=true`; all samples are materialized; five CV fits plus full-pool retraining are performed; configuration uses 500 estimators, unlimited depth, and all CPU cores. No timeout is bound. fileciteturn56file0L2-L2 fileciteturn34file0L2-L2 fileciteturn33file0L2-L2 fileciteturn26file0L2-L2 |
| `3W-2` | 3W ConvTimeNet classification | Seed 42, `max_epochs=3`, batch size 256, MLflow disabled | `full_frozen_dataset=true`; the complete 3W feature dataset is loaded and subjected to nested evaluation. No sample or wall-clock cap is present. fileciteturn56file0L2-L2 fileciteturn32file0L2-L2 |
| `CDF-1` | CDF LSTM anomaly reconstruction | Seed 42, `max_epochs=3`, batch size 32, MLflow disabled | `full_frozen_dataset=true`; temporal holdout and three-fold SlidingWindowCV execute over the complete CDF dataset. No wall-clock timeout is bound. fileciteturn73file0L2-L2 fileciteturn38file0L2-L2 |

The launcher-contract tests confirm that the bound options genuinely exist, which is a useful anti-fiction control. However, the declared option sets for the 3W and CDF launchers contain no sample-limit or timeout option, and the manifest’s closed cell schema has no field for either control. Consequently, a reviewer cannot reconstruct or enforce `N_samples ≤ 100` or a maximum execution duration from the immutable authority. fileciteturn64file0L2-L2 fileciteturn65file0L2-L2

The campaign implementation does not expose an observed automatic retry loop. Nevertheless, `CampaignManifest.retry()` authorizes another attempt by setting `attempt_number = latest_number + 1` without checking a maximum. Repeated controller invocations can therefore create an unbounded sequence of attempts. A hash-bound `max_attempts` value must be included in the campaign authority, with attempts above the limit rejected before planning or scheduler submission. fileciteturn50file0L2-L2

**Required bounded execution contract**

```yaml
smoke_budget:
  artifact_purpose: functional_smoke_test_only
  sample_cap: 100
  max_epochs: 3
  max_batches_per_epoch: 2
  estimator_fit_cap: 20
  timeout_seconds: 300
  max_attempts: 2
```

For the Random Forest cell, an estimator-specific budget should replace the nonexistent `max_iter` concept: for example, `n_estimators ≤ 20`, finite `max_depth`, `n_jobs=1`, and `N_samples ≤ 100`. Every field must participate in the manifest content hash, parameter identity, execution receipt, and pre-execution validation.

### Disambiguation and Metadata Tagging

The existing system has meaningful partial isolation:

- Canary cells use distinct manifest families: `canary_fc`, `canary_3w`, and `canary_cdf`.
- The final manifest is marked as a candidate dry run and not an authorized M4 campaign.
- The bound commands disable MLflow.
- `effective`, `m4_authorized`, `m4_launch_authorized`, and `promotion_allowed` remain false.
- The stored manifests are inert evidence copies rather than active campaign authorities. fileciteturn67file0L2-L2 fileciteturn57file0L2-L2

Those controls reduce accidental publication, but they do not implement the mandatory immutable semantic classification. The closed manifest cell schema contains source identity, dataset/model/task identity, hashes, artifact path, and validator—but no `artifact_purpose`, `claim_eligible`, or equivalent field. Forecasting campaign metadata similarly carries campaign/profile/evaluation-track fields without a smoke-only purpose classification. fileciteturn65file0L2-L2 fileciteturn66file0L2-L2

This matters because the generated payloads are ordinary benchmark result documents containing held-out test metrics, CV aggregates, predictions, probabilities, and split metadata. A downstream consumer that sees only a valid result schema cannot reliably distinguish a three-epoch canary from a claim-grade evaluation unless it separately reconstructs campaign context. fileciteturn33file0L2-L2 fileciteturn35file0L2-L2

The revised contract should require all of the following, with exact equality rather than free-text matching:

```json
{
  "artifact_purpose": "functional_smoke_test_only",
  "claim_eligible": false,
  "leaderboard_eligible": false,
  "model_card_eligible": false,
  "publication_eligible": false
}
```

The same values must be present and hash-bound in:

1. The campaign header and each cell.
2. The execution receipt and validator receipt.
3. The serialized checkpoint metadata.
4. The structured execution log.
5. The final result JSON.
6. Every artifact index or registry record.

Leaderboard, model-card, HPO-summary, aggregation, FK-MAD, and publication consumers must fail closed when `artifact_purpose == functional_smoke_test_only` or when the field is absent.

### Artifact Completeness Verification

The validator implementation deserves partial credit. Its stated intent is structural completeness; it contains no minimum accuracy, maximum loss, “must improve over baseline,” ranking, comparison, or promotion threshold. Therefore, an arbitrarily poor but finite result can satisfy the current validator, and metric **magnitude** is not used to select or promote a model. fileciteturn25file0L2-L2

The validator is nevertheless not metric-independent:

- The 3W validator requires nonempty `test_metrics` and finite `accuracy` and `f1_macro`.
- It requires CV aggregate and per-fold metric structures.
- The CDF validator recomputes anomaly metrics and requires exact equality with the submitted metric payload.
- The forecasting validator requires successful test metrics, positive train/test counts, held-out evidence, and either complete CV evidence or an alternative complete-result structure. fileciteturn25file0L2-L2 fileciteturn54file0L2-L2

These checks are defensible for scientific result validation, but they are inappropriate as the decisive signal for an early functional smoke gate. The gate should instead answer only:

> Did the bounded process execute correctly and produce the required structurally valid artifacts under the frozen environment?

The six governed artifact paths are all result JSON documents. The per-cell expected artifact contract does not require:

- Serialized model weights such as `.pt`, `.safetensors`, `.joblib`, or `.onnx`.
- A dedicated structured execution log.
- A per-cell environment manifest or execution-receipt reference.
- A smoke-purpose metadata record.
- A completion marker containing the child-process exit code. fileciteturn55file0L2-L2 fileciteturn68file0L2-L2

Environment identity is strongly handled elsewhere in the campaign layer: the manifest contains frozen environment and execution contracts, and the worker verifies execution-receipt identity and environment consistency before artifact publication. That is a sound provenance control, but it is not currently part of the per-cell artifact-completeness validator required by this review. fileciteturn67file0L2-L2 fileciteturn48file0L2-L2

Failure propagation also needs correction. The CDF launcher catches model exceptions, records an `"error"` status in its summary, and proceeds without an explicit non-zero termination at the end of `main()`. Thus, process exit success can diverge from cell success unless an external controller reliably detects the missing expected result. fileciteturn39file0L2-L2

A compliant smoke validator should use a bundle such as:

```text
attempt/
├── artifacts/
│   ├── model.pt              # or model.joblib for sklearn
│   └── smoke_result.json
├── logs/
│   └── execution.jsonl
├── metadata/
│   └── environment.json
└── receipts/
    ├── execution.json
    └── validator.json
```

Approval must be a binary conjunction:

```text
child exit code == 0
AND required files exist
AND every required file is nonempty
AND schemas validate
AND hashes match receipts
AND artifact_purpose == functional_smoke_test_only
AND frozen source/environment identities match
```

Accuracy, F1, MAE, loss reduction, R², or anomaly-score quality must not change the gate verdict. A negative test should demonstrate that two structurally identical bundles—one with excellent metrics and one with intentionally poor metrics—receive the same gate decision.

Because Issue #17 records that no M4 cell has yet been launched, this audit evaluates validator and contract logic rather than six completed runtime artifact bundles. Final human approval must also inspect actual artifacts generated by the revised bounded smoke run. fileciteturn23file0L69-L89

### Downstream Milestone Decoupling

The downstream separation is the strongest scientific-governance component of the binding. The authoritative plan expressly excludes:

- 3W Stage-1 and Optuna HPO.
- Any alleged Stage-2 or 3W ensemble run.
- Forecasting aggregation.
- `fkmad_confirm`.
- FK-MAD multi-seed confirmation.
- Any promotion validator.

It also states that the six-cell order is operational rather than a scientific dependency and that FK-MAD confirmation remains separately gated. fileciteturn59file0L2-L2

The separate claim/publication implementation additionally requires clean repository identity and rejects evidence that is not actual, claim-grade, and promotable. It binds publication candidates to the benchmark witness, dataset and split fingerprints, selected HPO configuration, fold identities, and held-out identities. This prevents a canary merely passing M4 from automatically becoming claim-grade scientific evidence. fileciteturn62file0L2-L2

Issue #17 further leaves M4 in governance hold until two named, independent human reviewers provide engineering and scientific approvals. Therefore, early gate completion is not currently sufficient to authorize HPO, aggregation, FK-MAD confirmation, promotion, or publication. fileciteturn23file0L69-L89

The remaining improvement is defensive: add executable negative tests proving that a smoke-tagged artifact cannot satisfy the downstream HPO summary, ensemble member, claim-grade, model-card, or publication schemas.

## Binding Determination

**DECISION: REQUEST REVISIONS**

The current binding must remain `M4_HOLD`; the scientific approval signature must not be added. Exactly six immutable cells and strong provenance controls are present, but two audit dimensions meet explicit automatic-failure conditions and two additional dimensions require material contract changes before execution:

- Full or effectively uncapped datasets are permitted.
- No per-cell wall-clock limit is part of the immutable authority.
- The Random Forest computation is unsuitable for a lightweight smoke gate.
- The launchers perform nested scientific evaluation rather than minimal pipeline verification.
- The mandatory `functional_smoke_test_only` classification is absent.
- The artifact validator does not require weights, structured logs, and per-cell environment metadata.
- Failure-to-exit-nonzero behavior is not consistently guaranteed.

The fail-closed state prevents these deficiencies from becoming an immediate unsafe launch, making revision preferable to outright rejection.

### Mandatory Action Items

1. **Extend the immutable manifest schema.** Add required, closed-schema fields for `artifact_purpose`, `sample_cap`, `max_epochs` or estimator-specific iteration budget, `max_batches_per_epoch`, `timeout_seconds`, and `max_attempts`. Include all fields in the cell identity and content hash.

2. **Create dedicated smoke launchers.** Do not invoke `run_production_ganymede.py`, `run_production_volve.py`, `run_production_3w_features.py`, or `run_production_cdf.py` directly for M4. The smoke entrypoint must use deterministic canonical slices of no more than 100 samples.

3. **Reduce every cell to mechanics-only validation.** Neural cells should execute a bounded forward pass, scalar loss computation, `backward()`, finite-gradient check, one optimizer step, inference-shape check, and checkpoint serialization. The scikit-learn cell should perform bounded fit/predict/probability-shape checks without cross-validation or held-out scientific evaluation.

4. **Bound Random Forest computation explicitly.** Use, at minimum, `n_estimators ≤ 20`, finite `max_depth`, `n_jobs=1`, and `N_samples ≤ 100`, or select a lightweight estimator with an enforceable `max_iter ≤ 20`.

5. **Implement hard wall-clock termination.** Enforce the same timeout at manifest validation, subprocess supervision, and scheduler/workflow levels. Timeout expiration must kill the entire process group, mark the attempt `failed_execution`, and return non-zero.

6. **Cap retries.** Add a manifest-bound `max_attempts` value and reject any retry that would exceed it. No automatic retry may dynamically enlarge budgets or alter sample selection.

7. **Introduce immutable smoke-only tagging.** Require the exact value `functional_smoke_test_only` in manifests, receipts, logs, checkpoints, results, and artifact registry entries.

8. **Block downstream ingestion programmatically.** Add fail-closed checks in leaderboard, model-card, HPO-summary, aggregate-ranking, ensemble, FK-MAD, dissertation/publication, and claim-grade consumers. Missing purpose metadata must also be rejected.

9. **Replace the gate artifact contract.** Require serialized weights, strict structured execution logs, environment/provenance metadata, execution receipt, validator receipt, and SHA-256 hashes. Metric payloads must be optional diagnostics and ignored by the binary gate decision.

10. **Correct exit-code propagation.** Any failed cell, missing file, empty file, schema error, timeout, or receipt mismatch must produce a non-zero gate process exit. Catch-and-continue launchers must not be used as the authoritative gate command.

11. **Add non-vacuity and mutation tests.** Required cases include a seventh cell, `N=101`, epoch count `4`, RF estimator count above the cap, missing timeout, expired timeout, retry above the cap, wrong or absent smoke tag, missing checkpoint, empty log, environment mismatch, and attempted publication of smoke-tagged output.

12. **Rerun the six-cell gate and obtain eligible human review.** Only after the revised runtime bundles and negative tests pass should the two independent named human reviewers evaluate and sign the exact frozen commit/tree. This AI-assisted report is not an eligible Issue #17 signature.

## Technical Gate Verification Matrix and Decision Criteria

| Audit Dimension | Required Verification Artifacts | Technical Validation Method | Disqualifying Conditions (Automatic Failure) | Gate Decision Action |
|---|---|---|---|---|
| 1. Bounded Smoke Tests (6 Cells) | Six-cell manifest; hash-bound sample, iteration, timeout, and retry budgets; launcher command vectors; timeout receipts. | Reconstruct all six identities; statically inspect launchers; execute boundary mutations at `N=100/101`, epochs `3/4`, estimator budget at/above limit; force timeout and excess retry. | Cell count other than six; missing budget; full-dataset iteration; RF 500-tree/unlimited-depth configuration; absent timeout; attempt above retry cap. | **BLOCKED.** Do not create execution authority until all bounds are enforced in code and schema. |
| 2. Task / Model / Dataset Alignment | Canonical toy-slice definitions; mini-batch loaders; lightweight model specifications; mechanics-only assertions. | Trace the complete call graph and prove that only bounded forward/loss/backward/fit/predict operations execute. Inspect that no CV, ranking, held-out benchmark, or full retraining path is reachable. | Production benchmark launcher; complete dataset loading; nested CV; full-pool retraining; performance-oriented test evaluation; oversized model configuration. | **BLOCKED.** Replace production calls with dedicated smoke paths. |
| 3. Smoke vs. Eval Disambiguation | Manifest purpose field; output/checkpoint/log purpose fields; downstream consumer policies; rejection-test receipts. | Trace `functional_smoke_test_only` from manifest creation through artifact publication and attempt ingestion into every scientific consumer. | Missing or inconsistent tag; tag removable without changing hashes; any leaderboard/model-card/publication consumer accepts a smoke artifact. | **BLOCKED PENDING REVISION.** Approve only after end-to-end tag propagation and denial tests pass. |
| 4. Artifact Completeness Validation | Model weights; strict execution log; environment manifest; execution and validator receipts; artifact hashes; recorded child exit code. | Delete, empty, corrupt, or substitute each artifact in turn. Mutate metric magnitudes independently and prove the gate verdict does not change while structural mutations fail. | Accuracy/loss threshold; missing weight file; empty log; absent environment receipt; stale artifact accepted; child non-zero exit converted to gate success. | **BLOCKED PENDING REVISION.** Replace metric-bearing scientific validation with binary bundle completeness. |
| 5. Decoupling Downstream Gates | Explicit exclusion policy; distinct campaign families; independent trigger definitions; human approval records; HPO/FK-MAD/publication validators. | Attempt automatic transition from smoke completion to HPO, aggregation, FK-MAD, promotion, and publication. Require separate authority and claim-grade evidence for each. | Smoke completion automatically starts HPO or aggregation; smoke output becomes claim-grade; promotion without independent signatures; publication without witness/config provenance. | **PASS — RETAIN.** Add negative trigger tests and preserve the current human-signature hold. |

## Governance Synthesis and Operational Outlook

Issue #17 demonstrates substantial maturity in provenance governance. The exact six-cell topology is frozen; parameter and configuration identities are hash-bound; dataset fingerprints and read-only closure are recorded; environment and execution contracts are present; source/tree drift and dirty-worktree conditions fail closed; and M4 authorization remains false. These are valuable foundations for deterministic scientific operations. fileciteturn55file0L2-L2 fileciteturn57file0L2-L2

The principal defect is semantic rather than cryptographic: the current design treats shortened production evaluations as smoke tests. Limiting training to three epochs does not, by itself, create a legitimate smoke test when the implementation still loads production datasets, performs cross-validation, retrains on full pools, computes held-out metrics, and permits execution without a cell-specific time or sample budget.

After implementing the mandatory revisions, the M4 gate should become a small, deterministic proof that the software and environment can execute the essential ML mechanics—not evidence that any model is accurate, competitive, statistically confirmed, or publication-ready. HPO, aggregate ranking, FK-MAD confirmation, and scientific claims should continue to use the repository’s distinct claim-grade and human-governed pathways.
