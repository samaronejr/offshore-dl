# CI test partitions and lane-local baselines

**Status, 2026-10-05:** The reviewed hosted baseline pair is committed (27 maintained entries at the integration; one declared resolution from the 28-entry base). The full selection and comparator remain unchanged. Separate ownership verdicts derive from that measurement; their protected-check transition is proposed only.
**Campaign posture:** PAUSED; M4 outputs remain `exploratory_pre_gate`; full HPC is no-go; `promotion_allowed=false`.

This document defines execution partitions and independently observable ownership outcomes. Capability, inherited debt, reference agreement and scientific acceptance remain distinct.

## Ownership verdicts from one full measurement

`baseline-vs-head` executes the full existing hosted selection once, retains raw
JUnit/logs/failures/summary/receipt and enforces its unchanged full verdict. An
observational plugin adds a collection sidecar without selecting, marking,
skipping or executing tests. Its inherited PID claim prevents child pytest from
overwriting the parent's output. A separate hash index seals raw files and the
sidecar without altering them.

Three distinct hosted checks download that artifact and derive results without
running pytest or installing packages:

| Check | Obligation and passing meaning |
| --- | --- |
| `engineering-verification` | Current-code/self-contained contracts, including all three real Stage-1 replay identities and checkpoint/RNG negatives. The existing baseline/resolution rules remain authoritative; all 27 maintained failures stay engineering. Reviewed skips remain unmet coverage, and new engineering skips require review. Pass means no new engineering regression, not zero debt or complete coverage. |
| `frozen-reference-agreement` | The unchanged `test_frozen_reference_trace_agreement` assertion against SHA256 `0d1312c2ecbe927580ebf6e76196c3aa0a645e2e89329de755f1c02d0bdf311a`. Mismatch fails this obligation. Pass proves byte agreement, not recovery of original execution/runtime metadata. |
| `asset-backed-scientific-acceptance` | Exact model/data/artifact requirements and scientific assertions, with authenticated identities/runtime/resources. This CPU artifact supplies no independently authenticated acceptance seals or authorization; the derived check reports unmet even if ordinary test results alone pass. Providing such evidence remains a separate scope. |

The tracked [ownership manifest](../tests/partitions/hosted_cpu_ownership.json)
materializes 92 exact assignments with prerequisites, specification basis and
satisfying evidence. Default ownership is engineering. New tests cannot inherit
scientific exemptions through filenames or family prefixes. Non-engineering
ownership requires explicit review. Unknown model markers/fixture requirements
conflict with ownership and fail validation; no mixed module is exempted wholesale.
The 74 guarded cases and 17 observed asset cases are not a complete prerequisite
census of the repository.

The authenticated 7,089-node run partitions into 6,997 engineering, one reference
and 91 scientific identities. The reused proof utility establishes union equality,
empty pairwise intersections, unique assignment and no missing node. All 35 skips
and 19 deselections remain coverage facts, never passes. Retained-artifact exact
deselections come from the already recorded local source collection, explicitly
labelled derived. Future measurements capture identities in the same pytest
process. Passing unittest subtests are accounted separately from selected nodes.

Malformed, missing, truncated or mismatched evidence fails closed. Validation
binds source/tree, ownership/selection hashes, original environment locks, raw
hashes, JUnit identities/counts, failed sets, baseline declarations and completed
producer steps. The expected full-comparator failure is compatible with engineering
pass only after those checks. Unexpected setup/upload failure or cancellation
is not. Derived jobs use `if: always()` after the producer so upstream failure
cannot silently yield a skipped green result. The raw full verdict is preserved.
The locked-job verifier's exception is limited to this exact report-only job,
bounded retrieval/evaluator commands and reviewed action pins; dependency-bearing
test lanes still use the common locked installer.

### Proposed protected-check transition after review

Current main protection requires 29 contexts, app ID 15368, with strict base
freshness. Read-only repository/parent ruleset and effective-rule inventories
were empty on 2026-10-05. **No setting is changed by this patch.**

The exact proposed administrative change replaces the required context
`baseline-vs-head` (app 15368) with `engineering-verification` (same app).
Preserve the other 28 contexts, strict freshness, administrator enforcement,
conversation resolution, review policy, private visibility and every other
protection. `baseline-vs-head` keeps running but would cease blocking source-only
integration after this separately approved transition. This is a gate-role
decision, not a repaired production defect.

The 28 required contexts retained exactly are:

```text
artifact-schemas-forecasting-ganymede
artifact-schemas-forecasting-inner-mongolia
artifact-schemas-forecasting-spe-berg
artifact-schemas-forecasting-volve
artifact-schemas-hpo-prediction-campaign
artifact-schemas-preprocessing
audit-suites / A1
audit-suites / A2
audit-suites / A3
audit-suites / A4
audit-suites / A5
audit-suites / A6
audit-suites / A7
audit-suites / B1
audit-suites / B2
audit-suites / B3
audit-suites / B4
audit-suites / B5
audit-suites / B6
audit-suites / B7
audit-suites / B8
audit-suites / B9
compile-import
contract-scientific
fail-closed-boundaries
hash-determinism
ruff-delta
strict-json
```

Reference claims require passing `frozen-reference-agreement`; scientific claims
require satisfied `asset-backed-scientific-acceptance` with independently
authenticated inputs/runtime/resources. Full acceptance also requires the full
comparator and all applicable skipped/deselected/external obligations to be
satisfied. Existing `contract-scientific` and every other check keep their roles;
that context's name does not establish full asset-backed acceptance. The new
reference/scientific results remain visible and mandatory for their claims while
not blocking source-only integration under the proposed policy. PR #36 remains
draft; activating the transition and merging need separate authorization.

## Non-negotiable boundary

The two partitions are different execution environments and must use different test selections, JUnit artifacts, and failed-node baselines.

| Partition | Required capability | Included scope | Excluded scope | Merge-gate status now |
| --- | --- | --- | --- | --- |
| `hosted-cpu` | GitHub-hosted Linux CPU runner, Python 3.11, no external datasets, no CUDA/Mamba toolchain | Unchanged full selection, including guarded real-weight refusals and unresolved original-input cases; ownership reports distinguish obligations | The Mamba module suites and every test scope listed under “Dataset exclusions” | Committed baseline/resolution rules govern the full comparison; ownership reports do not yet alter its required merge-gate role |
| `gpu-mamba` | NVIDIA GPU, working CUDA runtime, `mamba_ssm==2.3.1`, `causal_conv1d==1.6.2.post1`, and the complete measured GPU lock | The complete FK-MAD and MambaSL module suites | Dataset-backed campaign/integration tests unless data are separately provided and fingerprinted | Self-hosted or local only; not a standard GitHub-hosted runner |

`requirements/gpu.lock.txt` is the exact measured GPU-environment freeze. `requirements/cpu.lock.txt` is only the measured CPU-capable shared subset of that environment; it is **not** a GitHub runner image measurement and cannot serve as item 9 evidence.

## `hosted-cpu` partition

The positive definition is: collect the repository test suite, then remove the capability scopes below before execution. All remaining tests are the hosted CPU candidate partition. Tests that use synthetic temporary files remain included; “dataset-backed” means a test reads one of the external 3W, CDF, Ganymede, SPE Berg, Volve, or Inner Mongolia datasets that are not committed.

### Mamba exclusions

Exclude these modules in full:

- `tests/test_fkmad.py`
- `tests/test_mambasl.py`

The whole-module boundary is intentional. `test_fkmad.py` imports `offshore_dl.models.fkmad` during collection (`tests/test_fkmad.py:9-15`), before its CUDA skip is evaluated (`tests/test_fkmad.py:17-18`). The implementation imports `Mamba` from `mamba_ssm` at module import time (`src/offshore_dl/models/fkmad.py:23-26`). A no-Mamba host therefore cannot safely collect a CPU-only subset of that file.

`test_mambasl.py` also imports the model module and symbols during collection (`tests/test_mambasl.py:28-35`). It defines both a CUDA skip and a Mamba-backend skip (`tests/test_mambasl.py:37-42`), while the implementation probes `mamba_ssm.ops.selective_scan_interface` (`src/offshore_dl/models/mambasl.py:26-31`). Keeping the entire model suite in one capability lane avoids a misleading partial result where helper tests run but the selective-scan model is unavailable.

There are currently no registered `gpu` or `mamba` pytest markers in `pyproject.toml`; the suites use file-local `CUDA_SKIP` and `MAMBA_BACKEND_SKIP` decorators. Until a later source change introduces reviewed markers, workflow wiring must select these two module paths explicitly rather than assuming `-m "not gpu"` exists.

`causal_conv1d` has no direct project import or dedicated test. It is the compiled CUDA companion resolved for the Mamba backend and is exercised indirectly by the two module suites. Its absence is therefore part of the same capability preflight, not a CPU inherited failure.

### Dataset exclusions

Exclude these exact scopes because they read repository-external datasets:

- `tests/test_hpo_artifact_history.py::test_failed_rerun_preserves_existing_legacy_bytes_and_uses_error_sidecar` — all parameterizations.
- `tests/test_hpo_artifact_history.py::test_nonfinite_failed_rerun_preserves_existing_legacy_bytes`.
- `tests/test_hpo_artifact_success_history.py` — the complete module.
- `tests/test_integration.py::TestDataLoaderFactory` — four real-data DataLoader tests. Keep `TestBalancedBatchSampler`, which is synthetic.
- `tests/test_production.py::TestGanymedeOutputNaming` — three nodes whose current selection path reads Ganymede metadata.
- `tests/test_production.py::TestGanymedePerWell` — two real-data integration nodes, even though they already carry a data-availability skip at `tests/test_production.py:940-943`.

This is 19 dataset-backed node instances under the current parameterization: 3 artifact-history nodes, 7 artifact-success-history nodes, 4 DataLoader nodes, and 5 Ganymede production/integration nodes. The atomic-write interruption test in `test_hpo_artifact_history.py` is synthetic and remains in `hosted-cpu`.

The selection must be captured as an explicit, reviewed manifest or equivalent exact `--ignore`/`--deselect` arguments when the workflow is wired. A broad expression such as `-k "not integration"` is insufficient because several data-backed tests do not carry an integration marker and would silently depend on test names.

### Hosted CPU preflight

Before pytest, the hosted lane proves and records:

- Python and pip versions;
- runner OS, architecture, image label, and image version;
- `torch.cuda.is_available() == False`;
- `mamba_ssm` and `causal_conv1d` are absent;
- all six external dataset roots are absent;
- the exact selected-node manifest and its SHA-256;
- the installed-environment freeze and its SHA-256.

If the environment violates the partition—for example, a Mamba import leaks into collection—the lane fails as a partition/setup error. That node must not be added to an inherited-failure file.

## `gpu-mamba` partition

The defined test selection is the complete pair:

```text
tests/test_mambasl.py
tests/test_fkmad.py
```

The capability preflight must succeed before pytest:

1. `torch.cuda.is_available()` is true and the GPU/driver identity is recorded.
2. `import mamba_ssm` succeeds and resolves version `2.3.1`.
3. `from mamba_ssm.ops.selective_scan_interface import selective_scan_fn` succeeds.
4. `import causal_conv1d` succeeds and resolves version `1.6.2.post1`.
5. The installed freeze matches `requirements/gpu.lock.txt` after removing only the lockfile comment header.

Why these modules belong here is source-visible:

- FK-MAD states that all tests require CUDA because `mamba_ssm` has no CPU backend (`tests/test_fkmad.py:1-4`) and applies `CUDA_SKIP` for that reason (`tests/test_fkmad.py:17-18`).
- MambaSL states the same selective-scan CPU limitation (`tests/test_mambasl.py:1-4`) and applies both CUDA and backend guards (`tests/test_mambasl.py:37-42`).

Failure of a capability preflight means “GPU/Mamba environment unavailable,” not a model-test result. On a capable runner, test failures are real `gpu-mamba` lane results and are compared only with a baseline measured for this partition and exact environment.

## Item 10: Mamba failures cannot enter the hosted baseline

**Policy: failures caused by missing `mamba_ssm`, missing `causal_conv1d`, absent CUDA, or collection of the two Mamba module suites MUST NOT be folded into the `hosted-cpu` inherited-failure baseline.**

The current 44-node artifact is only a **provisional environment measurement**. It was measured with Mamba present, from a tree that matched no commit, and must be re-measured from a clean frozen SHA in Phase 2. Importing it wholesale into a no-Mamba hosted lane would silently relabel an environment incompatibility as “inherited.” The comparator would then permit that incompatibility to persist, defeating the no-new-red/no-masked-red rule.

The provisional lineage also has two class snapshots that must not be conflated: the earlier 50-node classification was `(a)=3`, `(b)=18`, `(c)=6`, `(d)=23`; six PyWavelets resolutions led to the later 44-node artifact and `(d)=17`. Neither snapshot is an item 9 hosted-image baseline, and neither is final campaign evidence.

The enforcement rule is:

1. Mamba modules are absent from the hosted selection, so their nodes cannot enter hosted JUnit.
2. Any Mamba-related hosted collection/setup error fails before baseline comparison.
3. Baseline files never grow to absorb a capability error.
4. The GPU lane uses its own selection and baseline; no baseline crosses lanes.

## Item 9: retained original hosted-bootstrap procedure

The following original pre-bootstrap procedure is retained as history. A reviewed
pair now exists at the comparison base; the integration preserves 27 remaining
entries and the exact declared sweep-utils resolution. Current measurements use
normal three-set comparison, not another bootstrap. A local run still cannot be
labelled as a GitHub-hosted image measurement. The manual hosted measurement
workflow produces JUnit, logs, exact failed-node IDs, collection totals,
environment receipt, source/tree identity, runner image/version, Python version,
CPU lock hash and the exact pytest command.

After a valid manual measurement is reviewed, store exactly these two files:

```text
tests/baselines/inherited_failures_hosted_cpu_py311.txt
tests/baselines/inherited_failures_hosted_cpu_py311.md
```

The `.txt` body contains only the sorted failed node IDs from the selected hosted partition. The `.md` companion records the receipt identity, classifies every node, and explains remediation without relabelling capability or collection errors as inheritance.

The PR that first adds the pair must contain exactly `baseline-bootstrap: yes`, must not contain `resolved-nodes:`, and must add both files together. The blocking job then reruns the same hosted partition and requires zero collection errors plus exact measured-set equality with the new `.txt` file. It records `bootstrap_mode=true`, `base_baseline_present=false`, and `head_baseline_present=true`; it does not pretend a base comparison occurred.

After the pair exists at the PR base, bootstrap is disabled. The normal gate fails every node outside the base set and requires `resolved-nodes` to exactly match every measured shrink. Neither the historical local baseline nor the provisional 44/50-node evidence is accepted as the hosted baseline.

Image-version drift creates a new reviewed measurement task; it is not an automatic baseline update. The lane never edits or commits either baseline file.
