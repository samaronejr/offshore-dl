# Local consolidation review package

**Current checkpoint: CI ownership migration, 2026-10-05.** Executable
revision `b323e06e36256ea47391dd089cbd53e0bb691e01`, tree
`a7378eec07e1f8047476df63d16ff1483f049207`, descends from published
`195611c4a42b5bde12092418e75c0db3fd013070`. The same full hosted measurement
and `baseline-vs-head` verdict remain intact. Three independently named checks
derive engineering, reference and scientific outcomes from that one measurement.
Engineering success establishes source-integration evidence, not full scientific
acceptance. PR #36 remains draft/private; branch protection is unchanged.

Authenticated [run 37257268554, attempt 1](https://github.com/samaronejr/offshore-dl/actions/runs/37257268554)
at `195611c4` has **7,089 selected / 6,935 passed / 119 non-successful /
35 skipped / zero collection errors**, and 19 deselections. Artifact
`11326042116` has ZIP SHA256
`bc1534d3cef84f780b14f1f67f2bea269aab829b689c795aac0f437029a6e466`.
Original ZIP and all 19 member bytes remain unchanged. All three actual Stage-1
replay bodies, both repaired TiRex nodes and the declared sweep resolution passed.
**Same-runtime replay passed in this hosted execution; frozen-reference agreement
failed.** Expected trace digest remains
`0d1312c2ecbe927580ebf6e76196c3aa0a645e2e89329de755f1c02d0bdf311a`;
actual is `f0ad8f82d3366ff2136b7b0979fd37821cbf0e11b40d59a9042fa1f859e86cb4`.
Obligation B is closed only for that revision/runtime; no numerical mechanism
or missing original runtime metadata is recovered.

| Retained measurement ownership | Exact derived result |
| --- | --- |
| Engineering | 6,997 nodes: 6,935 executed passes, all 27 maintained failures and all 35 skips. Pass under no-new-regression rules, with debt visible and coverage incomplete. |
| Reference | One exact node; failed obligation A. |
| Scientific | 91 exact nodes: 74 real-weight policy refusals and 17 inspected original-data/artifact failures. Prerequisites and acceptance remain unmet. |
| Original full comparator | Still fails with 92 unbaselined requirements. Pure recomputation gives byte-identical verdict JSON. |

The manifest records every non-engineering assignment's prerequisites, reason,
specification basis and satisfying evidence. The 74+17 set is bounded, not a
repository-wide prerequisite census. All 7,089 identities have exactly one owner;
the reused partition utility proves union equality and disjointness with no
missing/duplicate assignment. All 35 skips stay engineering coverage facts,
not exemptions or passes: five environment gaps and 30 data-backed/fake-model
or mixed M4 contracts. The exact 19 deselections are derived from the prior
source-bound local collection, not relabelled as recovered hosted output.
New tests default to engineering; unknown model requirements, broad/ambiguous
ownership, invalid evidence and unreviewed engineering skips fail validation.
Baseline skips/missing executions never count as resolution.

Fresh **collection only** at `b323e06e` contains 7,165 selected identities,
all prior 7,089 plus 76 engineering policy/observer/installer-contract instances,
with the same 19 deselections, zero collection errors and 74 model requirements.
No second full execution, replay training or numerical probe produced the policy
results. **258 focused checks pass**, including malformed/truncated/wrong-source
inputs, false ownership/resolution/acceptance, upstream cancellation or failed
setup/upload, child isolation and existing unauthorized model-loading boundaries.
An initial command used a nonexistent test path; the next attempt retained
249 passes and three wiring failures before their correction. All attempts remain.

Scope Ruff 0.16.3 is clean; unchanged main-relative accounting is **zero introduced /
136 inherited / 31 resolved**. Typing exits 1 with **six inherited errors /
503 warnings / zero introduced errors**, verified against starting utility bytes
under the same interpreter. No baseline or typing debt is repaired. Both baseline
files, original selection/locks/guards/Stage-1 tests/sampler sources remain unchanged.
New report-only jobs use no package installation or test execution. Required
producer outcomes and input/source/manifest/hash bindings must agree even after
the expected full-verdict failure; absent or inconsistent evidence cannot go green.

Detailed local receipts are under `.omo/evidence/consolidation-ci-ownership-20261005/`;
this tracked summary does not publish originals or inputs. New hosted derived
results remain pending publication at this record's cutoff. See
[implemented ownership and the exact administrative proposal](../ci-partitions.md#ownership-verdicts-from-one-full-measurement).
Only the proposed substitution of `engineering-verification` for
`baseline-vs-head`'s required merge-gate role remains subject to separate approval;
all 28 other checks/protections stay unchanged. Full/reference/scientific results
and applicable coverage/resource obligations remain necessary for their claims.
Eight original-input gates, task-13, asset/model authorization, checkpoint 9 and
deferred lifecycle/scientific/retirement requirements remain open. No merge
acceptance follows from this migration.

**Dated local checkpoint: limited Stage-1 test-contract amendment.** Starting
publication is `c67ce99e84c8fb2d047988eb811bb52d89a83cdc`, tree
`ec9c61bf10968f33c43f5cc269b2a3cf7f71e466`, on the existing private draft
PR #36. The approved split retains two separately observable requirements
in the existing full selection: **frozen-reference agreement** of newly
produced full trace bytes with unchanged historical digest
`0d1312c2ecbe927580ebf6e76196c3aa0a645e2e89329de755f1c02d0bdf311a`,
and **same-runtime interruption/resumption correctness** from independently
executed real tiny-fixture runs. Byte agreement does not recover the original
execution or missing runtime metadata; same-runtime agreement alone does
not establish scientific correctness. A reference mismatch must remain a
failing required test while permitting the three replay bodies to execute.
Existing assertions, scientific/lifecycle invariants and checkpoint/RNG
negatives stay required. No broader CI partition or failure-baseline change
is included. Executable checkpoint
`3654d5c0d03fc71e402479751073a510844e40e5`, tree
`37d8cd911d1c38306ef25eaf26b037a70717edc9`, implements this test-only
amendment. Local frozen-reference agreement and all three real replay
scenarios pass separately. New hosted outcomes remain unverified at this
record's cutoff. See the [amendment checkpoint](consolidation-record.md#stage-1-required-reference-and-replay-obligations).

## Required Stage-1 obligations after the amendment

The former module-scoped `plain` fixture performed a real uninterrupted
run and asserted its full-trace digest before any replay body could run.
It now shares only a successful real execution and immutable retained trace
bytes through `uninterrupted_plain`. Each replay case parses its own reference
object; each resumed execution retains a separate output root.

| Obligation | Required node after the amendment | Local actual result |
| --- | --- | --- |
| A: unchanged frozen full-trace digest | `tests/test_stage1_trial_segments.py::test_frozen_reference_trace_agreement` | Passed; full-trace SHA256 equals `0d1312c2ecbe927580ebf6e76196c3aa0a645e2e89329de755f1c02d0bdf311a` |
| B: segmented/SIGKILL exact replay | `tests/test_stage1_trial_segments.py::test_a_b_multisegment_and_sigkill` | Passed with the original body and interruption boundaries |
| B: tell/checkpoint crash exact replay | `tests/test_stage1_trial_segments.py::test_c_tell_checkpoint_crash` | Passed with the original body and exit-86 boundary |
| B: pruning/last-fold/completed-rerun exact replay | `tests/test_stage1_trial_segments.py::test_d_pruned_resume_and_l_last_fold` | Passed with the original body and lifecycle assertions |

The three replay bodies, canonical comparison, diagnostic helper and existing
lifecycle/negative bodies are AST-identical to `c67ce99`. The new required
historical test keeps exact equality and the old diagnostic bytes. A digest
mismatch fails that test rather than preventing the replay bodies from
executing; it is not an inherited failure and has no baseline entry.

Local selections are reported separately: **42 focused contracts**, **16
actual Stage-1 cases**, **81 checkpoint/RNG cases**, and **74 selector/policy
cases** pass. The 16 include the new historical node and the three original
real replay nodes. The contract selection includes 24 mutations through
the original replay assertion bodies, including one binary64 representable
step, and a synthetic child JUnit with one deliberate historical failure
and three replay passes. Synthetic dependency sentinels do not substitute
for the actual tiny-model CPU execution.

The first selector/policy attempt retained 72 passes and two failures caused
by nested owned pytest output roots inheriting the integration's project
root. Its unchanged 74 cases pass with outputs in the newly owned
`/home/samarone/Documents/offshore-dl-stage1-contract-verification-20261005`.
No parser, assertion, timeout or selection was changed. Local collection
under the existing hosted rules is 7,059 to 7,089 selected, with exactly one
historical node and 29 contract instances added, no node removed, 19 existing
deselections and zero collection errors. The independently maintained
artifact-schema shard family remains 685. Original 27 failure-baseline
entries and the one sweep-utils resolved-node declaration remain unchanged.

Ruff 0.16.3 reports zero introduced diagnostics under the unchanged
main-relative algorithm against `3d2cee59`: 136 inherited, 31 resolved.
Scoped Ruff including unused-suppression checks is clean; scoped typing
reports zero errors and 358 warnings with exit 1. No new suppression or
typing cleanup is included. Receipts and source hashes are retained under
`.omo/evidence/consolidation-stage1-contract-amendment-20261005/`; publication
of this tracked summary does not include that operational evidence.

Completed hosted run `37242694545`, attempt 1, at `c67ce99` remains a separate
receipt: **6,903 passes / 121 non-successful nodes / 35 skips / zero collection
errors** (44 JUnit failures, 77 errors). Its three original Stage-1 nodes
remain setup errors in that receipt; the two repaired TiRex nodes and the
declared sweep resolution passed. Those old errors are not relabelled by
this amendment. Its original artifact `11320138492` has GitHub-matching ZIP
SHA256 `3eef3a4a787775e598c7f215811f974241067e6693f3eef2d55deb7e76e5c48f`.

Accepted paired diagnosis localizes the first returned-parameter discrepancy
to equal-input NumPy `exp`. The environmental mechanism remains unknown.
No production arithmetic is repaired or forced to workstation bytes.
The original local execution metadata was not recovered; exact fresh
observation-payload reproduction is a separate provenance claim. Local
same-runtime agreement does not establish hosted replay or scientific
correctness. Full selection still requires both obligations. The ownership
proposal was subsequently approved and implemented above; its administrative
protected-check transition remains proposal-only. The 74 policy
refusals, external assets, eight original-input gates, task-13 distribution,
checkpoint 9 and deferred lifecycle/scientific acceptance remain open.

The accepted local environment and forecasting source/synthetic checkpoint are
preserved. This finalization recovered and verified twelve additional
original-input cases and measured the final integrated sources against the
existing baseline. **Full historical forecasting validation, hosted CI and
complete repository consolidation remain unaccepted. Merge readiness is held.**

The later [CI execution-safety amendment](#automatic-ci-execution-safety-amendment)
is verified separately. It preserves automatic test selection and refuses
unauthorized real weights before loading. The publication descendant includes
executable CI/test changes; its earlier scientific receipts are not renamed.

**Earlier local checkpoint: sampler diagnosis and supplemental replay.**
Executable source `f47213f55e1997478c717683a5511b7ce6c5fc05`, tree
`a5c567c1c79db857bb11901211e60b5c5b1e366e`, descends from the accepted
published `7671bfadf9664e6247309809e49eb3bda9fb80fd` without rewriting it.
The reduced ordinary-TPE probe matches all 90 local parameters and the
authenticated current tiny-fixture endpoint RNG states. Three supplemental
same-runtime interruption scenarios pass. **The hosted numerical cause and
the original three frozen-oracle cases remain unresolved.** The full
[six-difference table and receipts](consolidation-record.md#stage-1-sampler-diagnosis-and-supplemental-replay-2026-10-04)
separate direct observations, reconstructed state and acceptance claims.

**Earlier publication hold:** protected run `37229738932`, attempt 1, at
`7671bfad` was `in_progress` at the one status read, `2026-10-04T20:18:34Z`.
Its completed originals have not been retained in this checkpoint. These
commits and the bounded hosted diagnostic step remain local; there is no
push, PR body update, cancellation, dispatch, rerun or background-completion
claim. The last verified publication remains private draft PR #36 at
`7671bfad`. Accepted lint disposition remains 135 repaired / 273 excepted /
zero unresolved additions; this pass does not reopen those findings.

**Earlier: focused failure repair and lint disposition**, continuing existing
draft [PR #36](https://github.com/samaronejr/offshore-dl/pull/36) from
`99c603294e5b645d9859ecf5d5894991e2cb4ee6`. Source checkpoint
`3cab3e0a3397bc6f8d0f5173b2aeaf662d1ce59a`, tree
`b5d7706cbe4d4c364a5a669963381ebc7ca5dd84`, repairs the two TiRex
shared-process fixture failures, declares one proved baseline resolution and
records 273 justified lint exceptions. **Three Ruff additions and three
unexplained hosted Stage-1 mismatches remain. Merge readiness is held.**
The four hosted verification packages are installed and the shard count is
685; those earlier prerequisites are resolved. Publication of this bounded
descendant is authorized, with new hosted results observed separately.

Detailed earlier checkpoints remain in
[consolidation-record.md](consolidation-record.md). The new
[tracked source map](../consolidation-source-map.json) contains exact donor and
integrated identities, recovered input hashes and required historical objects.
The separately approved [verification-only extension](consolidation-verification-proposal.md)
is now implemented using its exact four wheel identities. Original CPU/GPU
execution locks and production pins remain unchanged. The proposal's earlier
separate-job design and commands are explicitly retained as superseded history.

## Earlier sampler-only diagnosis and supplemental replay checkpoint

The preserved completed hosted artifact is run `37219697853`, attempt 1,
source `ecf387a8618a2d3f255de72d5208f0ff09918873`, tree
`4c2b33e6fcfbc216e5dc74a061a09b6abe857b8c`, artifact `11312129128`.
Its original ZIP SHA256
`efab8c79d56a5bfd32875f8f7c5cdfc057b00fb9cb2e1f9601126657d1957a8d`
matches GitHub metadata and remains unchanged, as do its members, exports and
derived comparison. It records **6,868 passes / 121 non-successful nodes /
35 skips / zero collection errors**: 74 policy refusals, 27 recorded baseline
failures, 17 asset cases and three Stage-1 frozen-plain-fixture setup errors.
The two TiRex nodes and the declared sweep baseline-resolution node passed.
These outcomes belong to `ecf387a`, separately from the old 6,861-pass run
at `99c6032` and the still-unresolved protected run at `7671bfad`.

Six parameter differences are 1, 32, 9, 1, 1 and 1 ULP in trial order
11/lr, 15/dropout, 19/lr, 20/dropout, 28/lr and 29/dropout. Their original
decimal values, binary64 hex, absolute/relative differences and distribution/
suggestion order are in the record. The first actual artifact-content
difference is `/11/params/lr`; the original scientific nested projection
matches, while five measured wall-time fields differ separately.

[The reduced probe](../../scripts/ci/stage1_sampler_probe.py) uses installed
Optuna 4.9.0, NumPy 2.3.5, ordinary `TPESampler(seed=42)` and the actual
MedianPruner/defaults. [Its transcript](../../tests/stage1_fixture/sampler_history.json)
is a derived diagnostic input, not a historical artifact or replacement
objective. Full native sequential replay reproduces the recorded intermediate
observations, pruning, terminal states, suggestion order and all 90 parameter
bits. It does not insert completed trials and reseed. Instrumented and
unwrapped outputs and both RNGs agree; current local pre-persistence returns,
SQLite persistence/reopen and JSON round trips preserve all parameter bits.
Both final RNG states also equal an authenticated newly owned tiny-fixture
checkpoint. Historical RNG state is not authenticated, and old hosted
pre-persistence returns were not exported.

[Private observation](../../scripts/ci/_stage1_sampler_observation.py) records
4,978 events: RNG state/draw order, distribution transformations, candidates,
density/acquisition selection, returns and round trips. It delegates numerical
operations once through private function namespaces without changing shared
NumPy/math/Optuna functions or precision. No models are constructed or trained
by this probe. **Platform arithmetic remains a hypothesis.** A paired hosted
internal stream is still needed to distinguish an operation difference from
different state/history/order. Local persistence identity does not establish
hosted persistence identity.

[The supplemental path](../../scripts/ci/stage1_same_runtime_replay.py) runs the
existing tiny fixture in owned outputs and reuses its interruption helpers.
Fresh uninterrupted and all three resumed trial sections agree exactly:
30 terminal trials, 23 COMPLETE / 7 PRUNED, winner 0, no unfinished or extra
allocation, including last-fold/pruning checks. The original plain fixture,
three pytest nodes, frozen hash and exact assertion remain unchanged and
are not satisfied by these diagnostic results. Parent and fresh preflight
child imports were verified; fixture subprocess bindings are recorded
separately. Eight existing checkpoint/RNG negative and replay cases pass.

Local selections remain separate: **53 focused passes**, **82 safety/policy/
comparison/shard passes**, **eight replay/checkpoint passes**. A final newline
normalization of the new transcript has **12 probe passes** and an identical
replayed numerical/RNG observation stream. The final bounded workflow step has
**four passes**, overlapping the earlier focused selection; totals are not
summed. New-source Ruff 0.16.3 has zero diagnostics. Scoped basedpyright 1.39.9
reports zero errors / 223 warnings and exits 1; this is not a clean typecheck.
Initial unsuccessful operational attempts and their original bytes remain
available alongside successful receipts.

One local CI step runs the same reviewed probe in the baseline job's installed
interpreter before the unchanged required measurement, with a 60-second
timeout and five-second kill grace. Its stdout, stderr, exact exit and owned
outputs use the existing artifact upload. Only the non-acceptance diagnostic
step continues on error; the required measurement and verdict remain
independent and unchanged. Synthetic shell sentinels preserve exits 0/17/124.
Hosted execution is unobserved until a later authorized publication; success
cannot override a required failing case. Publication still requires protected
run completion, original artifact retention and remote/effective-route checks.

This checkpoint demonstrates local probe fidelity and supplemental replay,
not a causal production repair, historical reproduction, policy migration or
scientific acceptance. Reuse the existing
[proposal only](#proposal-only-engineering-ci-and-scientific-acceptance-ownership).
All asset/model, eight original-input, task-13, checkpoint-9 and deferred
lifecycle obligations remain open. Detailed local originals and receipts are
not included merely by publishing this tracked summary.

## Three primitive formatting repairs and protected diagnostic run

This retained section records the earlier local status before publication of
`7671bfad` and retention of completed run `37219697853`. Its active-run cutoff
is historical; the current status and completed evidence are stated above.

Only three expressions in
`scripts/forecasting_hpo_sd2_launch/fhpo_tools.py` change. `position` in
`_parse_cells` is the integer returned by `enumerate`; `N_CELLS` and
`GATE_HOURS` in `load_bundle` are the literal integer 8 and float 170.0;
`unreadable` in `cell_closure_status` is the nonnegative difference of two
list lengths. The approved `:d` / `!s` replacements preserve their exact
messages and conversions. No other production byte or suppression changes.

Seven added actual-path cases pass before the repair. They exercise first/
last manifest-cell type refusals before missing-field validation, both the
cell-count and gate-hour mismatch, and zero/one/two unreadable receipts through
closure matrix output. They check `ToolError` causes/codes, exact CLI stderr,
unchanged input bytes and absence of refusal outputs. After the repair, the
existing prepared manifest/tools/closure selection plus those cases passes
**94**, with **27** safety/shard cases passing separately. These bounded
selections do not change the required hosted partition or include historical
asset cases merely to obtain a pass.

The [current disposition map](consolidation-lint-disposition.json) preserves
the earlier manifest/raw inventories and source pins, changes only the three
former unresolved findings to repaired, and records updated file/line bindings.
Actual raw additions drop 276 -> 273 with no new diagnostic identity; enforced
additions drop three -> zero. Cumulative repairs are 135, exceptions 273,
unresolved additions zero, with 136 inherited and 31 resolved-from-main
diagnostics. No new or scoped unused suppression appears. Six already inherited
RUF100 findings remain visible outside this patch. Scoped typing remains red:
117 errors and 1,221 warnings; the errors belong to retained original function/
statement sites, and no added test has a type error. This is source attribution,
not a historical typecheck or a broader typing repair.

The new hosted run `37219697853` exercises published `ecf387a`, not these
local repairs. It was still active at the status read; the old 6,861-pass
measurement belongs only to run `37191215380` at `99c6032`. Current Stage-1,
TiRex and single-node-resolution JUnit results remain unverified. The next
evidence step is the completed run's original digest-verified ZIP, preserving
its JUnit/receipt/log/verdict and exact exported bytes. If Stage-1 fails, compare
the trace, then the referenced nested-result content against the retained
local reference. Do not infer causality from runtime differences or repeat
the completed contrasts. The exact expected hash/equality and frozen fixture
source remain unchanged. No Stage-1 repair or numerical-contract migration is
implemented here.

### Proposal only: engineering CI and scientific acceptance ownership

This is the retained pre-approval proposal. Its bounded ownership migration is
implemented in the current checkpoint; it changes neither test selection nor
branch protection. The separate protected-check transition still requires review.

Keep two explicit outcomes, **engineering verification** and **asset-backed
scientific acceptance**, with node ownership that prevents engineering green
from being presented as scientific acceptance. This proposal does not move
tests, change required checks, deselect nodes or modify the baseline comparator.
Reuse the existing selector, collection receipts and partition-proof pattern;
a later approved implementation must prove union equality, disjoint ownership,
unique assignment and no missing nodes against the selected collection.

Engineering retains fake-model/serialization tests, schema/selector/error
rejection, manifest/closure synthetic paths, execution-policy loader sentinels,
negative contracts and cross-track regressions. The three
`test_stage1_trial_segments.py` nodes `test_a_b_multisegment_and_sigkill`,
`test_c_tell_checkpoint_crash` and `test_d_pruned_resume_and_l_last_fold`
remain required engineering cases with their exact oracle. Their unexplained
synthetic mismatch is **not an external-asset case**. The 27 inherited failures
retain their individual dispositions; this proposal does not move or repair
them as a group.

The exact seventeen observed asset-backed nodes at `99c6032` are:

| Tests | Prerequisites and retained obligation |
| --- | --- |
| `test_feature_cache.py::TestRealDataBitIdentity::test_cached_features_bit_identical_to_fresh[physics]`, `[standard]`, `[wavelet]`, `[window1440]`, `[window360]` | Original 3W data through the variant configs and a nonempty bounded subset; retain cached-versus-fresh bit equality. Zero windows does not validate cache identity. |
| `test_fhpo_closure_report.py::{test_close_cumulative_budget_reporting,test_close_cumulative_sacct_source,test_close_cumulative_two_canonical_sources,test_close_prior_source_duplicate_rejected,test_close_prior_source_rejects_noncanonical_sacct,test_matrix_real_c1_sealed_bundle,test_matrix_real_c2_preflight_receipts}` | Independent R8/C1/R7 accounting and consistent sealed C1/C2 snapshots, receipts and databases; retain cumulative accounting, rejection and matrix assertions. |
| `test_fhpo_historical_artifacts.py::test_reference_screening_receipt_is_not_hpo` | Independently authenticated original screening receipt; retain its historical validator refusal. |
| `test_fhpo_manifest.py::test_campaign_contract_and_input_identities` | Independently authenticated original Parquets/bundles and producer Git/config objects in the tracked source map; retain exact identities. |
| `test_fhpo_staging.py::{test_sif_hash_mismatch_refuses_copy,test_staging_happy_and_completed_root_is_not_overwritten,test_staging_resolves_compute_source_from_campaign}` | Original hash-verified v1/v2 bundles and producer Git objects, plus the existing owned fake-container boundary; retain staging refusal and no-overwrite behavior. This does not authorize real container execution. |

All paths above are under `tests/`. The seven closure cases plus the screening
receipt are the eight still-unrun local original-input gates. Present-day
checksums are not independent seals, and copying a changing database does not
provide a consistent original snapshot. Twelve separately recovered-input
passes remain a distinct historical claim. The seventeen observed hosted
failures are not a census of every asset requirement: the existing nineteen
deselections and 35 skips retain their own obligations.

The 74 guarded real-weight cases have these exact families/expansions:

| Test family | Expansion / prerequisite |
| --- | --- |
| `test_zero_shot_adapters.py::test_a_real_nonconstant_raw_scale_and_nan_history` | Chronos, TimesFM and TiRex: three cases. |
| `test_zero_shot_adapters.py::test_c_d_real_constant_within_one_percent_and_horizon_shape` | Three backends times `(horizon,context)` pairs `(7,90),(14,90),(30,90),(7,512),(14,512),(30,512),(90,512)`: 21 cases. |
| `test_zero_shot_adapters.py::test_c_real_upstream_median_fidelity` | Three backends times CPU/CUDA times horizons 7/14/30/90 times contexts 90/512: 48 cases, including 24 CUDA requirements. |
| `test_zero_shot_adapters.py::test_real_chronos_past_only_covariates` | One Chronos CPU case. |
| `test_zero_shot_evaluator.py::test_b_d_real_chronos_future_invariance_and_determinism` | One Chronos CPU case plus the processed Volve protocol. |

Required immutable weights are
`amazon/chronos-2@29ec3766d36d6f73f0696f85560a422f50e8498c`,
`google/timesfm-2.5-200m-pytorch@1d952420fba87f3c6dee4f240de0f1a0fbc790e3`
and `NX-AI/TiRex@63c740922493f5fbe60b277609ec62babfba2762`, with the
compatible recorded backend environment and explicitly authorized resources.
Fixture chains and dynamic requests remain protected by the current guard.
Cached weights do not authorize execution. These 74 current refusals remain
non-successful until a separate acceptance/resource decision; they are not
added to a baseline or counted as model validation.

A future asset lane needs independently sealed input distribution and
explicit execution authorization. Missing prerequisites must be reported as
unmet acceptance, not silently disappear through skip/deselection. No full
acceptance result is possible until both outcomes and all required nodes are
satisfied. Historical Git-object availability, authentic task-13 helper
provenance/distribution, checkpoint 9 and deferred lifecycle/scientific scopes
retain separate gates. Engineering/scientific separation cannot close those.

If new evidence establishes an environment-dependent numerical oracle issue,
a separate contract decision must distinguish historical byte reproduction
under an identified runtime from uninterrupted-versus-resumed agreement in
one current runtime. The former proves byte reproduction only for that
identified runtime/input/source; the latter proves replay agreement there,
not independent historical reproduction or scientific correctness. A
candidate-generated reference cannot supply the historical seal. This is a
conditional contract distinction, not an accepted migration or a causal claim.

## Focused failure repair and lint disposition

This section records the preserved `ecf387a` / `3cab3e0` checkpoint. Its three
remaining Ruff expressions are now repaired locally as described above; its
scientific receipt identities and unresolved Stage-1 conclusions are retained.

Completed [Blocking CI run 37191215380](https://github.com/samaronejr/offshore-dl/actions/runs/37191215380)
exercised `99c6032`, not this new source. Artifact `11300798512` is retained
unchanged, including receipt, JUnit and failing three-set verdict; ZIP SHA256
`2317f68c71d77380e388a590943a4fc384b0fd798de9a4f35514ee7cbb55042b`
matches GitHub's artifact digest. Exact JUnit identities agree with all 123
verdict nodes, with no collection errors. The run has 27 successful jobs and
two failed jobs: baseline-vs-head and Ruff delta.

| Completed hosted result at `99c6032` | Exact disposition |
| --- | --- |
| 6,861 passes / 123 non-successful nodes / 35 skips | A completed failing measurement, not full acceptance. |
| 74 policy refusals | Selected real-weight cases refuse before loaders. They are not passes, skips, xfails or inherited failures. |
| 27 recorded baseline failures | Exact intersection with the original 28-node comparator input; unresolved entries are retained. |
| 17 original-input/data cases | Five real-cache identity cases and twelve FHPO original-input cases. This is unavailable evidence, not seventeen inferred production defects. |
| Five other nodes | Three Stage-1 setup errors and the two TiRex fake-backend failures listed below. |

`ff5d88ac6c97809e53c1f919f81c95e11ab0f23c` repairs only
`tests/test_serialization_boundary_r14.py`. Its global
`torch.Tensor.__getitem__` monkeypatch changed a native sequence slot that
teardown did not restore: scalar `PySequence_Check` changed 0 -> 1 -> 1.
The TiRex fake backend's supported list of 1-D contexts then failed packing
`row[-1]` scalar tensors with `TypeError: len() of a 0-d tensor`. The isolated
zero-shot module passed; serialization followed by zero-shot reproduced the
two exact hosted nodes. A test-local `TrackingTensor` now receives the probes,
and a post-teardown packing assertion detects the contamination directly.
Both complete module orders pass **42 cases / three unchanged skips**. The
adapter, fake-backend contract and scientific assertions remain intact:

- `tests/test_zero_shot.py::TestTiRexWrapper::test_forecasting_forward_shape`
- `tests/test_zero_shot.py::TestTiRexWrapper::test_anomaly_forward_shape`

`6cf4c5cae5d622ee275eae2b5a9c6afc81260ca5` is diagnostic-only for the
three Stage-1 nodes; it does not claim their repair:

- `tests/test_stage1_trial_segments.py::test_a_b_multisegment_and_sigkill`
- `tests/test_stage1_trial_segments.py::test_c_tell_checkpoint_crash`
- `tests/test_stage1_trial_segments.py::test_d_pruned_resume_and_l_last_fold`

All three fail the shared `plain` fixture before segmented assertions. The
frozen expected trace is
`0d1312c2ecbe927580ebf6e76196c3aa0a645e2e89329de755f1c02d0bdf311a`;
hosted actual is
`f0ad8f82d3366ff2136b7b0979fd37821cbf0e11b40d59a9042fa1f859e86cb4`.
The original artifact lacks both trace and nested-result bytes. Locally the
entire module passes 15 cases, and RNG tests before it pass 31. Seven bounded
fresh-child contrasts did not reproduce the hosted hash. A CPU-default
contrast changes only the trace's nested-result identity, with its first
numeric divergence at `/cv_fold_results/0/history/final_train_loss`:
`0.6810660898685456` -> `0.6810661077499389`. This demonstrates sensitivity,
not the hosted root cause. The original hash and equality remain unchanged.
On mismatch the same assertion now retains exact bytes and SHA256s in existing
JUnit/log output, labels runtime observations as parent facts, and explicitly
marks the actual failing child's runtime unobserved. A controlled negative
case proves the refusal and byte export; Stage-1 plus its diagnostic unit
passes 16. Actual hosted trace/child identities remain required. Local
CPython 3.11.14/Clang and Ryzen AVX512 differ from hosted 3.11.16/GCC/Ubuntu;
an exact matching runtime would need separate authorization, and a new
interpreter alone is not proved sufficient.

`d0e846fd47b0d2d86092f01da288f311193125db` removes only
`tests/test_sweep_utils.py::test_zero_shot_evaluate_uses_train_mase_context`
from the paired maintained baseline TXT/MD. That exact node executed and
passed in the original hosted JUnit and again locally. The maintained set
contains 27 nodes, with the historical 28-node receipt retained. Policy and
comparison regressions pass 57. Publication declares exactly one
`baseline-change: yes` and that single `resolved-nodes:` entry before pushing;
neither comparator nor selection changes.

`3cab3e0a3397bc6f8d0f5173b2aeaf662d1ce59a` records the authorized
line exceptions in the [exact lint disposition map](consolidation-lint-disposition.json):
path, expression, original/current line, rule, retained behavior, rejected
rewrite and supporting verification are explicit. Twelve files retain equal
executable ASTs under Python 3.9 and 3.11 parsing. The separate planner test
now checks its fixed path, unique driver delimiter and reviewed definition
SHA256 before executing verbatim definitions; four altered inputs refuse
before the execution sentinel. No planner or historical source pin changes.

| Ruff 0.16.3 accounting | Result |
| --- | --- |
| Previously repaired | 132, preserved from the accepted checkpoint. |
| Repaired in this disposition | Zero further formatting rewrites. |
| Justifiably excepted | 273: UP031 244; TRY004 11; UP017/RUF007 four each; UP045 three; FURB162 two; UP006/UP035/PLC0414/S102/B010 one each. |
| Unresolved / enforced additions | Three UP031 expressions in `fhpo_tools.py`, current lines 625, 798 and 2280. No demonstrated unsuitable primitive rewrite justifies an exception. |
| Raw additions, `--ignore-noqa` | All 276 remain visible in the separate raw inventory. |
| Inherited / resolved from main | 136 / 31 in the unchanged enforced delta algorithm. |
| Unused new suppressions | Zero; RUF100 and global rules remain enabled. |

New focused groups also pass **471 prepared synthetic-main**, **31 refusal
contracts**, and **27 safety/shard cases**. Selections overlap and are not
summed. The first observer attempt completed 471 passing JUnit cases but lost
the child-exit receipt to a `/proc` race; that attempt remains intact. The
observed bounded retry passed with zero survivors. Initial red contamination,
the stale local baseline-count assertion and controlled diagnostic failures
are retained. No failed attempt or historical receipt is renamed.

Scoped Basedpyright reports ten errors and 220 visible warnings across the
diagnostic, planner and serialization test files. Every error occurs in an
unchanged original planner-test function, proved by enclosing AST comparison;
added code has no errors in that selection. This is not a clean typecheck,
and no broader warning repair is included. Fresh bounded preservation checks
confirm original pins plus the exact four installed additions, borrowed
metadata/editable/VCS identities, protected source/lock/workflow bytes and
primary/older-main refs.

Detailed local receipts and exact classifications are linked from the
[latest consolidation entry](consolidation-record.md#focused-failure-repair-and-lint-disposition-2026-10-04).
They remain ignored operational outputs, not published assets. The approved
environment, installed verification extension, original execution locks,
real-weight guard and offline CPU controls are reused unchanged. Required
historical objects, 74 refusal decisions, 17 hosted asset requirements, 27
recorded baseline failures, eight still-unrun original-input cases, task-13
distribution/provenance and the deferred scientific/lifecycle scopes remain
separate acceptance gates. New hosted results must be read back, not inferred
from these local checks. PR #36 remains draft and PR #35 is unchanged.

## Bounded CI-readiness repair

This section records the earlier `99c6032` checkpoint. Its pending-run and
276-enforced-addition statements describe that checkpoint; current results
and dispositions are above.

Starting publication: `b903fb7e3b01bb7e89e77f6862285370f8bd784e`, tree
`3f26a082cd6cad4c1c10c6382dcce028c90a071b`. Completed source checkpoint:
`71d031984f2fc92f2f74d308c7161ae53734b2b4`, tree
`00641d6a5728362b453fd0c97453e59938531884`. The final record commit is a
documentation-only descendant of this new source checkpoint. The unchanged
scientific receipts below remain bound to `215b1088` / `16130f4b`; the new
source is not certified by renaming those receipts.

| Engineering change | Evidence and remaining limit |
| --- | --- |
| Exact shard oracle | `23eedb0`: 678 to 685, thirteen shard regressions pass. The seven HPO node identities and introducing commit `dbef96f5803ad1282a97a86954c623495ca61540` are independently accounted for in the record. All partition and partial/error/timeout rejection checks are retained. |
| Common hosted CPU extension | `6ee941a`: jsonschema 4.26.0, specifications 2025.9.1, referencing 0.37.0, rpds-py 0.30.0; four-line hash lock SHA256 `54d7d966a65ae19a72babc0765d6dfcfc6dd646d0402d73d7c1ef7b9d7301c6c`. One wheel-only/no-deps/offline installation after the historical CPU base, with original snapshot/pin/VCS and parent/child/native/validator checks. Eight required CPU test/compile templates use both locks; static-only lanes are distinct. Hosted installation awaits the automatic run. |
| Local environment reuse | Approved CPython 3.11.14 executable and hash below unchanged; no installation or rebinding. Fresh real validator and native rpds parent/child preflight passes. |
| Ruff repairs | `1854ffa`, `02ef0da`, `71d0319`: hosted-version 0.16.3 delta 408 to 276 additions, 136 inherited and 31 resolved unchanged; zero new diagnostic identities. All 132 repairs concern FHPO paths; the twelve earlier donor-preserved findings remain. |
| Fresh tests | Installer/identity/workflow/selector/policy 91 pass; safety 14 pass; formatting contracts twelve pass. Prepared synthetic groups 49/467/16/24/19/1 pass at `02ef0da`; final syntax correction 94 pass at `71d0319`. Groups overlap and are not summed into a larger claim. |
| Bounded cross-track comparison | Main: thirty passes from its two available modules; candidate: 155 passes from nine modules, no failures/skips. Seven candidate-only modules are explicitly absent in main. Parent/child imports and nine admission/spawn worker sidecars verify the selected executable, source roots and offline CPU controls. |
| Type/static limit | Three new Python files: Ruff 0.16.3 clean; basedpyright 1.39.10 zero errors, 94 visible warnings. Historical broad typing debt is not remeasured or cleaned up. |

The remaining 276 Ruff additions are UP031 247, TRY004 eleven, UP017 four,
RUF007 four, UP045 three, FURB162 two, and one each of UP006, UP035, PLC0414,
S102 and B010. They involve polymorphic formatting/coercion/evaluation order,
Python 3.9 host support, imported bindings, actual embedded-planner coverage,
exception/refusal messages and frozen-dataclass refusal. The broader attempted
format conversion changed contracts and was reverted before commit. Rejected
attempts and the exact rule/capability/path accounting remain in the
[latest record entry](consolidation-record.md#bounded-ci-readiness-repair-2026-10-04).
No checker suppression, baseline change or scientific-policy choice closes
these findings.

The first [Blocking CI run 37182300072](https://github.com/samaronejr/offshore-dl/actions/runs/37182300072)
at `b903fb7` completed failure; its final logs and both artifact ZIPs were
retained and hash-verified before any update. Twenty-seven jobs succeeded;
Ruff and baseline-vs-head failed. The partition measured **6,780 passes /
124 failures / 35 skips / one collection error** on hosted CPython 3.11.16.
Failures are 74 intentional policy refusals plus fifty other failures; the
collection error is separately missing jsonschema. The shard failure is
repaired here; twelve observed FHPO original-input failures and 37 other
starting-tip failures remain distinct from the dependency prerequisite.
The committed three-set verdict also finds an undeclared resolved node and
97 new failures, including policy refusals; its acceptance rules are unchanged.
The two informational jobs in run 37182300071 also failed. These first-run
results are not predictions or results for the new patch.

One non-force branch update is authorized after the final local/remote and
effective-route checks. PR #36 stays draft, PR #35 remains unchanged, and
replacement run IDs/statuses are read back separately. The local source map
and summary do not publish detailed receipts or original input assets. Merge
still requires resolution of the remaining static and full-hosted findings,
eight original-input gates and the separately deferred scientific/lifecycle
requirements below. Expected 74 refusals cannot count as weight validation.

## Earlier scientific source and unchanged environment identities

| Identity | Exact value |
| --- | --- |
| Integration | `integrate/offshore-dl-consolidation-20261003` in `/home/samarone/Documents/offshore-dl-consolidation-20261003` |
| Earlier scientific test checkpoint | `215b10886f990c08a8361df859c001c35af83d83` |
| Tested tree | `f10704656f9a15ee8b50c5a47c17cc6b58382b45` |
| Direct source parent | `16130f4bae11384adf10322aa13933103197718d` |
| Parent tree | `cf2d7f677b51440129deb645285582b2048594cb` |
| Authoritative baseline | `3d2cee59ae8a06e1f4630c8508cd36174d55f03e`, tree `8deb9a7b840be332b0018d73df988d7f6b6e21e7`. Historical `/tmp/offshore-dl-consolidation-20261003/base` is physically absent; the permitted new exact-base checkout is `/home/samarone/Documents/offshore-dl-ci-readiness-base-20261004`. |
| Selected interpreter | `/home/samarone/Documents/offshore-dl-verification-jsonschema-20261003/bin/python`, CPython 3.11.14 |
| Interpreter SHA256 | `6ff97f602038740073dca96714310a30e303332326268e0f1bb2767edc820944` |
| Original CPU lock SHA256 | `31b1896af3fc9ca82629f4aa88936f23829313608fae6cee1abbbaaefd7bd2ea` |

`215b1088` is a direct documentation-only child of `16130f4b`: only
`docs/PROJECT_MAP.md`, `docs/consolidation-record.md` and `scripts/README.md`
differ. All 1,501 non-document tree entries are equal, with their mode/blob/path
manifest SHA256 `fbb7b1ea0ae4ef9cc9c83dc7eaf59fb0557dc42456d2c025cf9584fbf25762e8`.
Finalization commits add review documents and the latest record pointer only;
they preserve this tested executable source. Their identities belong in the
latest record entry and final local Git receipt, not a retroactively renamed
test receipt. All 38 completed commits through `215b1088` remain ancestors.

That documentation-only description applies through the preserved starting
publication HEAD `0bc2b95cb93e109e5f0b9c7d1e81904052c3e593`, tree
`2a1de348dfeade80a444e5f84af7a1f3c49a2d15`. The subsequent safety source commit
is `754e515f02bc830aa06e11b104b24320e907f9a9`, tree
`74c4180097bc911d3948440dfd45db63aa5cdf1b`, a direct child of `0bc2b95`.
It changes the six files listed below. The final review-record descendant
preserves that safety source; the exact publication HEAD/tree are read back
at publication. The `215b1088`/`16130f4b` scientific identities stay distinct.

The source map freezes the earlier 46 forecasting/shared paths: six reconciled
source/tests and forty audited port paths, of which 37 are byte-exact and three
have the previously approved fixture adaptations. It also pins four reused
infrastructure files. Earlier capability mappings remain in the record; this
map does not pretend to cover every one of the earlier 252 main-relative changed
paths. Later bounded transforms have their explicit source blob map in the
latest record entry; the frozen map and historical receipts are not rewritten.

The prior referenced map,
`.omo/evidence/consolidation-environment-execution/final-preservation/integration.json`,
is ignored and untracked. It is preserved. The compact review map is staged
explicitly in `docs/`; no `.omo` file, receipt payload or historical input is
force-added.

## Automatic CI execution-safety amendment

The bounded amendment was authorized after publication preflight found that
automatic CPU CI selects real-weight cases. Cached weights do not authorize
construction, checkpoint loading, downloads or inference. Selected cases now
produce `ExecutionPolicyRefusal` with `execution_policy_refusal` in their
diagnostics. These are non-successful errors/failures, not skips, xfails or
deselections, and are not added to an inherited-failure baseline.

| Changed path, all bound to `754e515f` | Purpose |
| --- | --- |
| `.github/workflows/ci.yml` | Workflow-scope `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, empty CUDA visibility, explicit synthetic CPU policy, plugin loading and absolute source/import roots before pytest startup. |
| `scripts/ci/pytest_execution_policy.py` | Stable per-process restriction for GitHub Actions or explicit local synthetic CPU mode; setup refusal for `real_weights` and transitive `real_model`/`fidelity_model`/`direct_upstream` dependencies, plus a fixture hook for dynamic requests. |
| `tests/conftest.py` | Register the same guard for tests in this checkout. |
| `tests/ci_execution_policy_support.py` | Owned synthetic fixture, cache and child-process probes through the existing hosted selector. |
| `tests/test_ci_execution_policy.py` | Refusal timing, preserved selection, collection-error coexistence, cache independence, child inheritance, sentinel positive control and existing verdict/receipt refusal. |
| `tests/test_ci_model_loading_boundary.py` | Concrete installed loader/network sentinels during collection and execution of the unchanged adapter cases plus the focused evaluator cases. |

No backend source, scientific assertion/parameter, partition manifest,
inherited-failure file, `--continue-on-collection-errors` setting or dependency
pin changed. The manual image publisher and manual baseline workflow retain
their triggers. No model weight was downloaded, constructed, loaded or run
for this verification.

| Separate verification selection | Observed result |
| --- | --- |
| Final safety suite | **14 passed**, no failures/errors/skips. Includes empty and simulated populated caches, marker/transitive/dynamic refusal, a temporary-directory pytest child, and an unrelated collection error under the unchanged continue-on-collection-errors setting. |
| Nested actual adapter/evaluator execution | **30 fake-model/CLI passes, 74 policy setup refusals**, zero skips and ordinary assertion failures. Loader/network sentinels untouched. All 104 cases still collect; collection alone does not load weights. This selection is inside the safety suite and is not added to its pass count. |
| Existing workflow/selector/policy checks | Initial bounded run: **111 passed / 3 failed** across 114 nodes. Two collection identity failures came from placing temporary fixtures beneath the repository; the external owned `/tmp` retry corrected both. |
| Complete shard-module retry | **12 passed / 1 failed**. The unchanged `test_real_partition_still_passes` expects 678 and observes 685. Commit `dbef96f5803ad1282a97a86954c623495ca61540` had added seven HPO-schema cases before the safety amendment; the test/verifier and five collected module blobs still equal `0bc2b95`. This is pre-amendment consolidation debt and remains a merge blocker. The 101 other workflow/policy checks passed; retry counts overlap the initial run. |
| Additional bounded fake-model regression selection | **61 passed / 21 existing availability skips**, no failures/errors: one CUDA, two installed-backend unavailability probes and eighteen absent external-input prerequisites. No new skip behavior was added. |
| Scoped static checks | Ruff 0.16.4 passes on the five affected Python paths. Basedpyright 1.39.10 reports **0 errors / 8 test-only dynamic YAML/JSON warnings**; guard/conftest have no diagnostics. Warnings remain visible. The recorded 408 main-relative additions were not repaired, waived or remeasured as hosted Ruff 0.16.3. |

The first missing-workflow-control red probe and the first six-failure harness
attempt are retained alongside the corrected runs. The guard already stopped
the loaders in that first harness attempt; its expectations had used the
wrong temporary pytest root and treated a dynamic call refusal as a setup
error. No unsuccessful attempt or failed-node set was erased.

Detailed local receipts:
final safety log (`.omo/evidence/consolidation-ci-safety-20261004/safety-final.log`, private archive),
JUnit (`.omo/evidence/consolidation-ci-safety-20261004/safety-final.xml`, private archive),
workflow initial run (`.omo/evidence/consolidation-ci-safety-20261004/workflow.log`, private archive),
shard retry (`.omo/evidence/consolidation-ci-safety-20261004/workflow-shards-retry.log`, private archive),
fake-model run (`.omo/evidence/consolidation-ci-safety-20261004/fake-model.log`, private archive),
type warnings (`.omo/evidence/consolidation-ci-safety-20261004/types-final.log`, private archive) and
bounded code review (`.omo/evidence/consolidation-ci-execution-safety-code-review.md`, private archive).
They are ignored operational outputs, not included by publishing this summary.

Offline variables are backend controls, not universal network isolation. The
sentinels cover the inspected Chronos/TimesFM `from_pretrained`, TiRex loader
and Hub download routes, checkpoint loading, wrapper construction in real
cases and socket/HTTP loading routes. The fixture and marker guard is the
authorization boundary; cache state and an unrelated collection failure do
not change it. Future real-model paths need the same explicit protection.

The approved CPython binary and CPU lock still match their recorded hashes;
no environment was reinstalled. The registered baseline checkout at
`/tmp/offshore-dl-consolidation-20261003/base` is now physically absent and its
registration reports a missing gitdir. It was not recreated or pruned. The
earlier baseline receipts remain bound to their original source; this pass
does not claim a new baseline cross-track run.

Refreshed remote main is still `3d2cee59ae8a06e1f4630c8508cd36174d55f03e`.
The branch push does not match either automatic workflow's `push: main`
filter. The new PR's Blocking CI uses the amended merge workflow: baseline
and Ruff jobs explicitly check out its head; other pytest jobs use the PR
merge ref, whose source tree equals the head when this main is its ancestor.
This matches [GitHub's documented PR checkout semantics](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#pull_request).
Every automatic pytest route and relevant inherited child receives the guard
and offline controls. Informational CI runs static checks, not pytest.
All automatic runners are hosted Ubuntu CPU runners. The four repository
workflow files contain no `workflow_run`, reusable-workflow or PR-target
downstream route; the self-hosted/GPU image publisher is dispatch-only.
The two additional active workflow metadata entries are GitHub-managed
Copilot review surfaces; no custom setup or pytest route was found.

Publication is authorized for this safety-tested descendant as one new draft
PR against main, retaining repository privacy and PR #35 unchanged. Expected
real-weight policy refusals, missing hosted jsonschema collection, the shard
assertion, static debt, original inputs/objects and deferred scientific scopes
remain blockers to merge/full acceptance. No dependency/CI-policy workaround,
manual dispatch, rerun, ready/merge operation or cleanup is part of publication.

## Separate verification statuses

| Claim | Result and limit |
| --- | --- |
| Approved local environment | Verified, reused without reinstall. Four additions remain jsonschema 4.26.0, jsonschema-specifications 2025.9.1, referencing 0.37.0 and rpds-py 0.30.0. Original pins, both borrowed environments and editable hooks are unchanged. |
| Forecasting source integration | Completed through `16130f4b`; tested at the byte-equivalent `215b1088` checkpoint. Shared classification/RAM/Stage-1 behavior was reconciled, not replaced wholesale. |
| Audited synthetic launch acceptance | Reused the unchanged six-group 576-case receipts, with their source/dependency/worker bindings. No rerun for these documentation edits. |
| Previously available historical cases | Reused the separately verified 24 cases: 21 exact legacy-corpus refusals, two support negatives and one synthetic positive. This does not validate historical numerical results. |
| Newly recovered original-input cases | **12 passed**, zero failures/errors/skips/timeouts: eleven staging cases and one manifest identity case. |
| Fresh final cross-track comparison | Baseline **860 passed / 8 failed / 6 skipped**; candidate **2,210 passed / the same 8 failures / the same 6 skips**, zero remaining introduced failures/errors. **63 storage subtests** passed separately. |
| Full original audited family / full historical acceptance | **Held: eight exact original-input cases remain unrun**. No complete 620-case family run or full forecasting acceptance claim. |
| Main-relative / hosted CI acceptance | Held on the concrete static, dependency, artifact and hosted-fidelity requirements below. |

These counts are different selections and claims. They must not be added into a
repository-wide pass total. The fresh candidate has 2,224 unique top-level nodes;
the fresh baseline has 874. The earlier `9395ac94` comparison is retained as an
earlier checkpoint and was not substituted for these measurements.

Actual parent, fresh-child and pytest-worker imports use the selected
interpreter and each arm's explicit roots, with CPU/offline/no-bytecode/thread1
settings and owned outputs. The read-only preservation verifier, SHA256
`868f325ab2763cd3c09eeb36cd57f226f74273e0dde7b4e6c833993d5dfe63de`, passed again
during this finalization. All 49,922 original package files and physical copies
match their recorded hashes and have different corresponding inodes; both
borrowed inventories/hooks/VCS identities and all four CPU locks match.
Fresh real schema behavior accepts the positive and refuses four negatives;
the actual native rpds module loads. See
preservation/verification.json (`.omo/evidence/consolidation-finalization-20261003/preservation/verification.json`, private archive).

### Retained regression failure and exact retry boundary

The first candidate main attempt produced 1,999 passes, 43 failures, six skips
and 21 setup errors. Its 35 additional failures and 21 errors occurred before
application import when `tests/stage2_grant_support.py`'s temporary `python3`
symlink caused the copied uv interpreter to look for stdlib under `/install`.
The first attempt is retained and dependent arms stopped.

The verification-only plugin replaced only newly owned fixture symlinks with
wrappers executing the same absolute selected interpreter. All 61 cases in
`test_stage2_cpu_lane.py`, `test_stage2_grant.py` and
`test_validate_3w_stage2_results.py` then passed. The entire three-module node
set, including its five initially passing cases, was replaced once in the
effective union; passing unaffected scopes were not rerun or double-counted.
All source/helpers, assertions, parameters and fake scheduler/container
boundaries are unchanged. Unmodified default alias portability is still not
claimed for this environment.

There are 58 before-fixture alias child identity proofs. A supplementary real
native JSON/SQLite/NumPy proof ran during the retry; its first `_json.__file__`
metadata probe failed because the module is built in, and the corrected
`__spec__.origin` probe passed. Both diagnostic receipts and the timing are
preserved. Direct-interpreter native verification preceded tests. Cumulative
candidate execution was 976.166 seconds within the unchanged 1,800-second
bound; no test timeout was extended.

Seven inherited failure messages match the fresh baseline byte-for-byte; the
eighth differs only by a generated MagicMock ID. The six skip messages match.
The eight failure identities remain:

- `tests/test_forecasting_profile_integration.py::test_optuna_objective_threads_forecasting_preprocessing_profile`
- `tests/test_missingness.py::test_threew_runner_fits_imputer_without_heldout_sentinel`
- `tests/test_packaging_imports.py::test_build_experiment_forwards_label_smoothing`
- `tests/test_packaging_imports.py::test_patchtst_build_experiment_sanitizes_short_window_kwargs`
- `tests/test_production.py::TestGanymedeOutputNaming::test_default_naming`
- `tests/test_production.py::TestGanymedeOutputNaming::test_horizon_mode_naming`
- `tests/test_production.py::TestGanymedeOutputNaming::test_per_well_mode_naming`
- `tests/test_production.py::TestEmptySplitsGuard::test_empty_splits_returns_zero_folds`

Six inherited skips concern two CUDA cases, two missing processed-Ganymede
cases and two installed-backend unavailability probes. The unchanged 108
explicitly unrun requirements are 74 model-weight, one zero-shot CUDA, 28
external-data/workbook/campaign and five real-cache identity cases. Exact nodes,
reasons, argv, XML, initial failures and before/after 527-base/707-candidate
source freezes are linked in
regressions/final-report.md (`.omo/evidence/consolidation-finalization-20261003/regressions/final-report.md`, private archive).

## Bounded original-input recovery and eight remaining cases

The finite search closed after 695 path records and 5,619 authenticated cached
archive headers: five recorded local roots, exact named C1/C2 snapshot roots
and three retained archives. No new remote or machine was accessed; no symlink
route was followed or archive payload extracted. This was a different-target
reuse of the earlier archive inventory, not a repeat task-13 helper search.

Fifteen originals, 103,612,783 bytes, were independently authenticated and
physically copied to the new owned
`/tmp/offshore-dl-original-inputs-20261003-finalization`. The two Git bundles
came from `final_msc_prh-forecasting-preprocessing/reports/forecasting_repair/sd2`;
the thirteen campaign-pinned Parquets came from `final_msc_prh-rrv1-main/data/processed`.
Every protected original and recovered copy retained its original hash.

The v1 bundle SHA256 is
`4fbc073ba38d8dc158b720de820a9e511a37e978283e1b7d016da5d07c9d157e`,
producer `a4b8cb87e31f959c5d612ca31d0917f3dbd1bb97`; v2 SHA256 is
`9d11e70dc51082e388be40f71f571d839c33693e6967ac8775abd43ae9b8c1c8`,
producer `e34dd06ff609bf883f0095c8f5964adeb356b8c3`. Every recovered path and
independent original SHA256 is in the tracked source map.

The eleven original `test_fhpo_staging.py` cases exercise current `215b1088`
`stage_campaign_root.sh` / `source_gate.py` against those actual original
bundles, with original refusal/corruption assertions. The one
`test_fhpo_manifest.py::test_campaign_contract_and_input_identities` hashes
the original data, manifest, bundle and producer Git/config objects using the
current selected test/generator/campaign bindings. Only bundle path globals and
its owned verification-view root are remapped. That view uses real bundle Git
objects, with local-only protocols/config/hooks isolation; it executes no
producer training, scheduler or container payload. All 77 recorded local
command invocations matched the reviewed boundaries; no unexpected external
call or surviving owned child occurred.

The remaining paths below are relative to
`/home/samarone/Documents/final_msc_prh-forecasting-preprocessing`. **Observed
current hashes are not independently verified original hashes.** The required
new evidence is an independently retained original checksum/publication seal
and, for databases, a proven consistent sealed snapshot with complete identity
and state closure. This is an identity gate, not a local permission failure.

| Input key | Required original path / present-day SHA256 |
| --- | --- |
| R8 | `.omo/evidence/forecasting-hpo-refly/task-r8-budget.json`; observed `4214eb9ebb8fb5d9f00cbebbd1ebf3d5c552f35f55322eaf9dd71973dbab38f7` |
| C1 accounting | `.omo/evidence/forecasting-hpo-sdumont2/fhpo-20260916T035856Z/accounting/s0-chunk-01.json`; observed `d9426a29b8ff5d22930381a806684048421fcd852fae0bf1eaf61371aec01397` |
| C1 sacct | Same campaign's `accounting/s0-chunk-01.sacct.txt`; observed `6c12f7fba626456d7f4d603c826711ae064fefba9219dfc407e1533fbb77d08d` |
| R7 | `.omo/evidence/forecasting-hpo-refly/task-r7-sacct-final.txt`; observed `9762832f5929b640f6ef02b35d9442b368da5b557d62e4612c872da8c1b4e2cf` |
| C1 snapshot | `.omo/evidence/forecasting-hpo-sdumont2/fhpo-20260916T035856Z/final-collect/`; adjacent campaign-root `MANIFEST.sha256` observed `b2a939cd70f5cbb1710ee6dc9e4ab5b16c44990c2dd9b7b6662718c4b8d7aa71` is not an independent original seal |
| C2 snapshot | `results/fhpo-20260916T193836Z/{campaign.json,manifest.json,r7-preflight/}`; observed campaign `bccdb5b3d81c8acb3e5d01e242d5e9dbf6b8bec5d4cfeff00cdfe25e55270019`, manifest `fe106734b9afe1fe496a409949d3749a84ce4c851d8a4269cd979e1798909334`; original receipts/database seal remains unproved |
| Screening receipt | `results/fsd2-20260914T120704Z/receipts/cell-00.attempt-1.json`; observed `decee22ccee3ef9bf475c17c671cd7a9ea4654bbb853f78a745443ce4efb95e8`; adjacent mutable manifest observed `1649d98c9d659332be178c9a68faa267ab18a1d35909cda4c3ccdc2a69734901` does not independently authenticate it |

| Exact not-run selector | Required input keys |
| --- | --- |
| `tests/test_fhpo_closure_report.py::test_close_cumulative_budget_reporting` | R8, C1 accounting |
| `tests/test_fhpo_closure_report.py::test_close_cumulative_two_canonical_sources` | R8, C1 accounting |
| `tests/test_fhpo_closure_report.py::test_close_cumulative_sacct_source` | C1 sacct |
| `tests/test_fhpo_closure_report.py::test_close_prior_source_rejects_noncanonical_sacct` | R7 |
| `tests/test_fhpo_closure_report.py::test_close_prior_source_duplicate_rejected` | C1 accounting |
| `tests/test_fhpo_closure_report.py::test_matrix_real_c2_preflight_receipts` | C2 snapshot |
| `tests/test_fhpo_closure_report.py::test_matrix_real_c1_sealed_bundle` | C1 snapshot |
| `tests/test_fhpo_historical_artifacts.py::test_reference_screening_receipt_is_not_hpo` | Screening receipt |

Thirty-two SQLite filenames were inventoried, including backups; none was
opened or copied. No database, accounting record, receipt, Parquet or bundle
was regenerated as historical evidence. The examined archives provided none of
the remaining targets. Search is closed; this negative conclusion applies only
to the finite examined locations. See
original-input-recovery/report.md (`.omo/evidence/consolidation-finalization-20261003/original-input-recovery/report.md`, private archive)
for its immutable allowlist, identities, member receipt and exact execution.

## Earlier finalization static and CI evidence

This section retains the `215b1088` finalization measurement. Its 408 additions
and missing-jsonschema disposition are superseded by the bounded CI-readiness
results above; broader type counts and historical object requirements keep
their original scope and limits.

The actual changed-Python scope is 224 paths (57 present in main, 167 added).
The existing `ruff_delta.py` policy uses exact relative path/rule/message
multisets and fails on any additional occurrence without offsetting resolved
findings. It was reused against the existing baseline worktree; no extra
registered worktree or policy exception was created.

| Diagnostic debt | Fresh result and attribution |
| --- | --- |
| Ruff inherited from main | 136 occurrences remain; 31 were resolved. Base total 167; candidate total 544. |
| Ruff imported from donors | **408 main-relative additions: 396 from audited FHPO source and twelve earlier donor-preserved findings. Existing delta gate fails.** Donor equality is provenance, not main inheritance. |
| Ruff newly created by the final source adaptation | No unmatched donor-differential occurrence; this does not cancel the 408 additions. |
| Type errors | Base 400, candidate 560; 347 main-inherited/contextually matched and 213 FHPO-donor errors, zero unmatched adaptation errors. Typing remains informational under current CI. |
| Type warnings | Base 3,512, candidate 15,676: 3,156 exact main inheritance, 6,508 FHPO donor, 5,514 earlier new-file, twenty shared-reconciliation additions and **478 unresolved shared-context warnings**. No warning-clean claim. |

The twelve earlier Ruff additions are TRY004 at
`scripts/aggregate_forecasting_results.py:456`; ten TRY004 occurrences at
`scripts/lib/stage1_segment_evidence.py:234,244,261,391,405,437,484,649,652,656`;
and B010 at `tests/test_stage1_segment_contract.py:206`. The prior thirteen
contract-sensitive holds remain deferred; the policy matches
`scripts/sweep_utils.py:253` against main's same-key occurrence, hence twelve
earlier additions. No exception class/message, reexport, frozen-dataclass
refusal, script/package identity or checker suppression was changed here.

Local authorized Ruff was 0.16.4; required hosted Ruff is 0.16.3. The algorithm
is exact, but these counts are not represented as an unrun hosted-version
measurement. The basedpyright versions/scope also differ from informational
hosted checking. Full file/line/rule/message/source attribution and raw checker
outputs are in static-review/report.md (`.omo/evidence/consolidation-finalization-20261003/static-review/report.md`, private archive).

At that checkpoint, the hosted CPU installer used the historical CPU lock and editable
project with `--no-deps`; neither declares the mandatory jsonschema chain.
`test_fhpo_manifest_and_receipt.py` therefore lacked a hosted collection
prerequisite. The later approved extension addresses that prerequisite through
the same installer. The hosted partition still includes original-input cases
and is broader than these bounded measurements. Collection errors remain hard
failures, and no inherited-node baseline or partition was altered.

The tracked map's 25 required M4 object/path/hash identities are locally present.
Current read-only GitHub branch metadata confirms the original retention
carrier `work/resumable-3w-hpo-sdumont2` at `b5800be082cb2b1d5e3cf6df53ffa91cc199b219`.
Four required pins are its ancestors; the fifth is retained through main.
This supports all-branches historical distribution including that carrier and
main. It is not a fresh-clone execution certificate; a shallow or integration-
only checkout is not equivalent. Missing originals must fail rather than fall
back to current source. The frozen proposal/map records the exact historical
object requirements. Applying the approved verification extension does not
supply missing objects or original inputs and does not certify a fresh clone.

## Preserved unresolved scopes and publication decision

Task-13 remains blocked on exact original
`.omo/evidence/resumable-3w-hpo-sdumont2/task-13/reproduce-storage-blocker.py`
provenance/distribution. No exhausted helper search was repeated, mutable helper
executed, historical oracle replaced or full 106-case lifecycle claimed.
Checkpoint 9's contract decisions remain deferred, with their existing
comparison in the record. Stage-2 shared/GPU admission, five real-cache data
identities, full segmented launch/restart, external data/models, independent
backup/restore and retirement retain their recorded dispositions. No working
area is declared safe to retire.

[PR #35](https://github.com/samaronejr/offshore-dl/pull/35) is a separate
OPEN/DRAFT revision, `fbad29de1f45b169468ae9f7edfbdefbf56abcdb`, on
`forecasting/preprocessing-audit`, base `3d2cee59`. At the read-only refresh it
had fifteen PR-only commits; integration through `215b1088` had 38
integration-only commits, with the authoritative base as merge-base. Its
reported failing checks belong to that PR revision. It neither contains this
integration nor inherits these test receipts. Its old four-commit/no-HPO body
is not a description of the integrated source.

Publication already created existing draft PR #36, titled “Consolidate
classification and forecasting workflows with preserved provenance.” The
current authorization permits one ordinary non-force update of its existing
branch with this bounded patch set, after final checks, while retaining the
original scientific source identities and explicit CI/historical blockers.
Keep both the draft state and PR #35 unchanged. No new PR, ready/merge action,
manual CI rerun, experiment or cleanup is part of this repair.

Detailed receipts remain local and ignored, and the owned verification inputs
remain outside protected input paths. The compact tracked package makes the
claims reviewable; it does not publish those assets or certify independent
backup. The bounded finalization stops with the exact remaining requirements
above, rather than starting another audit or broad cleanup.
