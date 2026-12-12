# Next steps for offshore-dl consolidation

Prepared on 2026-10-03 following the bounded local implementation handoff.
This document explains the remaining work, its dependencies, and the decisions
needed to continue. Creating this document does not authorize environment
changes, disputed scientific-policy ports, remote writes, experiment launches,
evidence changes, or retirement.

The [consolidation record](consolidation-record.md) remains the primary record
of source mappings, verification outcomes, preservation risks, and approvals.
Use [PROJECT_MAP.md](../PROJECT_MAP.md) for the maintained classification,
forecasting, and CDF workflows. Future checkpoint results should be added to
the existing consolidation record rather than creating another audit series.

The governing instructions are the original
`CODEX_OFFSHORE_DL_CONSOLIDATION_PLAN.md` and
`CODEX_OFFSHORE_DL_IMPLEMENTATION_APPROVAL.md`, supplied in
`/home/samarone/Documents`. The addendum's sections 5, 6, and 8 establish the
scientific-decision, environment, and operational boundaries described below.

## 1. Starting point and what the previous checks establish

The previous handoff contains 28 local commits on
`integrate/offshore-dl-consolidation-20261003`, in
`/home/samarone/Documents/offshore-dl-consolidation-20261003`.

| Identity | Recorded revision |
| --- | --- |
| Approved original base | `3d2cee59ae8a06e1f4630c8508cd36174d55f03e` |
| Last fully tested source | `9395ac94b37c7575a1ed64f14eba4f67bb556969` |
| Previous handoff commit, documentation only after that source | `51fb77b5d2c961a83e3870da7624f6cd53d761be` |
| Preserved older local `main` | `1add9dfab61366e3c4038b460e1fd7b415fc8bb5` |

These identify the completed handoff snapshot. Later documentation commits do
not retroactively change which source was tested. Before future implementation,
verify the integration HEAD and affected source hashes without resetting it or
repeating the full Phase-0 discovery.

| Check | Recorded outcome | Practical meaning |
| --- | --- | --- |
| Original-base regression arm | 860 passed, 8 failed, 6 skipped | The baseline is explicitly failing. |
| Final-source regression arm | 2,198 passed, the same 8 failures and 6 skips, plus 63 passed subtests | No introduced runtime failures or collection errors in the exercised scope. |
| CLI and syntax | 17 CLI help routes; 191 Python, 8 shell, and 3 configuration checks pass | Imports and bounded entrypoints work in the checked environment; this does not certify production execution. |
| Type checking | 347 inherited errors, zero introduced error signatures | Existing type debt remains. |
| Lint | 154 findings: 135 inherited and 19 explicitly held | The lint gate is nonclean. The nineteen findings require the separate handling below. |
| Type warnings | 9,148 total | Includes 5,514 new-file warnings and 474 unmatched shared-file warnings; these are not silently classified as inherited. |
| Protected acceptance cases | 108 remain unrun | External numerical and data-dependent acceptance is still open. |

The implemented capabilities include reused maintenance/RAM repairs,
forecasting profiles, train-pool HPO/MASE and zero-shot code, Stage-1
checkpoint/replay/producer/lineage support, RF's separate CPU route, and
Stage-2 cache/grant/fixed-CPU leaves. Those successful leaves do not close the
blocked launch, scientific-policy, external-data, or retirement gates.

## 2. Order of work and independent progress

Start with the verification-environment proposal because it can unblock the
audited forecasting launch bundle without selecting a scientific policy.
Prepare the other decisions independently when their required inputs are
available.

| Workstream | Immediate next deliverable | What it can unblock | Boundary before execution |
| --- | --- | --- | --- |
| Environment | Exact separate CPU verification-environment proposal | Collection and verification of audited forecasting launch tests | Approval for the exact environment/dependency change |
| Historical helper | Provenance-verified original task-13 helper and a fixture safety review | Full segmented-launcher acceptance, then dependent shared/GPU integration | Original bytes and distribution authority; additional approval for any newly required side effects |
| Scientific alternatives | A decision for each disputed contract, with examples and compatibility rules | Only the source groups that actually depend on the selected contract | Explicit approval for the selected alternative and scope |
| Lint | A contract-preserving repair or an explicit disposition for each held group | A clearer static/publication acceptance decision | Preserve behavior; any exception policy must be explicit |
| Review/publication | Exact local review package and proposed remote action | A separately approved push, PR update, or merge | Remote-write approval for that concrete action |
| Retirement | Path/ref-specific preservation and restoration proof | A separately approved removal of an exact entry | Restoration, execution dependencies, and removal approval |

A blocked helper does not prevent preparing the environment proposal. A
scientific-policy decision does not automatically authorize dependency changes.
Backup gaps block retirement and evidence relocation, while independent local
code work can continue within its approved boundaries. Stop only work that
depends on an unresolved input or an introduced regression.

## 3. Separate CPU verification environment

### 3.1 Why this is the first checkpoint

Both approved unchanged CPU environments lack the `jsonschema` distribution
and module:

- `/home/samarone/Documents/final_msc_prh-rrv1-ram-phases1-3/.venv`
- `/home/samarone/Documents/rrv1-3w-hpo-resume-worktree/.venv`

Their checked Python version is 3.11.14, their Torch build is 2.5.1+cpu, and
their installed metadata matches all 140 CPU pins and the locked TiRex identity.
Switching between these two environments does not supply the missing package.
The second environment was checked for imports and availability, not used as
another regression arm.

The mandatory original test
`tests/test_fhpo_manifest_and_receipt.py:21` imports
`jsonschema.Draft202012Validator`. This test belongs to the held forecasting
launch bundle; installing a package would not itself integrate that bundle.
The recorded source range is
`f2daf1cf5b55735a35f10a03453f77e5be782c73..5c97f2da55d64a9805443a394060dfd359c1ddda`.
It includes audited launch/batch, budget, imputer, and admission behavior beyond
the train-pool HPO/MASE leaf already integrated.

The addendum requires a separate dependency/environment proposal. Installing
into a borrowed environment, stubbing the validator, skipping the mandatory
test, or excluding it to obtain a pass would not satisfy that requirement.

### 3.2 What an approvable proposal must specify

The next deliverable should resolve these fields before asking for installation
approval:

1. **Exact destination and interpreter.** Choose a new, absent environment
   path and record Python identity. Keep both borrowed environments and their
   editable bindings unchanged. Reuse the existing integration and baseline
   worktrees.
2. **Original lock identity.** Record the bytes/hash of
   [requirements/cpu.lock.txt](../../requirements/cpu.lock.txt), the existing
   package pins, CPU Torch build, and VCS identities. Consult the existing
   [environment guidance](../environment.md).
3. **Exact additional dependency closure.** Select and pin a compatible
   `jsonschema` version and every additional transitive dependency. Check
   official package metadata when resolving compatibility. Record distribution
   sources and hashes. A compatible version has not been selected in this
   document.
4. **Conflict handling.** If resolution requires changing an existing pin,
   stop and report the exact conflict. Do not silently upgrade packages or
   rewrite a repository lock. A verification-only manifest and any repository
   dependency change are separate proposed scopes.
5. **Creation and verification commands.** State the exact proposed commands,
   temporary/cache destinations, runtime restrictions, and expected outputs.
   Any package retrieval needed to create the environment must be disclosed;
   subsequent scientific test execution remains CPU-only and offline.
6. **Retention.** Keep the environment and its verification receipts until a
   later lifecycle decision. Creating it does not imply permission to delete
   either old environment or any worktree.

This is a proposal specification, not a ready-to-run installation recipe.
The unresolved version, dependency closure, and destination must be made
concrete before the separate approval.

### 3.3 Checks after the environment is approved

Verify the new interpreter and complete installed dependency inventory. Check
that all original pins remain exact and that the actual
`jsonschema.Draft202012Validator` imports and validates controlled valid/invalid
inputs. Record the module paths and real distribution versions.

For each test arm, bind `PYTHONPATH` to that arm's source. Verify parent imports,
a fresh child using the selected executable, and an actual pytest subprocess
through the existing subprocess helper. A correct parent import alone is
insufficient. Preserve no-bytecode/cache restrictions, empty GPU visibility,
offline backend settings, and bounded CPU threads.

Inspect the held launch fixtures before running them. Their scheduler/container
commands must resolve to reviewed fakes, and outputs must use owned temporary
paths. Reuse their existing infrastructure rather than replacing it with a new
framework.

Run the relevant original-base and candidate checks in the same new environment.
The earlier 860/2,198 results belong to the earlier environment and cannot be
combined with new-environment results as a single comparison. For tests absent
from the original base, report original-source contract comparisons separately
from baseline tests.

Resolve exact filenames from the immutable source range, port each coherent
capability with its tests/configuration, and reconcile shared HPO files with
classification behavior. Fix introduced regressions before adding dependent
code. Do not replace `run_optuna_hpo.py`, `optuna_objective.py`, or
`optuna_utils.py` wholesale with another branch's file.

**Completion condition:** the missing dependency is genuinely present, test
collection succeeds, relevant controlled launch/receipt tests pass, and
same-environment comparisons show no introduced regression. Missing policy
artifacts or real assets remain separately blocked even if this gate succeeds.

## 4. Original task-13 helper and remaining 3W launch integration

### 4.1 The precise source-distribution gap

`tests/test_stage1_rejection_classification.py::storage_rejection` reads and
executes the `CHILD` string from:

```text
.omo/evidence/resumable-3w-hpo-sdumont2/task-13/reproduce-storage-blocker.py
```

The original helper is absent from the integration tree and immutable source
`b5800be082cb2b1d5e3cf6df53ffa91cc199b219`. Fetching that commit alone therefore
does not supply it. The full launcher gate's 106 AST-enumerated cases have not
been reported as executed acceptance tests.

The reviewed storage-qualification leaf already passed 18 methods plus 63
subtests. That leaf's synthetic success does not prove the missing helper's
historical identity or the full launcher/restart lifecycle.

### 4.2 What valid recovery requires

Use a bounded search for this exact helper in known, authorized immutable
archives or original published verification artifacts. Do not restart the
repository-wide inventory or access remote machines without authorization.

For a recovered candidate, record its original location, producing context,
receipt/manifest association, bytes, and checksum. Compare it with independent
historical provenance. A checksum calculated only from the candidate establishes
its present bytes; it does not establish that those are the original bytes.

If a candidate is available only as mutable dirty/untracked work, preserve it
and record that limitation. Do not treat it as an authorized immutable port
source. A newly written equivalent, an extracted substitute, or a reconstructed
oracle cannot silently replace the original helper. If original identity cannot
be established, this gate stays blocked.

Any required restoration or packaging must identify an approved destination
without overwriting historical evidence. Make the verified distribution
available to a fresh checkout; dependence on one workstation's ignored folder,
reflog, or rescue ref is not reproducible availability.

### 4.3 Recovery does not automatically authorize execution

Inspect the complete helper, its `CHILD` code, and its callers before execution.
Determine whether it needs privileged mounts, `unshare`, real filesystem
exhaustion, non-owned paths, a live scheduler, containers, or remote resources.
Those effects are not automatically authorized by recovering the source.
Report any additional boundary rather than running an unsafe probe or replacing
its historical oracle with a synthetic approximation.

Adapt surrounding QA only where its contracts permit: select the explicit
interpreter, confine outputs to owned temporary paths, and use reviewed fake
scheduler/container responders. Existing fixtures that write historical QA
paths need isolation before execution. The sourced gate union also requires a
fake `scontrol` alongside the other scheduler fakes.

### 4.4 Integration order once the gate is genuinely unblocked

First finish the recorded Stage-1 launcher/restart slice:

- `scripts/slurm_hpo_3w_segment.sh`
- `scripts/slurm_hpo_3w_segment_cpu.sh`
- `scripts/submit_hpo_3w_segments.sh`

Use the original Stage-1 history at `b5800be0` and Stage-2 history at `aaef15fc`
as immutable source leads, resolving their full identities and filename scopes.
Retain the eight Stage-1-only repairs while integrating the twenty-three
Stage-2-only capabilities. RF must keep its separate CPU route. Review the
spooled-Slurm project-path fallback instead of assuming a submitted script
always runs from its repository location.

After the launcher gate passes, integrate its dependent shared/GPU leaves from
the recorded Stage-2 source. Known source paths include
`src/offshore_dl/data/shared_feature_cache.py`, `scripts/lib/stage2_gpu.py`,
`scripts/slurm_hpo_3w_segment_shared.sh`, and `tests/test_stage2_gpu_lane.py`.
Resolve the complete import/fixture/configuration closure before staging.
The recorded 35-case fake-GPU preflight gate remains unverified; fake-GPU
acceptance is distinct from actual GPU or cluster behavior.

Keep Stage 1/Stage 2, fixed-configuration/HPO, feature/window identities, and
grant/budget protocols separate. Reuse the existing cache, grant parser,
allocation gates, and producer interfaces. The fixed-CPU leaf is already
integrated and should not be rebuilt to accommodate another lane.

**Completion condition:** independently verified original helper distribution,
reviewed fixture effects, applicable original acceptance cases executed, no
introduced cross-track regression, and exact source-to-integration mappings.
Real-data wiring and historical report inventories remain separate requirements.

## 5. Checkpoint 9 scientific decisions

Checkpoint 9 was explicitly excluded from an automatic multi-commit port.
Git ancestry or an unmatched patch does not determine scientific equivalence.
The alternatives are preserved in the
[existing decision note](consolidation-record.md#pending-scientific-decision-note).

| Alternative | Current recorded contract | Decision and scientific consequence |
| --- | --- | --- |
| Canonical identity, R31A `a075cd1321c46421215be38aba207687f8c84408` | Successful held-out evidence already checks unique nonnegative row indices, finite horizon rows, declared counts, and applicable profile/fit witnesses. | Decide whether canonical well/origin identity becomes a coordinated producer/dataset/consumer contract. This can change which evaluation populations are comparable. |
| Claim tuple and aggregation, R31B `490f47b942e4d0dae04df81dfef0fc7326196854` / R32 `ed16fba2eafc1932013bcfc8b0297ac78a84259f` | The recorded comparison shows `_eligible_evidence({"status": "ok"})` returning true under legacy unreported-metadata policy; explicit nonclaim diagnostic rows are refused. Artifact identity checks still apply before real ranking. | Decide whether all four fields, `status`, `claim_grade`, `nonclaim_reason`, and `max_samples`, must be present and consistent, and whether malformed-only aggregation quarantines stale outputs. This changes legacy eligibility/publication behavior. |
| Atomic rollback, R31C `a2df25019ecfbaf8341431a6a0bd819cd3f74dd8` | Current rollback can remove the public target and restore an earlier snapshot. | Decide the recovery semantics when a newer writer occupies that target. The proposed Linux `renameat2(RENAME_NOREPLACE)` approach needs race/platform validation. It changes publication engineering, not metric definitions, but remains withheld. |
| R33 and R21/R23/R25/R27/Todo-16 work | Original committed identities and dirty working alternatives are preserved. | Choose only a precisely reviewed committed repair; do not collect dirty variants or treat every unmatched commit as approved missing code. Full identities remain in the consolidation record. |

For each decision, prepare a small comparison containing current behavior,
the desired invariant, a valid example, a malformed/missing-field example,
compatibility for old artifacts, exact affected files, and focused tests.
For publication races, use controlled concurrent writers in disposable paths
and verify that rollback preserves the intended owner/newer-writer behavior.

Approval must identify the chosen contract and its scope. Choosing a stricter
future producer contract does not authorize rewriting sealed historical
artifacts, source pins, or validity labels. Preserve the existing shared
missingness helper unless a separately justified repair requires a change.

If a downstream capability depends on one of these decisions, name that exact
dependency. Continue independent approved code while it is pending. If the
decision is to defer an alternative, record the deferral and do not claim the
entire repository is scientifically reconciled.

## 6. The nineteen held lint findings are a separate problem

The earlier mechanical follow-up removed 100 findings. The remaining nineteen
were retained because an automatic style change could alter a contract or
import identity. They were not suppressed or accepted as a clean lint gate.

| Rule | Count | Preserved behavior | What a repair must demonstrate |
| --- | ---: | --- | --- |
| `TRY004` | 12 | Existing malformed-input paths raise `ValueError`, including callers that catch it and record refusal behavior. | Same exception class, messages, catch/refusal path, and artifact effects. Replacing it with `TypeError` merely to satisfy lint changes behavior. |
| `PLC0414` | 2 | Identical-name aliases expose public reexports to callers/type checking. | Preserve the public import contract and type visibility; do not restrict exports incidentally. |
| `B010` | 1 | `setattr` exercises refusal by a frozen dataclass. | Preserve the negative probe. Direct assignment adds a readonly type error; `object.__setattr__` bypasses the behavior being tested. |
| `I001` | 4 | Combined `sweep_utils` imports preserve module identity. Splitting aliases expanded existing import diagnostics by 28. | Preserve supported script/package import behavior and callable identity, with no unexplained new type diagnostics. |

Fifteen are introduced lint debt: thirteen in new files and two in shared
files. The four import blocks already failed ordering at base, but their
contents changed, so they remain explicitly held rather than waived wholesale.
The other 135 final lint findings have recorded original-base provenance.

Exact held locations at tested source `9395ac94`:

| Path | Lines | Rule/count |
| --- | --- | --- |
| `scripts/lib/stage1_segment_evidence.py` | 234, 244, 261, 391, 405, 437, 484, 649, 652, 656 | `TRY004`, 10 |
| `scripts/aggregate_forecasting_results.py` | 456 | `TRY004`, 1 |
| `scripts/sweep_utils.py` | 253 | `TRY004`, 1 |
| `src/offshore_dl/training/stage1_claim_contract.py` | 16, 19 | `PLC0414`, 2 |
| `tests/test_stage1_segment_contract.py` | 206 | `B010`, 1 |
| `scripts/run_production_ganymede.py` | 38 | `I001`, 1 |
| `scripts/run_production_inner_mongolia.py` | 38 | `I001`, 1 |
| `scripts/run_production_spe_berg.py` | 38 | `I001`, 1 |
| `scripts/run_production_volve.py` | 38 | `I001`, 1 |

Use those locations as source-snapshot references; line numbers may move in
future edits. The full contexts and reasons are retained in
`/tmp/offshore-dl-consolidation-20261003/final-static/final-followup/held-locations.md`
and the corresponding static report.

Try a bounded contract-preserving repair with existing utilities and tests.
Verify negative behavior, public imports, parent/child imports, and relevant
CLI routes before calling it complete. Compare Ruff and basedpyright using
identical tool versions and diagnostic contexts, not just totals.

If a safe repair cannot be demonstrated, leave the finding visible and document
why. A future owner-approved narrow lint-policy exception would be an explicit
policy change with retained justification; it would not turn the source into
zero-debt code. Do not disable a rule broadly, add blanket suppression, obscure
the code to evade the checker, or weaken assertions to manufacture a pass.

Resolving these nineteen does not automatically remove the 347 inherited type
errors or the warning debt. Those are separate scopes, not an invitation to
start a repository-wide typing cleanup. Lint disposition also does not choose
any checkpoint-9 scientific policy.

## 7. Review the local sequence and prepare publication

### 7.1 Concrete review package

Review the completed 28-commit handoff plus any subsequently approved coherent
commits. Keep their history intact. The package should contain:

1. Exact original base, candidate SHA/tree, and source-to-integration mappings
   with changed filenames and any adaptations.
2. Current classification/forecasting/CDF entrypoints from the project map,
   with shared components retained in the existing package modules.
3. Same-environment baseline/candidate commands, dependency identity,
   parent/child import proofs, and exact pass/failure/skip/collection identities.
4. Historical M4 source-object and artifact checks separately from current-code
   regressions. Required original history must be distributed to fresh checkouts;
   local rescue refs or reconstructed tree-equivalent commits are insufficient.
5. Explicit remaining lint/type debt and unrun scientific/external gates.
6. A proposed remote action naming repository, branch/PR, exact commit, intended
   scope, and what will remain unresolved.

After a meaningful source or environment change, rerun the affected tests and
the relevant final cross-track comparison. A documentation-only change with
identical tested source bytes does not require repeating the full model suite.
Do not drop inherited failures, edit a failure baseline, or relax tolerances to
create an all-green comparison. Fix introduced regressions before dependent work.

### 7.2 External gates remain explicit

| Protected unrun category at the previous handoff | Count |
| --- | ---: |
| Real-weight cases | 74 |
| Zero-shot CUDA case | 1 |
| External data/workbook/campaign cases | 28 |
| Real-data cache identity cases | 5 |
| Total | 108 |

Additional exact inputs include
`reports/forecasting_repair/forecasting_audit_spec.json` (original blob
`65d5f86a3408cd424f7b3a092c15e05826ebc004`) and the pinned real 3W dataset manifest
`186f8b43304988dc425587bd55c97b788478c7ac47992c28ed3c9ac2be050101`.
The policy artifact is absent from the base; it must not be manufactured or
silently copied into protected evidence. Physical workbook reconstruction,
completed-DL sample/metric equality, and real cache identity retain their
original acceptance requirements.

Synthetic CPU tests establish bounded code behavior. They do not establish
real-weight fidelity, GPU/kernel equivalence, full experimental numerical
equivalence, or scientific eligibility. Scope a publication claim accordingly.
A verified subset may be reviewed while other items remain blocked, but a
complete-consolidation claim requires resolving the applicable open contracts.

### 7.3 Remote action is a separate final decision

The existing PR #35 replacement text is a local draft in the consolidation
record. It describes that PR's recorded head, not this integration branch.
Before proposing a remote action, refresh only necessary read-only metadata:
current main, target PR head/base, and relevant hosted CI. Do not silently change
the approved integration base if main has advanced.

Keep local integration results distinct from hosted CI for another revision.
The recorded PR snapshot was a draft with red Blocking CI; a later metadata
check must report its actual current state. Do not rewrite its published history
for presentation, amend earlier integration commits, or merge into the older
local `main`.

Only after the exact reviewable action is prepared should remote-write approval
be requested. Pushes, PR creation/edits/merges, and remote ref writes remain
outside the existing local approval. Routine successful local checkpoints do
not need repeated permission handoffs.

## 8. Retirement remains last

The three rescue refs anchor original Git objects locally. They do not preserve
dirty/untracked/ignored files, external datasets, database consistency,
container images, or remote execution dependencies. Source integration and
patch equivalence alone therefore do not make a worktree disposable.

Use the existing path/ref-specific proposal in the
[consolidation record](consolidation-record.md#pr-and-retirement-proposals).
Do not create a deletion quota or repeat the entire branch/worktree discovery.
For each proposed retirement, establish:

- Useful code is integrated, deliberately deferred, or independently retained
  with its original identity and an explicit disposition.
- Dirty/untracked/ignored content and external dependencies are identified and
  preserved without disturbing active working areas.
- Any changing database has a consistent snapshot rather than a live-file copy.
- A genuinely independent backup destination exists, and restoration into a
  separate location has been verified with checksums and required access.
- Needed containers/environments remain usable or have a demonstrated recovery
  path. The borrowed environments cannot be retired merely because their code
  is integrated.
- Active jobs, restart paths, watchers, mounts, and other execution dependencies
  are resolved through authorized checks. Missing job information is unknown,
  not evidence that nothing is running.
- The exact path/ref and removal action have separate approval.

The two inaccessible registrations remain UNKNOWN. Keep them and all other
protected entries until their specific preservation/dependency gaps are closed.
The temporary baseline and local verification artifacts also require a retention
decision; they are not independent backups.

Backup/storage redesign, evidence migration, unapproved remote-machine access,
job cancellation, pruning, garbage collection, and branch/worktree deletion are
not consequences of creating this document or completing a source integration.
Preservation gaps continue to block retirement without blocking unrelated
approved local code work.

## 9. Checkpoint reporting and the next concrete deliverable

At each meaningful checkpoint, report the exact source/environment identities,
completed local commits and filenames, verification outcomes, original-source
mappings, inputs still missing, and any specific approval boundary. Keep
execution status, scientific eligibility, and source-integration status distinct.

Use this reporting shape:

| Field | Required content |
| --- | --- |
| Completed | Implemented capability or prepared decision; actual commit if any |
| Authority | Original source(s), candidate SHA/tree, and relevant approval |
| Verification | Exact commands/environment/import roots and pass/failure/skip/unrun identities |
| Preservation | Protected files/pins/refs unchanged and temporary-output scope |
| Blocker | Missing artifact/dependency/contract/authority, with the affected downstream work |
| Next step | One bounded action and the evidence needed to finish it |

The next concrete checkpoint is an exact separate CPU verification-environment
proposal: destination, interpreter, unchanged lock identity, fully pinned
`jsonschema` dependency closure, conflict results, creation commands, runtime
preflight, and bounded test selection. Once that proposal is complete and its
environment change is approved, audited forecasting integration can resume.
Original-helper recovery, scientific decisions, and lint disposition can be
prepared independently without expanding into another repository-wide audit.
