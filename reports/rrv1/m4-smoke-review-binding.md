# M4 functional-smoke review binding

This document is the reviewer handoff for the bounded M4 functional-smoke
profile. It is evidence binding, not execution authority, governance approval,
or a performance claim.

## Frozen evidence identity

- `evidence_commit=2b07378cb9d13bad15acef128f9534543a51038e`
- `evidence_tree=1e2928f785e5cc0e419299eef30748f0e3677e75`
- branch: `rrv1/m4-functional-smoke-profile`
- pull request: `#32` (`OPEN`, draft, unmerged when this binding was authored)

The commit and tree above were read with `git rev-parse HEAD` and
`git rev-parse HEAD^{tree}` **before this file existed**. They include the
todo-12 Task F publication and the todo-13 inert smoke manifests and negative
matrix. They are the only evidence identity reviewed by this document.

The commit that first added this file,
`28d6acb8bbaa6679a8ac12e79fa40c0a5c00825e`, is intentionally a descendant of
`evidence_commit`; it is not the evidence commit and must never be substituted
for it. Its subject is exactly
`evidence(rrv1): smoke readiness review binding`. Embedding that binding commit
here before it existed would have created a self-reference. The eventual
accepted head and exact-head `Blocking CI` verdict must be read from the
immutable GitHub records on PR #32 and its Actions run, including any
owner-authorized forward recovery history.

## Bound technical evidence

### Task F measured-SIF path

- Task F source commit: `9f4ecde6605a092ce65aef9fa0890ce347095cd2`
- Task F source tree: `34d39f33a5a47fd83a413cb722bb3fff0b21c3b5`
- Task F evidence publication commit:
  `cd095c9c9914e083c40ed23da12ac3402a9e7505`
- Forward-only publication-log completion commit:
  `25c4d037c8055d45311bbe15278c9da9400a4694`
- Campaign: `rrv1-smoke_cdf-20260824T000409Z`
- Attempt:
  `rrv1-smoke_cdf-20260824T000409Z/cdf/lstm/anomaly/na/na/na/42/attempt-1`
- Tracked bundle: `reports/rrv1/task-f-smoke/bundle`
- Execution result: `run_rc=0`
- Lifecycle: `planned -> submitted -> running -> completed_unvalidated`, then
  validator verdict `complete`
- Smoke validator: `PASS`; checkpoint reopen: `PASS` (8 tensor objects)
- Offline attestation against
  `configs/trust/google_oidc_roots.json`: `PASS`
- Core closure: 5/5 files matched their recorded SHA-256 and byte counts
- Cleanup: controller, outer guard, and independent final status all
  `TERMINATED`

The signed attestation was cryptographically verified offline against the
pinned Google anchor before its JWT payload was parsed. The verified timing
operands are:

- `exp=1787533571` (`2026-08-24T01:06:11Z`)
- `exp_plus_300=1787533871` (`2026-08-24T01:11:11Z`)
- `cd095c9_commit_epoch=1787533934` (`2026-08-24T01:12:14Z`)
- `1787533934 > 1787533871`: `true`

The successful exact-head CI run's server-side `run_started_at` is checked after
the authorized corrective push and recorded in the untracked todo-14 handoff
receipt. It must also be strictly later than `exp_plus_300`; this document does
not invent that future run identifier or timestamp.

### Inert six-cell smoke manifests

| Family | Stored manifest | Canonical `content_hash` | Cells |
|---|---|---|---:|
| `smoke_fc` | `reports/rrv1/m4-smoke-manifest-fc-9f4ecde6605a.json` | `sha256:ec02d1c2ff1684454765dfb49bcdedc5949ab67aa679af897853bef801c1fb86` | 3 |
| `smoke_3w` | `reports/rrv1/m4-smoke-manifest-3w-9f4ecde6605a.json` | `sha256:009c98b0748a1ea413449cec732325a463759f3ab10097cf38129d775af5d74f` | 2 |
| `smoke_cdf` | `reports/rrv1/m4-smoke-manifest-cdf-9f4ecde6605a.json` | `sha256:fb94ae2d2b4b67a56008c9a22879f4a4750df73dff4d915ab0799319be6d98d7` | 1 |

All three stored manifests reconstruct to their canonical identities. They are
inert exports with no attempt authority. The matrix reports
`probes=20 rejected=20`; probes 1-19 use hash-consistent mutations and probe 20
is the stale-content-hash control. No `manifest.json`, `events.jsonl`,
`state.json`, `controller.json`, or `.controller.lock` authority survives under
`reports/`.

### Local and hosted gates

Before the binding commit, the exact explicit 19-suite local gate passed 893
tests, and the affected evidence/binding/smoke suites, Ruff, compileall, diff,
policy, scope, authority-marker, and forward-only-history checks are required
to pass again. Acceptance additionally requires the successful correction
head's single exact-head `Blocking CI` match to complete with:

- exactly 29 jobs, all 29 with conclusion `success`;
- hosted baseline contexts `28 == 28`;
- `new_failure_node_ids=[]`;
- `resolved_node_ids=[]`;
- collection errors `0`; and
- Ruff `introduced_count=0` with status `pass`.

Those hosted facts belong to the final exact-head GitHub run and the untracked
handoff receipt, not to the frozen pre-document evidence tree.

### Owner-authorized CI recovery

The first todo-14 push published binding commit
`28d6acb8bbaa6679a8ac12e79fa40c0a5c00825e`. Its exact-head `Blocking CI` run
`32681483938` completed with 29 jobs: 28 succeeded and only `ruff-delta` failed.
The retained Ruff report records one introduced diagnostic, `UP033`, in
`tests/test_m4_smoke_manifest_binding.py`: use `functools.cache` instead of
`functools.lru_cache(maxsize=None)`.

That failed run is historical evidence and does not satisfy this binding. The
owner subsequently authorized exactly one smallest forward correction commit
and one normal corrective push, without amend, rebase, reset, squash, or force.
The correction changes only the equivalent unbounded memoization spelling and
this recovery record. It does not rebind `evidence_commit` or `evidence_tree`.
Only the later successful exact-correction-head `Blocking CI` run can satisfy
the hosted acceptance criteria above.

The protected-worktree sentinel was also checked read-only before this binding:
branch `fkmad-improvement`, HEAD short `d2c91de3`, tree short `5118270e`. It is
outside this evidence tree and is not authority for it. The same plan-defined
identity check must be repeated after final CI and recorded in the untracked
handoff receipt; any change is a failure.

## Scope and authority state

`functional_smoke_test_only=true`

`effective=false`

`m4_launch_authorized=false`

`m4_authorized=false`

`promotion_allowed=false`

`claim_eligible=false`

`claim_grade=false`

This evidence demonstrates bounded mechanics only. It authorizes no M4 launch,
HPO, aggregation, FK-MAD operation, model promotion, publication claim,
performance interpretation, or governance action. The single Task F cell is
functional smoke evidence, not benchmark or claim-grade evidence. The three
six-cell campaign manifests remain inert and were not launched.

The standing disposition is exactly:

```text
M4_READY_TECHNICALLY_CANDIDATE (smoke)
M4_HOLD_PR_UNMERGED
M4_HOLD_GOVERNANCE
```

PR #32 must remain open, draft, and unmerged. A successful technical gate does
not clear either hold.

## Governance review continuity

Issue #17 requires named, independent human engineering and scientific review;
automation and AI-assisted review cannot satisfy either signature. The prior
canary review comments and rejection statements were bound to the superseded
`e4b03de0a16030eae57e5417e198e860b69341ec` source and
`fea0cf1b31fb1d63e5591df2ef23e859df75d060` tree. They are retained as history
but cannot be copied, inferred, or represented as review of this smoke evidence.

Both templates below are rebound to the exact current evidence commit and tree.
They are deliberately unsigned. Placeholder text is not a signature, approval,
identity, independence determination, decision, or timestamp.

### Independent human engineering review — unsigned template

```text
I, <human engineering reviewer name>, independently reviewed the M4 functional-
smoke technical evidence bound to evidence commit
2b07378cb9d13bad15acef128f9534543a51038e and tree
1e2928f785e5cc0e419299eef30748f0e3677e75.

Independence from the repository owner and PR author: <human-supplied basis>.
Decision: <ENGINEERING_APPROVE or ENGINEERING_REJECT>.

This decision concerns bounded functional-smoke mechanics only. It does not
authorize performance claims, aggregation, scientific promotion, an M4 launch,
or merging PR #32.

Reviewer signature: <human-supplied signature>
Signed UTC: <human-supplied timestamp>
```

Signature status: `ENGINEERING_UNSIGNED`

### Independent human scientific review — unsigned template

```text
I, <human scientific reviewer name>, independently reviewed the scientific
scope of the M4 functional-smoke evidence bound to evidence commit
2b07378cb9d13bad15acef128f9534543a51038e and tree
1e2928f785e5cc0e419299eef30748f0e3677e75.

Independence from the repository owner and PR author: <human-supplied basis>.
Decision: <SCIENTIFIC_APPROVE or SCIENTIFIC_REJECT>.

This decision concerns whether the evidence is correctly limited to functional
smoke. It does not make the evidence claim-grade, approve model performance,
authorize promotion or publication, authorize an M4 launch, or merge PR #32.

Reviewer signature: <human-supplied signature>
Signed UTC: <human-supplied timestamp>
```

Signature status: `SCIENTIFIC_UNSIGNED`

Until eligible humans complete both rebound templates against the exact frozen
identity above, `M4_HOLD_GOVERNANCE` remains in force. Regardless of later human
review, this task leaves `M4_HOLD_PR_UNMERGED` in force and delegates any merge,
undraft, launch, promotion, or governance decision to a separate owner action.
