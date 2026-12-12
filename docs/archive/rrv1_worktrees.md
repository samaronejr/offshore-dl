# rrv1 Worktree Hygiene Audit (Non-Destructive)

> **Issue:** I-16 — Worktree hygiene audit (non-destructive)
> **Campaign:** `rrv1-post-pr8-rerun-validation-20260813`
> **Audit date (UTC):** 2026-08-13
> **Audit worktree:** `/home/samarone/Documents/final_msc_prh-rrv1-main` @ `c006575a` (branch `rrv1/main-c006575a`)
> **Status:** INVENTORY AND RECOMMENDATION ONLY — no cleanup authorised, no cleanup performed.

---

## 🚫 Destructive operations executed: NONE

**Destructive operations executed: NONE.**

This audit executed only read-only inspection commands. The complete set of command families
used against every audited path was:

| Command | Why it is non-destructive |
|---|---|
| `git worktree list --porcelain` | Reads registration metadata only. |
| `git --no-optional-locks -C <path> rev-parse [--short\|--abbrev-ref] HEAD` | Ref resolution; no writes. |
| `git --no-optional-locks -C <path> symbolic-ref -q --short HEAD` | Ref read; no writes. |
| `git --no-optional-locks -C <path> status --porcelain=v1 [--untracked-files=all]` | `--no-optional-locks` suppresses the index stat-cache refresh write, so not even the index is modified. |
| `git -C <audit-worktree> merge-base --is-ancestor <sha> <ref>` | Pure graph query, run from the rrv1 worktree only. |
| `git -C <audit-worktree> for-each-ref` | Ref enumeration; no writes. |
| `test -d`, `ls`, `stat`, `du -sh`, `grep -rl` | Filesystem reads only. |
| `<path>/.venv/bin/python --version` | Interpreter version probe. |

**Not executed anywhere, at any point:** `git worktree prune`, `git worktree remove`,
`git worktree lock/unlock/move`, `rm`, `rm -rf`, `git clean`, `git gc`, `git prune`,
`git reset`, `git checkout`, `git switch`, `git stash`, `git rebase`, `git commit`,
`git add`, `git branch -d`, `git branch -D`, `git tag -d`, `git push`, `git remote prune`.

**The only file written by this audit** is this document,
`/home/samarone/Documents/final_msc_prh-rrv1-main/docs/rrv1_worktrees.md`, inside the rrv1
campaign worktree. Nothing was written to `/home/samarone/Documents/final_msc_prh`, to any
other audited worktree, or to `results/`, `mlruns/`, or `data/`.

---

## ☢️ `git worktree prune` is GLOBALLY FORBIDDEN

> **DO NOT RUN `git worktree prune` ON THIS REPOSITORY. EVER. NOT EVEN WITH `--dry-run` HABIT-CARRYOVER.**

The campaign plan states the prohibition verbatim (`.omo/plans/rrv1-post-pr8-rerun-validation-20260813.md`, Section 5 item 5):

> "The stale `/tmp` worktree registrations (e.g. `/tmp/atlas_base_4bbf981`) are left alone;
> `git worktree prune` is globally forbidden until I-16 completes with user sign-off, because
> prune is repo-global and prior campaigns depended on protected stale registrations."

Section 5 item 8 reinforces the only permitted mechanism:

> "rrv1 worktrees are removed only with `git worktree remove <path>` (never `prune`, never
> `rm -rf` of a registered tree) and only after their PR merges and their evidence is archived;
> each removal is logged in `docs/rrv1_worktrees.md`."

Three independent reasons, all confirmed by measurement in this audit:

1. **`prune` is repo-global, not path-scoped.** It cannot be targeted at one registration. A
   single invocation evaluates all 31 registrations at once, so the blast radius is the entire
   worktree set — including the protected primary tree's siblings.
2. **`prune` bypasses the human decision this document exists to inform.** Every disposition
   below is `*-PENDING-SIGNOFF` precisely because the sign-off has not been given.
3. **At least one registration is the sole anchor of a commit.**
   `/home/samarone/Documents/todo15-r26-qa-1APBnc/head` @ `d6e4e3e` is detached **and reachable
   from no ref whatsoever** (see [Orphan-risk analysis](#-orphan-risk-analysis)). Any operation
   that drops that registration makes `d6e4e3e` unreachable and therefore garbage-collectable —
   a permanent, unrecoverable loss of a commit cited in three evidence files.

No command anywhere in the [proposed cleanup section](#-proposed-cleanup-commands-not-executed--require-user-sign-off)
contains the word `prune`. If you ever see `prune` proposed for this repository, that proposal
is wrong.

---

## 📊 Measured counts and plan drift

The plan asserted a worktree count that does not match measurement. This is recorded as a
discrepancy, not silently reconciled.

| Source | Asserted / measured count | Date |
|---|---:|---|
| Plan fact **F3** (`Section: Grounding facts`) | 25 | 2026-08-13 |
| Plan **I-16** issue row (`Section 4`) — "Inventory 25 worktrees" | 25 | 2026-08-13 |
| M0 notepad `learnings.md` — "30 worktrees registered (plan said 25 -> drift)" | 30 | 2026-08-14 |
| I-16 task brief handed to this audit | 30 | 2026-08-13 |
| **This audit — measured** `git worktree list --porcelain \| grep -c '^worktree'` | **31** | **2026-08-13** |

**Drift: +6 versus the plan, +1 versus the M0 notepad and versus the I-16 task brief.**
The measured value **31** is authoritative for this document; every table below covers all 31.
The plan's `25` and the notepad's `30` should be treated as superseded. The `+1` step between
the M0 notepad reading and this audit is unexplained by any action taken here (this audit
created no worktree); it is most plausibly the `rrv1-main` worktree being counted inconsistently
across the two readings, but that is a hypothesis, not a measurement, and is left open.

A second, smaller drift was measured on the protected primary tree's untracked count:

| Source | `--untracked-files=all` count |
|---:|---:|
| Plan fact F1 | 17,050 |
| M0 notepad `learnings.md` | 17,057 |
| I-16 task brief | 17,057 |
| **This audit — measured** | **17,062** |

The default porcelain count is stable at **1,114** across all sources. The `-uall` drift is
consistent with ongoing `.omo/` operational-artifact accumulation and does not change policy:
the tree is read-only under either count.

---

## 🗂️ Disposition vocabulary

| Disposition | Meaning | Count |
|---|---|---:|
| `PROTECTED-NEVER-TOUCH` | Removal is prohibited outright. Either the tree holds irreplaceable uncommitted work, or its removal would destroy history irrecoverably. Not eligible for sign-off. | 2 |
| `ACTIVE-CAMPAIGN` | In active use by the rrv1 campaign right now. Not a cleanup candidate until the campaign closes. | 1 |
| `DISPOSABLE-PENDING-SIGNOFF` | Clean working tree, HEAD anchored by a durable ref, so `git worktree remove` would lose no history. Still requires explicit human sign-off before removal. | 15 |
| `STALE-REGISTRATION-PENDING-SIGNOFF` | Registration points at a directory that no longer exists on disk. | **0** |
| `UNDETERMINED` | Non-zero dirty count, or another unresolved factor. Uncommitted work is never disposable without human review. | 13 |
| | **Total** | **31** |

```mermaid
pie showData
    title Worktree dispositions (n=31)
    "DISPOSABLE-PENDING-SIGNOFF" : 15
    "UNDETERMINED" : 13
    "PROTECTED-NEVER-TOUCH" : 2
    "ACTIVE-CAMPAIGN" : 1
    "STALE-REGISTRATION-PENDING-SIGNOFF" : 0
```

### Notable negative finding: zero stale registrations

The I-16 task brief anticipated that several registrations would point at directories that had
disappeared — specifically `/tmp/atlas_base_4bbf981`, the `r31a3-gate.f8B1Fv/*` set, and the
`todo15-r26-qa-1APBnc/*` set. **Measurement contradicts that expectation.** All 31 registered
directories exist on disk (`test -d` returned true for every path), including
`/tmp/atlas_base_4bbf981`, which is present at 177 MB with an mtime of 2026-08-13 18:01.
Consequently the `STALE-REGISTRATION-PENDING-SIGNOFF` class has **zero** members.

Additionally, `git worktree list --porcelain` emitted **no** `locked` and **no** `prunable`
annotation lines for any registration — git itself currently considers none of the 31 to be
prunable. This independently corroborates the zero-stale finding.

`/tmp/atlas_base_4bbf981` carries a distinct volatility caveat: it lives on `/tmp` and may be
removed by the operating system on reboot or by tmpfiles cleanup, at which point its
registration would silently transition to stale. That future transition must **still** not be
resolved with `prune`.

---

## 🔍 Orphan-risk analysis

For each worktree HEAD this audit asked: *is this commit reachable from any ref outside the
per-worktree HEADs?* The reference set was all 34 tips under `refs/heads`, `refs/tags`, and
`refs/remotes`. A `YES` means `git worktree remove` on that path would be history-safe, because
a branch, tag, or remote-tracking ref still reaches the commit. A `NO` means the worktree HEAD
is the **only** thing keeping the commit alive.

| Path | HEAD | Detached? | Anchored by a durable ref? | Consequence of removal |
|---|---|---|---|---|
| `todo15-r26-qa-1APBnc/head` | `d6e4e3e` | Yes | **NO** | Commit becomes unreachable → GC-eligible → **permanent loss** |
| *(all other 30)* | — | mixed | YES | History preserved; only the checkout directory is lost |

`d6e4e3e` is cited in three evidence files under the protected tree:

- `.omo/evidence/todo15-security-filesystem-artifact-integrity-gate-review.md`
- `.omo/evidence/fix-codex-audit-errors-20260716/task-18-edr/raw/current-semantic-inventory.log`
- `.omo/evidence/fix-codex-audit-errors-20260716/task-19-auc-pr-r15/r14-artifact-git-forensics.txt`

An evidence ledger that references a SHA which no longer exists in the object database is a
broken provenance chain. This is exactly the failure mode the plan's Todo-1 disclosure
(`task-21-release-gate.json`, "No baseline was fabricated") records as permanent and
unrecoverable. `todo15-r26-qa-1APBnc/head` is therefore classified `PROTECTED-NEVER-TOUCH`
rather than merely `UNDETERMINED`.

A further 17 of 31 HEADs are **not** ancestors of `origin/main`, meaning their content exists
only locally. All 17 are branch-anchored except `d6e4e3e`, so removal is history-safe for the
other 16 — but none of them has been pushed, so a local object-database loss would be
unrecoverable from the remote. This is a standing argument for retention over reclamation.

---

## 📋 Full worktree inventory (all 31)

Measurement notes for reading the table:

- **HEAD (short)** and **Branch** are as reported by the worktree itself, not by the registration record.
- **Exists on disk?** is `test -d <path>`.
- **Dirty entry count** is `git --no-optional-locks status --porcelain=v1 | wc -l` (default untracked mode). For the protected primary tree the `-uall` count is given additionally.
- **Ev-refs** counts files under `.omo/evidence`, `reports/`, and `docs/` that mention the short SHA — a provenance-weight proxy, not proof of dependence.
- Rows are ordered by disposition severity, then by path.

| Path | Branch | HEAD (short) | Exists on disk? | Dirty entry count | Recommended disposition | Justification |
|---|---|---|:---:|---:|---|---|
| `/home/samarone/Documents/final_msc_prh` | `fkmad-improvement` | `d2c91de` | YES | **1114** (`-uall` 17062) | `PROTECTED-NEVER-TOUCH` | Primary working tree; the single largest body of uncommitted work in the repository (1,114 tracked-dirty entries, 17,062 including untracked). Plan Section 5 item 5 declares it read-only in absolute terms and prohibits `checkout/switch/reset/stash/clean/rebase/commit/add/worktree prune` on it and its branch. Holds the un-ported `tests/test_sweep_utils.py` `parse_horizons` additions (WS3 decides their fate by re-authoring, never by extraction). 18 GB, includes `data/raw` + `data/processed` + `results/` + `mlruns/`. Ev-refs 22. Not eligible for sign-off under any circumstance. |
| `/home/samarone/Documents/todo15-r26-qa-1APBnc/head` | *(detached)* | `d6e4e3e` | YES | 0 | `PROTECTED-NEVER-TOUCH` | **Sole anchor of its commit.** `d6e4e3e` is detached and reachable from none of the 34 durable refs; removing this registration orphans the commit and makes it garbage-collectable. It is cited by 3 evidence files (Ev-refs 3), so orphaning it would break a live provenance chain irrecoverably. Clean tree (dirty 0) is irrelevant here — the risk is history destruction, not work loss. 177 MB. Not eligible for sign-off until the commit is first anchored by a durable ref (see [Preconditions](#preconditions-before-any-sign-off)). |
| `/home/samarone/Documents/final_msc_prh-rrv1-main` | `rrv1/main-c006575a` | `c006575` | YES | 0 at audit start | `ACTIVE-CAMPAIGN` | The live rrv1 campaign integration worktree, created at M0 from the exact PR #8 merge SHA `c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86` (tree hash `dd4d9f21…`). It is the designated home for all rrv1 PR work and hosts this very document. Measured dirty 0 immediately before this file was written; writing `docs/rrv1_worktrees.md` makes it 1 untracked entry, which is this audit's own intended output. Not a cleanup candidate until the rrv1 campaign closes and its PRs merge. 176 MB. |
| `/home/samarone/Documents/final_msc_prh-fix-codex-audit-errors-20260718` | `fix/codex-audit-errors-20260718` | `9a04284` | YES | **1** | `UNDETERMINED` | Two independent blockers. (1) Non-zero dirty count (1 entry) — uncommitted work is never disposable without human review. (2) **Operationally load-bearing:** this is the *only* worktree of the 31 carrying a Python virtual environment (`.venv`, Python **3.13.11**), making it the closest thing to a usable project environment on this machine. Until WS2 delivers pinned lockfiles and a receipt-carrying container, destroying this tree would remove the sole local execution environment. 6.1 GB (largest after the primary tree), so it is also the largest single reclamation target — which is precisely why the temptation must be resisted until WS2 lands. Ev-refs 5. |
| `/home/samarone/Documents/final_msc_prh-fix-verified-theory-errors` | `fix/verified-theory-implementation-errors` | `49e5e84` | YES | **12** | `UNDETERMINED` | 12 uncommitted entries. Branch relates to `reports/verified_theory_implementation_errors.md`, the canonical A1–A7/B1–B9 label source that plan assumption A-4 flags as needing re-verification at `c006575a` (Discovery D-3). The dirty content may bear on that discovery and must be reviewed before any disposal. 183 MB, mtime 2026-07-05 (oldest in the set). Ev-refs 1. |
| `/home/samarone/Documents/final_msc_prh-forecasting-performance-improvement` | `forecasting-performance-improvement` | `ecfa296` | YES | **31** | `UNDETERMINED` | Highest dirty count outside the protected tree and the reseal pair (31 entries). HEAD is **not** an ancestor of `origin/main` and Ev-refs is **0** — this branch's work appears neither merged nor cited, so the 31 uncommitted entries plus the unmerged commits are the only record of it. 719 MB. Requires explicit human review of what the dirty entries contain before any disposition can be firmed up. |
| `/home/samarone/Documents/final_msc_prh-todo15-r31b-claim-status-aggregation` | `fix/todo15-r31b-claim-status-aggregation` | `490f47b` | YES | **4** | `UNDETERMINED` | 4 uncommitted entries. Not an ancestor of `origin/main`. Ev-refs 12 — moderately cited historical gate tree from the `fix-codex-audit-errors-20260716` campaign. 175 MB. |
| `/home/samarone/Documents/final_msc_prh-todo15-r33a-authoritative-identity` | `fix/todo15-r33a-authoritative-identity` | `ed16fba` | YES | **86** | `UNDETERMINED` | 86 uncommitted entries — the second-highest in the set. Not an ancestor of `origin/main`. Shares HEAD `ed16fba` with three sibling r32/r33 trees (Ev-refs 165 for that SHA, the most-cited commit in the repository), but the 86 dirty entries are unique to this checkout and exist nowhere else. Most recently touched of the todo15 group (mtime 2026-08-12). 176 MB. |
| `/home/samarone/Documents/final_msc_prh-todo15-r33b-concurrent-publication` | `fix/todo15-r33b-concurrent-publication` | `ed16fba` | YES | **4** | `UNDETERMINED` | 4 uncommitted entries. Not an ancestor of `origin/main`. HEAD `ed16fba` shared with r32/r33a/r33c (Ev-refs 165). 176 MB. |
| `/home/samarone/Documents/final_msc_prh-todo15-r33c-explicit-summary-contract` | `fix/todo15-r33c-explicit-summary-contract` | `ed16fba` | YES | **11** | `UNDETERMINED` | 11 uncommitted entries. Not an ancestor of `origin/main`. HEAD `ed16fba` shared with r32/r33a/r33b (Ev-refs 165). 175 MB. |
| `/home/samarone/Documents/final_msc_prh-todo19-r7-clean-reseal-20260809` | *(detached)* | `6167271` | YES | **76** | `UNDETERMINED` | 76 uncommitted entries. HEAD `6167271` is the **most-referenced SHA in the repository (Ev-refs 288)** and is an ancestor of `origin/main`, so the commit itself is safe — but the 76 dirty entries are not, and the "clean reseal" naming implies this tree was the working surface of a sealing/verification exercise whose in-progress state may still matter. 176 MB. |
| `/home/samarone/Documents/final_msc_prh-todo19-r8-clean-reseal-20260809` | *(detached)* | `6167271` | YES | **87** | `UNDETERMINED` | 87 uncommitted entries — the highest outside the protected primary tree. Same HEAD `6167271` (Ev-refs 288, ancestor of `origin/main`) as the r7 sibling, but a materially different and larger dirty set, so the two are not interchangeable and neither substitutes for the other. mtime 2026-08-11, the most recent of the historical gate trees. 176 MB. |
| `/home/samarone/Documents/r31a3-gate.f8B1Fv/combined` | *(detached)* | `a075cd1` | YES | **5** | `UNDETERMINED` | 5 uncommitted entries. Detached at `a075cd1` (Ev-refs 9), the shared base of the seven-lane `r31a3-gate` fan-out; not an ancestor of `origin/main`. The `combined` lane is by naming the aggregation point of the other lanes, so its dirty content is the most likely to be a synthesis that exists nowhere else. 175 MB. |
| `/home/samarone/Documents/r31a3-gate.f8B1Fv/lane-goal` | *(detached)* | `a075cd1` | YES | **1** | `UNDETERMINED` | 1 uncommitted entry. Detached at `a075cd1`, not an ancestor of `origin/main`. A single dirty entry is still uncommitted work and is not disposable without review. 175 MB. |
| `/home/samarone/Documents/r31a3-gate.f8B1Fv/lane-qa` | *(detached)* | `a075cd1` | YES | **1** | `UNDETERMINED` | 1 uncommitted entry. Detached at `a075cd1`, not an ancestor of `origin/main`. 175 MB. |
| `/home/samarone/Documents/r31a3-gate.f8B1Fv/lane-quality` | *(detached)* | `a075cd1` | YES | **1** | `UNDETERMINED` | 1 uncommitted entry. Detached at `a075cd1`, not an ancestor of `origin/main`. 175 MB. |
| `/home/samarone/Documents/final_msc_prh-todo15-r31c-atomic-newer-writer-safety` | `fix/todo15-r31c-atomic-newer-writer-safety` | `a2df250` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree. HEAD `a2df250` anchored by its own branch ref, so `git worktree remove` loses no history — the branch survives and the commit stays reachable. Historical `fix-codex-audit-errors-20260716` gate tree; Ev-refs 8 argues for keeping the *branch*, not the *checkout*. Not an ancestor of `origin/main`, so the branch ref must be retained. 177 MB. |
| `/home/samarone/Documents/final_msc_prh-todo15-r31d-genuine-type-only-tests` | `fix/todo15-r31d-genuine-type-only-tests` | `91e6201` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree, branch-anchored, and additionally an **ancestor of `origin/main`** — the strongest safety position in the set, since the commit is preserved on the remote independent of any local ref. Ev-refs 23. Note `r31a3-gate.f8B1Fv/parent` is checked out at the same SHA, so the two are redundant checkouts of identical content. 175 MB. |
| `/home/samarone/Documents/final_msc_prh-todo15-r31d2-truthful-test-support-typing` | `fix/todo15-r31d2-truthful-test-support-typing` | `7c26b2b` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree, branch-anchored. Not an ancestor of `origin/main`, so retain the branch ref. Ev-refs 8. 175 MB. |
| `/home/samarone/Documents/final_msc_prh-todo15-r31e-audit-claim-fixtures` | `fix/todo15-r31e-audit-claim-fixtures` | `27e764c` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree, branch-anchored. Not an ancestor of `origin/main`. Lowest provenance weight of the todo15 group (Ev-refs 1), so this is the lowest-regret removal candidate in the entire set. 175 MB. |
| `/home/samarone/Documents/final_msc_prh-todo15-r32-integrated-claim-contract` | `fix/todo15-r32-integrated-claim-contract` | `ed16fba` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree, branch-anchored. HEAD `ed16fba` is the most-cited SHA in the repository (Ev-refs 165) and is also checked out by the three dirty r33 siblings — so the *content* remains available at those paths and via the branch ref even after this checkout is removed. Not an ancestor of `origin/main`; retain the branch. 175 MB. |
| `/home/samarone/Documents/final_msc_prh-todo16-concurrent-preserved-20260803` | `wip/todo16-concurrent-preserved-20260803` | `27bd8fc` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree, branch-anchored. `wip/` branch not merged to `origin/main`; Ev-refs 17. The branch ref is the durable artifact; the checkout is not. 175 MB. |
| `/home/samarone/Documents/final_msc_prh-todo16-concurrent-preserved-r2-20260803` | `wip/todo16-concurrent-preserved-r2-20260803` | `1454528` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree, branch-anchored. `wip/` branch not merged to `origin/main`; Ev-refs 29 (higher than its r1 sibling). Retain the branch ref. 175 MB. |
| `/home/samarone/Documents/offshore-dl-pr8-b2-b9-fix` | `codex/pr8-b2-b9-final-fit-fix` | `5da7c6f` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree holding **PR #8 head `5da7c6ff`** — provenance-relevant to the entire rrv1 campaign, since `c006575a` is the merge of this head. History risk is nonetheless **zero**: the SHA is branch-anchored *and* an ancestor of `origin/main`, so it survives on the remote regardless. Recommended as a **low-priority, late** removal candidate — keep it while PR #8 provenance questions (Discovery D-3/D-4) are still open, then reclaim. Ev-refs 5. 176 MB, mtime 2026-08-13. |
| `/home/samarone/Documents/r31a3-gate.f8B1Fv/candidate` | *(detached)* | `a075cd1` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree. Detached at `a075cd1`, but that SHA is anchored by a durable ref and is additionally shared by six sibling lanes, so removal loses no history. One of the seven-lane `r31a3-gate` fan-out from the `fix-codex-audit-errors-20260716` campaign. Ev-refs 9 for the shared SHA. 175 MB. |
| `/home/samarone/Documents/r31a3-gate.f8B1Fv/lane-context` | *(detached)* | `a075cd1` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree, detached at the ref-anchored, six-way-shared `a075cd1`. Redundant checkout of content available at sibling lanes. 175 MB. |
| `/home/samarone/Documents/r31a3-gate.f8B1Fv/lane-security` | *(detached)* | `a075cd1` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree, detached at the ref-anchored, six-way-shared `a075cd1`. Redundant checkout. 176 MB. |
| `/home/samarone/Documents/r31a3-gate.f8B1Fv/parent` | *(detached)* | `91e6201` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree, detached at `91e6201`, which is branch-anchored (`fix/todo15-r31d-genuine-type-only-tests`) **and** an ancestor of `origin/main`. Exact content duplicate of the `todo15-r31d` worktree. Ev-refs 23. 175 MB. |
| `/home/samarone/Documents/todo15-r26-qa-1APBnc/base` | *(detached)* | `3898e90` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree, detached at `3898e90`, which is ref-anchored **and** an ancestor of `origin/main` — history-safe. Ev-refs 11. Sibling of the PROTECTED `head` lane; removing `base` does **not** affect `head`'s orphan risk, and the two must be evaluated separately, never as a directory-level batch. 175 MB. |
| `/home/samarone/Documents/todo15-r26-qa-1APBnc/candidate` | *(detached)* | `cd88229` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | Clean tree, detached at `cd88229`, ref-anchored so removal is history-safe. Not an ancestor of `origin/main`, so the anchoring ref must be retained. Ev-refs 4. Same caution as `base`: sibling of the PROTECTED `head` lane — never remove by parent directory. 178 MB. |
| `/tmp/atlas_base_4bbf981` | *(detached)* | `4bbf981` | YES | 0 | `DISPOSABLE-PENDING-SIGNOFF` | **Present on disk despite the `/tmp` location** — the task brief and plan Section 5 item 5 both anticipated this being a stale registration; measurement shows a live 177 MB checkout, mtime 2026-08-13 18:01. Clean tree, detached at `4bbf981`, ref-anchored and an ancestor of `origin/main`, so removal is history-safe. Ev-refs 12. **Volatility caveat:** on `/tmp`, so an OS reboot or tmpfiles sweep may delete the directory and silently convert this into a genuine stale registration — which must **still** be resolved with a targeted `git worktree remove`, never `prune`. |

---

## 📦 Reclamation arithmetic (informational only)

| Group | Trees | Approx. disk |
|---|---:|---:|
| `PROTECTED-NEVER-TOUCH` | 2 | ~18.2 GB |
| `ACTIVE-CAMPAIGN` | 1 | ~176 MB |
| `UNDETERMINED` | 13 | ~2.9 GB |
| `DISPOSABLE-PENDING-SIGNOFF` | 15 | **~2.6 GB** |
| **Total registered** | **31** | ~24 GB |

Reclaiming the entire `DISPOSABLE-PENDING-SIGNOFF` group would free roughly **2.6 GB** — about
1.6% of the 157 GB currently available on `/`. The M0 notepad records the filesystem at 83%
used with 157 GB free, so **there is no disk-pressure justification for cleanup at this time.**
This materially weakens the case for acting on any of these recommendations soon, and is stated
here so that a future reader does not mistake "disposable" for "worth disposing of".

The single largest reclamation target, `final_msc_prh-fix-codex-audit-errors-20260718` at
6.1 GB, is deliberately **not** in the disposable group — see its row above.

---

## ✍️ Proposed cleanup commands (NOT EXECUTED — require user sign-off)

> **NOTHING BELOW HAS BEEN RUN.** These are candidate commands for a *human* to consider after
> reading the justifications above. They are reproduced here as a decision aid, not as a script.
> Do not pipe this section into a shell. Do not run it as a batch. Evaluate one line at a time.

### Preconditions before ANY sign-off

1. **Explicit user sign-off** naming the specific paths approved. Blanket approval of "the
   disposable ones" is not sufficient, because the disposable and protected sets are interleaved
   inside shared parent directories (`todo15-r26-qa-1APBnc/`, `r31a3-gate.f8B1Fv/`).
2. **Confirm no branch refs are deleted.** `git worktree remove` leaves the branch in place.
   That is the entire reason removal is history-safe here. Any follow-up `git branch -d/-D` on
   `fix/todo15-*`, `wip/todo16-*`, or `codex/pr8-*` would undo that safety and is **out of scope
   for I-16 in its entirety**.
3. **Anchor `d6e4e3e` first, if `todo15-r26-qa-1APBnc/` is ever to be touched at all.** A
   durable ref must exist before any operation in that directory tree. Creating such a ref is
   itself a repository mutation and therefore requires its own sign-off; it is **not** proposed
   as part of this audit.
4. **Re-measure immediately before acting.** These readings are from 2026-08-13; dirty counts
   drift. A tree measured clean here may be dirty by the time sign-off arrives.

### Candidate commands — clean, ref-anchored trees only (15)

```bash
# ── NOT EXECUTED. Requires explicit per-path user sign-off. ──
# Mechanism: `git worktree remove` ONLY. Branch refs are preserved by this command.
# Run from the primary repository; each line is independent.

# --- todo15 historical gate trees (fix-codex-audit-errors-20260716 campaign) ---
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/final_msc_prh-todo15-r31c-atomic-newer-writer-safety
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/final_msc_prh-todo15-r31d-genuine-type-only-tests
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/final_msc_prh-todo15-r31d2-truthful-test-support-typing
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/final_msc_prh-todo15-r31e-audit-claim-fixtures
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/final_msc_prh-todo15-r32-integrated-claim-contract

# --- todo16 concurrent-preserved WIP trees ---
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/final_msc_prh-todo16-concurrent-preserved-20260803
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/final_msc_prh-todo16-concurrent-preserved-r2-20260803

# --- r31a3 gate fan-out: ONLY the four clean lanes. ---
#     combined / lane-goal / lane-qa / lane-quality are DIRTY and are NOT listed here.
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/r31a3-gate.f8B1Fv/candidate
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/r31a3-gate.f8B1Fv/lane-context
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/r31a3-gate.f8B1Fv/lane-security
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/r31a3-gate.f8B1Fv/parent

# --- todo15-r26 QA fan-out: ONLY base and candidate. ---
#     `.../todo15-r26-qa-1APBnc/head` is PROTECTED-NEVER-TOUCH (sole anchor of d6e4e3e).
#     NEVER remove this parent directory as a unit.
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/todo15-r26-qa-1APBnc/base
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/todo15-r26-qa-1APBnc/candidate

# --- /tmp registration (present on disk, not stale) ---
git -C /home/samarone/Documents/final_msc_prh worktree remove /tmp/atlas_base_4bbf981

# --- PR #8 head checkout: LOW PRIORITY. Defer until D-3/D-4 provenance work closes. ---
git -C /home/samarone/Documents/final_msc_prh worktree remove /home/samarone/Documents/offshore-dl-pr8-b2-b9-fix
```

### Commands that must NEVER appear in any cleanup proposal for this repository

```bash
# ══ FORBIDDEN — DO NOT RUN. Listed only so they are recognisable and rejectable. ══
# git worktree prune                 # repo-global; would destroy protected registrations
# git worktree prune --dry-run       # habit-forming; do not normalise the command
# rm -rf <any registered worktree>   # leaves a corrupt registration behind
# git gc / git prune                 # would collect d6e4e3e if it is ever orphaned
# git branch -D fix/todo15-*         # would remove the anchors that make removal safe
```

`--force` is deliberately absent from every proposed command. If `git worktree remove` refuses a
path, that refusal is new information — the tree became dirty since measurement — and the
correct response is to re-open the disposition, not to override it.

---

## 📖 Removal log

Plan Section 5 item 8 designates this file as the removal log: *"each removal is logged in
`docs/rrv1_worktrees.md`."*

| Date (UTC) | Path removed | Command used | Authorised by | Notes |
|---|---|---|---|---|
| — | — | — | — | **No removals have occurred. This log is intentionally empty.** |

---

## ✅ Audit verification

| Check | Expected | Measured | Result |
|---|---|---|---|
| Registered worktree count, before audit | baseline | 31 | — |
| Registered worktree count, after audit | unchanged from baseline | 31 | PASS |
| Destructive operations executed | 0 | 0 | PASS |
| Directories removed | 0 | 0 | PASS |
| Files written outside `final_msc_prh-rrv1-main` | 0 | 0 | PASS |
| `git worktree prune` invocations | 0 | 0 | PASS |
| Dispositions assigned | 31 | 31 | PASS |

The I-16 task brief specified the post-audit count check should return **30**. It returns **31**,
both before and after this audit. The invariant that matters — *the count is unchanged, because
nothing was removed* — holds. The absolute value differs from the brief for the reasons recorded
in [Measured counts and plan drift](#-measured-counts-and-plan-drift); the brief's `30` is
superseded by measurement, not contradicted by any action taken here.

---

## ⚠️ Incidental finding: `docs/` is gitignored, blocking this deliverable

Discovered while verifying this audit's own output. It is unrelated to worktree hygiene but is
recorded here because it blocks an I-16 acceptance criterion and several downstream ones.

`.gitignore` line 82 ignores the entire `docs/` directory:

```
scripts/
!scripts/
!scripts/sweep_utils.py
session-*.md
docs/          # <- line 82
error_log_runtime/
```

Consequences, all measured:

| Path | Plan reference | Status |
|---|---|---|
| `docs/rrv1_worktrees.md` | I-16 deliverable (this file) | **IGNORED** — invisible to `git status`, even with `-uall` |
| `docs/rrv1_discovery.md` | I-15 deliverable | **IGNORED** |
| `docs/ci.md` | PR-A2 deliverable (WS1) | **IGNORED** |
| `docs/environment.md` | PR-B deliverable (WS2) | **IGNORED** |
| `docs/campaigns.md` | PR-D deliverable (WS4) | **IGNORED** |
| `docs/3w_stage2_window_audit_2026-05.md` | pre-existing | **TRACKED** |
| `docs/dissertation_readiness_runbook_2026-05.md` | pre-existing | **TRACKED** |

The two pre-existing files are tracked because `.gitignore` does not affect paths already in the
index — they were committed either before the rule was added or via `git add -f`. New files under
`docs/` get no such exemption.

This explains why `git status --porcelain=v1 --untracked-files=all` reports the rrv1 worktree as
**clean (0 entries)** even after this document was written. That is an ignore-rule artifact, not
evidence that the file is missing; the file exists at 32 KB on disk.

**No fix is applied here.** Editing `.gitignore` is a source change with its own review
requirements and is outside the non-destructive scope of I-16. Two options for whoever picks
this up, neither endorsed by this audit:

1. `git add -f docs/rrv1_worktrees.md` — matches the precedent set by the two tracked files, but
   perpetuates the inconsistency.
2. Amend `.gitignore` with a negation (e.g. `!docs/`, mirroring the existing `scripts/` /
   `!scripts/` pattern immediately above line 82) — cleaner, but is a repository-policy change
   that should be decided deliberately, not as a side effect of filing an audit.

Recommend raising this against **I-15**, since `docs/rrv1_discovery.md` hits the identical wall
and I-15 is scheduled first.

---

## 🔗 Sources

- Campaign plan: `.omo/plans/rrv1-post-pr8-rerun-validation-20260813.md` — fact F3 (worktree count), fact F1 (dirty counts), Section 4 row I-16, Section 5 items 5 and 8.
- M0 baseline notepad: `.omo/notepads/rrv1-post-pr8-rerun-validation-20260813/learnings.md`.
- Live measurement: `git worktree list --porcelain` and per-path read-only probes, 2026-08-13, from `/home/samarone/Documents/final_msc_prh-rrv1-main`.
