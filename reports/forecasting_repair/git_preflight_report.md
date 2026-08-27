# Git/worktree preflight report - forecasting/preprocessing-audit

Plan: `.omo/plans/forecasting-preprocessing-audit.md` todo 1 (Git/worktree preflight report and isolated branch creation).
Observed from `MAIN_WT` = `/home/samarone/Documents/final_msc_prh-rrv1-main` at `2026-08-27T08:21:07Z` (UTC).
Written to `EXT` = `/home/samarone/forecasting_2026/receipts/` BEFORE any branch or worktree was created, as required
(`MAIN_WT` is read-only for this plan and its `reports/` tree is git-trackable).

Refresh command executed first:

```
$ git -C /home/samarone/Documents/final_msc_prh-rrv1-main fetch origin --prune
exit=0 (no output; no refs pruned, no refs updated)
```

Constants used verbatim: `MAIN_WT`, `FC_WT` = `/home/samarone/Documents/final_msc_prh-forecasting-preprocessing`,
`PROTECTED` = `/home/samarone/Documents/final_msc_prh` (never read, written, or `cd`-ed into during this task),
`BRANCH` = `forecasting/preprocessing-audit`, `BASE` = `origin/main`, `EXT` = `/home/samarone/forecasting_2026`.

## origin/main SHA

`90c5d83275ca1db57fc56f6cd1d87e4fca59fc67`

```
$ git rev-parse origin/main
90c5d83275ca1db57fc56f6cd1d87e4fca59fc67

$ git log -1 --pretty=format:'%s' origin/main
Merge pull request #34 from samaronejr/rrv1/fix-authority-dataset-lifetime

$ git log -1 --pretty=format:'%cI' origin/main
2026-08-25T08:34:29-03:00
```

The freshly fetched SHA is identical to the plan's 2026-08-27 reference value, so `BASE` did not move between planning
and execution. This is the SHA the new worktree is created from and the SHA every acceptance check compares against.

## origin/main tree

`8deb9a7b840be332b0018d73df988d7f6b6e21e7`

```
$ git rev-parse origin/main^{tree}
8deb9a7b840be332b0018d73df988d7f6b6e21e7
```

Matches the plan's recorded tree hash exactly.

## branch present locally

NO - `forecasting/preprocessing-audit` does not exist as a local ref (pre-creation state).

```
$ git show-ref refs/heads/forecasting/preprocessing-audit
rc=1   (no output - ref absent)

$ git branch --list forecasting/preprocessing-audit
(no output)
```

Stop condition "do not create the branch if `$BRANCH` already exists" does NOT fire.

## branch present on origin

NO - the branch does not exist on `origin` (pre-creation state, after `fetch --prune`).

```
$ git ls-remote origin forecasting/preprocessing-audit
rc=0   (no output - no matching remote head)

$ git show-ref --verify --quiet refs/remotes/origin/forecasting/preprocessing-audit
rc=1   (no cached remote-tracking ref)
```

Remote `origin` = `https://github.com/samaronejr/offshore-dl.git` (fetch and push).

## FC_WT exists

NO (pre-creation state at the moment this report was written).

```
$ ls -d /home/samarone/Documents/final_msc_prh-forecasting-preprocessing
ls: cannot access '/home/samarone/Documents/final_msc_prh-forecasting-preprocessing': No such file or directory
exit=2
```

`git worktree list` (54 registered worktrees pre-creation, 55 after) contained no entry for `FC_WT`. Stop condition "do not create the branch if
`$FC_WT` already exists" does NOT fire. The post-creation state of `FC_WT` is recorded in
`## post-creation worktree state` below.

Adjacent stale resource, deliberately untouched: `/home/samarone/Documents/final_msc_prh-forecasting-performance-improvement`
@ `ecfa296fa1bf2607b46bf095173a2e86d5c2e566` on branch `forecasting-performance-improvement`
(`refs/heads/forecasting-performance-improvement` = `ecfa296fa1bf2607b46bf095173a2e86d5c2e566`). It is NOT reused, renamed,
removed, or modified by this task.

## merge base

`fb5de25cd422465ccfc9a2f4483e0d1410d3a992`

```
$ git merge-base HEAD origin/main
fb5de25cd422465ccfc9a2f4483e0d1410d3a992
```

`MAIN_WT` HEAD is itself the merge base, i.e. `MAIN_WT` is a strict ancestor of `origin/main` with no divergent commits.

## ahead/behind

`MAIN_WT` (`rrv1/main-c006575a`) is **0 ahead / 116 behind** `origin/main`.

```
$ git rev-list --left-right --count origin/main...HEAD
116	0
```

Left column (`116`) = commits in `origin/main` not in HEAD (behind); right column (`0`) = commits in HEAD not in
`origin/main` (ahead). Matches the plan's "116 behind / 0 ahead" reference. Because `MAIN_WT` carries zero unique commits,
branching from `origin/main` loses nothing that only exists in `MAIN_WT`.

Supporting facts:

```
$ git rev-parse HEAD
fb5de25cd422465ccfc9a2f4483e0d1410d3a992

$ git branch --show-current
rrv1/main-c006575a

$ git rev-parse --abbrev-ref @{upstream}
origin/rrv1/m0-m3-foundation
```

## MAIN_WT status

Tracked state is CLEAN (0 modified, 0 staged, 0 deleted, 0 renamed). Untracked entries exist and are fully explained in
`## untracked paths`.

```
$ git status --porcelain --untracked-files=no
(no output)
tracked_lines=0

$ git status --porcelain
?? .omo/

$ git status --porcelain --untracked-files=all | wc -l
53
```

Stop condition "do not proceed if `$MAIN_WT` tracked state is dirty" does NOT fire.

## untracked paths

All 53 untracked paths (`--untracked-files=all`) live under the single root `.omo/`. There are ZERO untracked paths
outside `.omo/`, proven by exclusion:

```
$ git status --porcelain --untracked-files=all | grep -v '^?? \.omo/'
(no output)
non_omo_rc=1   (grep found no match -> no unexplained path)
```

| Untracked path group | Count | Explanation |
| --- | --- | --- |
| `.omo/boulder.json` | 1 | Active omo orchestrator state file for the running ulw session. |
| `.omo/drafts/forecasting-preprocessing-audit.md` | 1 | Draft that produced this plan; orchestrator-owned, not a repo artifact. |
| `.omo/plans/forecasting-preprocessing-audit.md` | 1 | The authoritative plan being executed. Read-only for this task. |
| `.omo/senpi-task/children/st_*/sessions/**/*.jsonl` | 18 | Per-child session transcripts written by the active orchestrator, including this task's own child `st_01a0424d`. |
| `.omo/senpi-task/completion-results/st_01a041d8.txt` | 1 | Completion result of an earlier orchestrator child. |
| `.omo/senpi-task/logs/st_*.jsonl` | 16 | Orchestrator child logs. |
| `.omo/senpi-task/tasks/st_*.json` | 16 | Orchestrator child task descriptors. |
| `.omo/ulw-execute/ledger.jsonl` | 1 | ulw-execute ledger of the active orchestrator. |

Root cause, single and sufficient: `.omo/` is the untracked working state of THIS active orchestrator run
(`git check-ignore .omo` -> rc=1, i.e. `.omo/` is not gitignored, so it surfaces as untracked rather than being hidden).
It is not build output, not a stray edit, and not plan-related source change. Stop condition "an untracked path cannot be
explained" does NOT fire. Nothing under `.omo/` is modified by this task except the orchestrator's own session/log files,
which it writes on its own.

## open forecasting PRs

NONE. Exactly one PR is open repo-wide and it is not forecasting-related.

```
$ gh pr list --state open --json number,title,headRefName,baseRefName
[{"baseRefName":"main","headRefName":"evidence/rrv1-postmerge-e1abd6d1","number":21,"title":"rrv1: record post-merge execution identities and M4 preflight"}]
```

| # | title | headRefName | baseRefName | forecasting-related? |
| --- | --- | --- | --- | --- |
| 21 | rrv1: record post-merge execution identities and M4 preflight | `evidence/rrv1-postmerge-e1abd6d1` | `main` | NO - rrv1 post-merge execution identity / M4 preflight evidence; no forecasting preprocessing, profile, or screening scope. |

Matches the plan's reference ("only open PR is #21 `evidence/rrv1-postmerge-e1abd6d1`"). There is therefore no open PR
that could collide with `forecasting/preprocessing-audit`.

## 3w-claim-grade-ram-fix relevance

VERDICT: **NOT RELEVANT** to forecasting. No commit on `origin/rrv1/3w-claim-grade-ram-fix` contains a shared forecasting
fix, so the plan's prohibition on merging or cherry-picking from it stands unchanged and `BASE` remains `origin/main`.

```
$ git rev-parse origin/rrv1/3w-claim-grade-ram-fix
08fe1a93831f5b0188c3125c8371ee8923ad12b8

$ git rev-list --count origin/main..origin/rrv1/3w-claim-grade-ram-fix
15
```

`git log --oneline origin/main..origin/rrv1/3w-claim-grade-ram-fix` (15 commits, all 3W/campaign-scoped):

| commit | subject | forecasting-relevant? |
| --- | --- | --- |
| `08fe1a9` | test(rrv1): close RAM evidence lifecycle and CI gates | NO - 3W RAM evidence + CI job |
| `7852666` | fix(rrv1): sort canonical pin exports | NO - campaigns pin conventions |
| `9fa02b7` | tests(rrv1): cover the narrowed fold-fit dtypes and the bundle contract | NO - 3W descriptor bundle tests |
| `1f8b0c2` | fix(campaigns): narrow declared_members before using it | NO - campaigns module |
| `c9e6fac` | feat(campaigns): supported 3W descriptor bundle writer and verifier | NO - 3W descriptor bundle |
| `de16949` | fix(data): narrow fold-fit coverage and weight dtypes | NO - 3W fold-fit path only |
| `8207748` | governance(rrv1): canonical pin conventions for governed identities | NO - governance identifiers |
| `b88aa8e` | test(3w): track the descriptor_item collaborator contract | NO - 3W test |
| `6550ad2` | fix(data): extract 3w descriptors under the historical NaN policy | NO - 3W descriptors |
| `e122ea5` | fix(data): isolate descriptor zero-fill from model inputs | NO - 3W descriptors |
| `3a01f64` | docs(hpo): correct 3w cache lifecycle | NO - 3W docs |
| `2433b1a` | feat(data): expose and protect 3w cache state | NO - 3W cache |
| `264869d` | perf(data): stream 3w windows and weighted imputer fitting | NO - 3W streaming |
| `6411e6c` | fix(data): govern 3w float32 overflow before casting | NO - 3W float32 casting |
| `5e20897` | feat(data): add compact profiled feature storage | NO - new 3W-only module `profiled_features.py` |

`git diff --name-only origin/main...origin/rrv1/3w-claim-grade-ram-fix` (12 files) with per-file relevance proof:

| file | status | hunk scope evidence | forecasting-relevant? |
| --- | --- | --- | --- |
| `.github/workflows/ci.yml` | M (+33) | single hunk `@@ -395,0 +396,33 @@ jobs:` adds job `tests-evidence` running the 3W RAM/identity test matrix | NO |
| `scripts/run_optuna_hpo.py` | M (+10/-?) | single hunk `@@ -281,6 +281,4 @@ def _load_3w_feature_dataset_for_hpo(` | NO - 3W HPO loader; HPO is out of scope for this plan anyway |
| `src/offshore_dl/campaigns/descriptor_bundle.py` | A (+257) | new 3W descriptor bundle module | NO |
| `src/offshore_dl/campaigns/pin_conventions.py` | A (+195) | new governance pin module | NO |
| `src/offshore_dl/data/datasets.py` | M (+214) | 26 hunks: 2 import hunks (`@@ -44,0 +45`, `@@ -54,0 +56,8` adding `FittedInputImputer` and the `profiled_features` symbols) and 24 body hunks whose context labels are ALL `class ThreeWDataset(BaseDataset):` (`@@ -502..-772`) or `class ThreeWFeatureDataset(BaseDataset):` (`@@ -835..-905`) | NO - ThreeW classes + additive imports only |
| `src/offshore_dl/data/profiled_features.py` | A (+276) | new module consumed only by the ThreeW classes above | NO |
| `tests/test_3w_prediction_producers.py` | M (+6) | 3W test | NO |
| `tests/test_descriptor_bundle.py` | A (+183) | 3W descriptor bundle test | NO |
| `tests/test_physics.py` | M (+14) | all 6 hunks carry context `def test_threew_feature_dataset_release_inner_cache()` | NO |
| `tests/test_pin_conventions.py` | A (+185) | governance pin test | NO |
| `tests/test_three_w_ram_regression.py` | A (+258) | 3W RAM regression test | NO |
| `tests/test_three_w_streaming_cache.py` | A (+467) | 3W streaming cache test | NO |

Negative-control proof that no forecasting surface is touched by the branch:

```
$ git diff --name-only origin/main...origin/rrv1/3w-claim-grade-ram-fix | grep -Ei 'ganymede|volve|forecast|preprocessing\.py|scaler'
guard_rc=1   (no match -> no forecasting dataset, config, or preprocessing file in the diff)
```

The only shared file is `src/offshore_dl/data/datasets.py`, and every one of its 24 body hunks sits inside `ThreeWDataset`
or `ThreeWFeatureDataset` (confirming the plan's "ThreeW hunks only, `@@499-945`" reference); the remaining 2 hunks are
purely additive imports. No forecasting dataset class, no forecasting config, and no shared preprocessing/scaling code is
modified. Conclusion: nothing to merge or cherry-pick; branching from `origin/main` forfeits no forecasting fix.

## no forecasting implementation PR

**No forecasting implementation PR exists.** The full open-PR set is a single non-forecasting evidence PR (#21,
`evidence/rrv1-postmerge-e1abd6d1` -> `main`); no open or pending PR implements forecasting preprocessing, forecasting
profiles (`A0`/`A1`/`A2`/`A3`), forecasting screening, or any forecasting selection tooling. The stale local branch
`forecasting-performance-improvement` @ `ecfa296` has no associated PR, is explicitly out of bounds for this plan, and is
left untouched. Therefore `forecasting/preprocessing-audit` starts from a clean, uncontested `origin/main` and duplicates
no in-flight work.

## post-creation worktree state

Recorded immediately after `git worktree add` (this section is appended after creation; every field above is the
pre-creation observation).

Creation command actually executed:

```
$ git -C /home/samarone/Documents/final_msc_prh-rrv1-main worktree add \
    /home/samarone/Documents/final_msc_prh-forecasting-preprocessing \
    -b forecasting/preprocessing-audit origin/main
Preparing worktree (new branch 'forecasting/preprocessing-audit')
branch 'forecasting/preprocessing-audit' set up to track 'origin/main'.
HEAD is now at 90c5d83 Merge pull request #34 from samaronejr/rrv1/fix-authority-dataset-lifetime
exit=0
```

Note: the new branch auto-tracks `origin/main` (git's `--track` default when branching from a remote-tracking ref). This
is upstream metadata only - no commit, no ref rewrite, and no push - and it is what makes
`git rev-list --left-right --count origin/main...HEAD` read `0	0` below.

| field | value | expected | verdict |
| --- | --- | --- | --- |
| `git -C $FC_WT rev-parse --abbrev-ref HEAD` | `forecasting/preprocessing-audit` | `forecasting/preprocessing-audit` | PASS |
| `git -C $FC_WT rev-parse HEAD` | `90c5d83275ca1db57fc56f6cd1d87e4fca59fc67` | recorded `origin/main` SHA | PASS |
| `git -C $FC_WT rev-parse HEAD^{tree}` | `8deb9a7b840be332b0018d73df988d7f6b6e21e7` | recorded `origin/main` tree | PASS |
| `git -C $FC_WT merge-base HEAD origin/main` | `90c5d83275ca1db57fc56f6cd1d87e4fca59fc67` | `origin/main` SHA | PASS |
| `git -C $FC_WT rev-list --left-right --count origin/main...HEAD` | `0	0` | `0	0` | PASS |
| `git -C $FC_WT status --porcelain` (at creation, before artifacts) | empty (0 lines) | empty | PASS |
| `git -C $MAIN_WT rev-parse HEAD` | `fb5de25cd422465ccfc9a2f4483e0d1410d3a992` | unchanged | PASS |
| stale `forecasting-performance-improvement` HEAD | `ecfa296fa1bf2607b46bf095173a2e86d5c2e566` | unchanged | PASS |

### expected untracked paths inside FC_WT after this task

The worktree is clean at creation. This task then writes exactly two artifact trees into it, both required by the plan,
so `git status --porcelain` legitimately reports 2 untracked roots afterwards:

| path | why it exists | ignored? |
| --- | --- | --- |
| `reports/forecasting_repair/git_preflight_report.md` | mandated copy of this report; committed later by todo 6 | no (`git check-ignore` rc=1; `reports/` is deliberately trackable) |
| `.omo/evidence/task-1-forecasting-preprocessing-audit.md` | mandated task-1 evidence artifact (`$FC_WT/.omo/evidence/` outside ulw-loop) | no (`.omo/` is not gitignored in this repo) |

Both are explained here, so the plan's per-commit gate 5 ("every untracked path is either absent or listed in the
preflight report's explained-untracked table") is satisfied for subsequent todos.
