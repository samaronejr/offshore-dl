# Bounded local consolidation record

## Authority, approval and scope

Specification: `CODEX_OFFSHORE_DL_CONSOLIDATION_PLAN.md` and
`CODEX_OFFSHORE_DL_IMPLEMENTATION_APPROVAL.md`, supplied in Documents.
Phase 0 was accepted; its 45-branch/57-worktree inventory is the initial
snapshot, not a new audit obligation. Only bounded freshness checks preceded
implementation. GitHub main remains the approved full base below.

- Base: `3d2cee59ae8a06e1f4630c8508cd36174d55f03e`.
- Integration: `integrate/offshore-dl-consolidation-20261003`, at
  `/home/samarone/Documents/offshore-dl-consolidation-20261003`.
- Older local main preserved: `1add9dfab61366e3c4038b460e1fd7b415fc8bb5`.
- Protected primary HEAD preserved: `ead0b963f1da4c3613abb3372101e36a063a3099`.
- One additional detached baseline checkout was necessary for same-environment
  original-base type and final regression comparisons:
  `/tmp/offshore-dl-consolidation-20261003/base`, at the approved base.

Bounded registration freshness after code integration: 49 local branch refs
and 59 registered worktrees, comprising the accepted 45/57 snapshot plus the
three rescue refs, one integration branch, integration worktree and baseline.
The earlier protected/unknown dispositions are retained; this count is not a
new dirty-content or execution-dependency audit. Read-only GitHub main still
resolves to the approved base.

Other branch targets, worktrees, indexes, environments and processes are outside
the write scope. Ports use immutable Git objects. Remote writes, cleanup,
experiment launches, evidence relocation/repins, and dependency changes remain
unauthorized. Checkpoint 9's unresolved scientific-contract alternatives are
not automatically ported.

## Local rescue refs

All were created with an absent-ref precondition and verified afterward:

| Full ref | Exact target |
| --- | --- |
| `refs/heads/rescue/offshore-dl-consolidation-20261003/d6e4e3e` | `d6e4e3e6627b5563982ba8591ae45b9bc6ad4ed0` |
| `refs/heads/rescue/offshore-dl-consolidation-20261003/f7da5d2` | `f7da5d232c41fcaf3c49e7d725498a9bb0304119` |
| `refs/heads/rescue/offshore-dl-consolidation-20261003/51fbbca` | `51fbbca509ebd1d6ef5e6f0ad1b57fe1cdd09df0` |

This is local Git anchoring. It is not independent backup or proof that fresh
CI has these objects. Original and reconstructed commit identities remain
distinct even where tree bytes are equal.

## Environment and baseline

Borrowed interpreter, unchanged:
`/home/samarone/Documents/final_msc_prh-rrv1-ram-phases1-3/.venv/bin/python`.
Runtime preflight verified Python 3.11.14, torch 2.5.1+cpu, numpy 2.3.5,
Optuna 4.9.0 and pytest 9.1.1. Parent package imports, selected datasets,
experiment, Optuna utilities and CLI modules resolve the integration `src/`.
A child launched with that interpreter resolves the same checkout.
Static inspection matched 140 CPU lock pins and the TiRex VCS identity.

Every arm uses explicit `PYTHONPATH`, `PYTHONDONTWRITEBYTECODE=1`, empty GPU
visibility, offline Hugging Face/Transformers settings and bounded CPU threads.
The original baseline uses its own `src/`, with the same unchanged interpreter.
Test subprocesses are inspected separately. Temporary artifacts stay outside
preserved evidence; no package installation or editable rebinding is performed.

Checkpoint logs are under `/tmp/offshore-dl-consolidation-20261003/` and
integration `.omo/evidence/` (including M4, ConvTran and feature variants). These are local
verification artifacts, not scientific campaign evidence or independent backup.

## Capability sequence and mappings

| Capability | Original source | Integration disposition |
| --- | --- | --- |
| Ignore repair and MLflow launcher defaults | `efc4b41380ea4fe695d657096c17ac715440e10c` (existing runtime-maintenance adaptation) | Candidate reuses the existing policy and launcher/test implementation. |
| M4 historical/current separation | Approved base plus explicit test-only amendment | Historical pins/hash expectations preserved; current validators/launcher checks remain current. |
| RAM/runtime shape | `3d2cee59ae8a06e1f4630c8508cd36174d55f03e..13a0f528eb0cc97f9235761e1ce31fa1f32d5a00` | Candidate port is restricted to 18 source/test paths; no CI workflow or config/evidence changes. |
| Shared reporting and exact HPO application | `13a0f528eb0cc97f9235761e1ce31fa1f32d5a00..efc4b41380ea4fe695d657096c17ac715440e10c` | Reused and verified as one coherent 22-path port. |
| Forecasting inventory/diagnostics/profiles | Recorded immutable commits through `41029fcc1d1413fa09608660c46a7541de2b84b8` | Bounded groups; missing mandatory inputs or introduced regressions stop only dependent groups. |
| Forecasting HPO and zero-shot | Recorded immutable commits through `5c97f2da55d64a9805443a394060dfd359c1ddda` | Train-pool HPO, MASE provenance, forecasting-only sampler and raw-history zero-shot code integrated. Audited launch/batch gates remain blocked on `jsonschema`; external numerical validation remains pending. Original producer/evaluator pins preserved. |
| Stage-1 claim/resume and Stage 2 | `ffc7fd9904e3901088d39ec2eb4e1cb19bca8df9`, common `c6eeb6cbea0cdce745926a2ad7744159122c5e04`, tips `b5800be082cb2b1d5e3cf6df53ffa91cc199b219` and `aaef15fc0aa70b22dacab55aca9714008ede92b8` | Preserve both eight Stage-1-only and twenty-three Stage-2-only commit capabilities; RF remains a separate CPU route. |
| Checkpoint 9 scientific-policy alternatives | R32/R33, R21/R23/R25/R27 and Todo-16 original refs | Pending explicit scientific-contract decision; no dirty or blanket unmatched-commit port. |

Additional exact original source anchors used below:
`aae521f047e990a8773dd4ee445c7fa48807a6c3` (diagnostics),
`a4b8cb87e31f959c5d612ca31d0917f3dbd1bb97` and
`e34dd06ff609bf883f0095c8f5964adeb356b8c3` (HPO/MASE),
`9d4084a5a651251de2a927da8e07b9af61d9b5bc` (zero-shot), and
`09304316ff54fb98e622660892b9b2d03918fb1e` (forecast sampler).

Completed capability/repair commits, in dependency order. The final handoff
documentation-only commit follows these 27 checkpoints and changes only this
record and `docs/PROJECT_MAP.md`; it does not alter the tested source freeze.

| Integration commit | Implemented capability | Source and bounded verification |
| --- | --- | --- |
| `301cbda6992612acf8e32712783f3414eed03dab` | Navigation, root rules and reused ignore policy (8 paths) | Ignore policy from `efc4b413`; representative tracking checks and paired launcher/ignore tests pass. |
| `ae6904ac036b50793628441d489b96f4edc1be45` | M4 test-contract separation (4 paths) | Original 133 tests pass; amended 136 pass, including corrupt bytes, wrong pin and unavailable-object refusals. |
| `1970e0b9967bb172f154c8f59d5917464f12574a` | Supported MLflow launcher flags (2 paths) | Existing `efc4b413` repair; synthetic external-command boundary passes. |
| `c00bae9b71a282edf2cba52e241266e9e7aaeac6` | RAM/runtime shape (18 paths) | Through `13a0f528`: 181 baseline passes, 291 candidate passes, same one CPU/CUDA fixture failure and two CUDA skips. |
| `6a168392874f6edabef873feeee370338108b0e7` | A0/A1 preprocessing map (3 paths) | `aae521f0`: 10 tests pass; diagnostic type/lint checks clean. |
| `c63f0fd5ebdc0ad8a75c29def59b10c5da779815` | Reused reporting and exact HPO application (22 paths) | `13a0f528..efc4b413`: 28 baseline and 337 candidate passes; 62 cross-contract passes on each arm. All 22 files retain immutable source bytes. |
| `96f543934863f7db8dcbd6b1e55c5043d76eba1e` | Multiwell representation diagnostic (4 paths) | `aae521f0`: 16 diagnostic plus 5 normalization tests pass; same 5 baseline tests pass. A structural indexing-only annotation replaces a nominal dataset requirement. |
| `2a01585940d614f3c19ce18d753977dc38a66b2e` | A2/A3 forecasting profiles and navigation (25 paths) | `aae521f0..41029fcc`: 104 baseline and 221 candidate passes; same 7 failures/2 skips. Current mask serialization and optional-PatchTST import pass. |
| `18f87fe11b31b8eeb58c4ee4b67e9011e9559817` | Stage-1 federation/authority/publication (18 paths) | `ffc7fd99`: 65 baseline and 125 candidate passes; changed-path Ruff and basedpyright clean. Existing claim wrapper and RAM behavior retained. |
| `dbef96f5803ad1282a97a86954c623495ca61540` | Checkpoint storage and authenticated finalization dependency (7 paths) | `c6eeb6cb`: 19 baseline and 230 candidate passes. Conditional repair and operational-lineage parser dependencies were included; no introduced lint/type errors. |
| `ce72c3ffcef975bdeade19322a9b01ade744f8e3` | Forecasting train-pool HPO and MASE provenance (13 paths) | `a4b8cb87` plus `e34dd06f`: 81 baseline and 192 candidate passes; 58 final annotation tests pass; classification/RAM checks retained. |
| `2867acd052e63163b332711b91bb52e97fb2e472` | Raw-history zero-shot adapters/evaluator (20 paths) | `9d4084a5`: 36 baseline and 71 candidate synthetic passes, same two availability skips. Exact 103 unrun nodes retained: 74 weights, 1 CUDA, 28 external fixtures. Test marker registration changes no dependencies or selection. |
| `0504dcfd7905edd139d6ddf8e28172ae0fa21646` | Ordinary Stage-1 trial accounting (11 paths) | `ffc7fd99` hooks and `c6eeb6cb` contracts: 106 pre-port and 154 candidate passes; exact governed budget metadata repaired after a red test. Same files unchanged through `b5800be0`. |
| `cfaa361c29d5aded743de5ea0b724ac471388c09` | Numeric-health boundaries (9 paths) | `c6eeb6cb` plus original held-out guards: 82 baseline shared and 128 candidate passes. DeepONet opt-in, other model defaults retained; held-out and producer fault probes pass. |
| `c5f0d1beb1938948adb50eb5359a123410633f03` | Standalone Stage-2 cache core (2 paths) | `aaef15fc`: 53 synthetic passes, five real-data identity nodes explicitly unrun. Existing RAM datasets/extractors reused. Production wiring is separate. |
| `3fd2119201d81c7af2cad41b727e3d5cb95f2df9` | RNG/sampler restoration and fresh segment contract (5 paths) | `b5800be0`: 18 pre-port and 45 candidate passes, all 13 fresh-process probes and six trace modes. Current child interpreter replaces a hardcoded checkout environment path. |
| `949306905e9f0f5844699e8c88747ea4ed0b004c` | Stage-2 fixed-grant admission and result validation (8 paths) | `aaef15fc`: 35 synthetic passes and nine paired parser behaviors. Original unfilled template and raw extension keys retained; no filled grant or dependency changes. |
| `edb8e9c7421b62460f59b7cda679c9e3b1831dcf` | Forecasting-only trial-number sampler (3 paths) | `09304316`: 38 pre-port and 59 candidate passes; eight original-base passes. Stage-1/default/restored TPE and global Python/NumPy/Torch RNG remain unchanged. |
| `edeeedef6a2f0c8418fd40824eca9ce153b68f48` | Stage-1 final-phase replay (5 paths) | `b5800be0`: 31 original-base, 68 pre-port and 96 candidate passes, including all 22 final replay tests. Four fresh-child interruption modes retain exact traces, predictions and artifact hashes without premature publication or refit. |
| `c1c54148c4e562397ef41a84fa60099c4938e47c` | Stage-2 fixed CPU/cache publication and shared gate union (8 paths) | `aaef15fc` plus `b5800be0` gate 9: 139 pre-port, 214 integration, final 40 CPU/parser and 22 whitespace-follow-up passes. Actual sourced gates preserve allocation epochs and CPU numeric checks. Four bounded synthetic RF publications retain five folds and receipt hashes; no real container or scheduler. |
| `6bb74b4b9964b1a3162daceddff773cab2553012` | Stage-1 trial/fold resume and receipt lifecycle (14 paths) | `b5800be0`: 132 pre-port and 230 distinct final passes (24 mandatory + 206 regressions); 20 final CLI checks repeat existing coverage. Historical trace SHA and current replay comparisons both pass. The caught direct-script import regression was fixed before rerunning both complete groups. Optional full-CLI routing remains present, with its real fixture import closure. |
| `fcf01bd2fd08a402130f823a7dd43005e14c30fc` | Reviewed storage-qualification leaf (2 paths) | `b5800be0`: original and candidate each pass 18 methods plus 63 subtests, with identical 81 JUnit identities. CLI valid/wrong-hash probes return 0/4 and preserve the prior sentinel; no real filesystem qualification is issued. |
| `ad6dd21b8498e858fc1e8f325889ebe34636110f` | Effective ConvTran search dimensions and reused 3W config recipe (4 paths) | `aaef15fc`: six original-base, 56 pre-port and 63 candidate passes. All seven wiring cases and both unknown-key refusals retained. Four ordinary/governed canonical YAML comparisons match the prior production recipe; all model defaults remain unchanged. |
| `763ef1f28f6229c1a2e4356ecbdc08f5189c0faf` | Separate Stage-1 RF CPU launcher (2 paths) | Final `b5800be0` shell bytes retained; one pre-port and 15 candidate passes. Hermetic argv recorder proves claim/budget/CPU flags, one writable run bind, runtime paths, required-input refusals and controlled error propagation without executing the payload. |
| `57b4f63c63700d59ab80fe52521a14405fb1b962` | Stage-1 producer/final publication and lineage (13 paths) | `b5800be0`: 285 pre-port and 316 candidate passes (all 31 new tests plus the same 285 regressions). Ordinary 3W reuses the existing final evaluator; material, profile, parameters, split fields and main/forecast publication retained. Lineage/hash/mtime refusals and disposable repair/no-refit checks pass; zero scoped type errors. |
| `b5b142e1fbfc6963466cc1038d2b8228d228b492` | 3W feature-variant producer/config identity (3 paths) | `aaef15fc`: 137 pre-port and 153 candidate passes, including all 16 mandatory cases after the producer prerequisite. Historical standard/wavelet config hashes and standard call compatibility preserved; governed nonstandard and absent-multiscale paths refuse. Shared/GPU admission remains separate. |
| `9395ac94b37c7575a1ed64f14eba4f67bb556969` | Scoped mechanical lint repair (50 already integrated Python paths) | Local follow-up to `b5b142e1`: 147 focused tests pass before four combined-import restorations; afterward six writer tests, four writer help routes and 32 parent/child alias-identity checks pass. Scoped lint drops 191 to 91; type errors remain 228 with no introduced contexts. Four retained import blocks and fifteen contractual findings remain explicit. |

Exact committed filename scope is reproducible with
`git show --format= --name-status <full-integration-commit>` for each row.
Each row describes source bytes and verification at its named checkpoint.
The mechanical follow-up maps subsequent changes in 50 of those paths through
`final-static/mechanical-implementation/adapted-paths.json`; final source checks
use `9395ac94` with those adaptations included.
Per-path original/candidate SHA256 mappings, actual commands, parent/child
import proofs and JUnit identities are in the verification locations below.
An uncommitted candidate is not a completed capability.

Verification artifacts are local and ignored, with the corresponding source
maps, full commands, diagnostics and JUnit identities retained at these paths:

| Checkpoint | Local artifact directory / primary report |
| --- | --- |
| M4 | `.omo/evidence/m4-amendment/report.md` |
| RAM | `/tmp/offshore-dl-consolidation-20261003/ram-shape/verification.md` |
| Reporting / exact apply | `.omo/evidence/maintenance/report.md` |
| Forecasting diagnostics | `.omo/evidence/forecasting-diagnostics/report.md` |
| A2/A3 | `/tmp/offshore-dl-consolidation-20261003/forecasting-profiles/verification.md` |
| Federation | `.omo/evidence/stage1-federation/report.md` |
| Checkpoint storage | `/tmp/offshore-dl-consolidation-20261003/stage1-checkpoint-storage/report.md` |
| Forecasting HPO | `/tmp/offshore-dl-consolidation-20261003/forecasting-hpo-core/verification.md` |
| Zero-shot | `.omo/evidence/zero-shot/report.md`, including `not-run.json` |
| Numeric guards | `/tmp/offshore-dl-consolidation-20261003/numeric-health/report.md` |
| Ordinary Stage-1 accounting | `/tmp/offshore-dl-consolidation-20261003/stage1-accounting/verification.md` |
| Cache | `.omo/evidence/stage2-cache/report.md`, including `not-run.json` |
| RNG / segment contract | `/tmp/offshore-dl-consolidation-20261003/stage1-resume/verification.md` |
| Fixed grants | `.omo/evidence/stage2-admission/implementation.md` |
| Forecast sampler | `/tmp/offshore-dl-consolidation-20261003/forecasting-sampler/report.md` |
| Final replay | `/tmp/offshore-dl-consolidation-20261003/stage1-final-replay/verification.md` |
| Fixed CPU | `.omo/evidence/stage2-cpu/implementation.md` |
| Trial resume | `/tmp/offshore-dl-consolidation-20261003/stage1-trial-driver/verification.md` |
| Storage qualification | `.omo/evidence/stage1-storage-qualification/report.md` |
| ConvTran | `.omo/evidence/convtran-preparation/final-report.md` |
| RF launcher | `.omo/evidence/stage1-rf-launcher/report.md` |
| Core producer / lineage | `/tmp/offshore-dl-consolidation-20261003/stage1-producer/verification.md` |
| Feature variant | `.omo/evidence/feature-variant-integration/final-report.md` |
| Mechanical lint repair | `/tmp/offshore-dl-consolidation-20261003/final-static/mechanical-implementation/verification.md` |
| Final cross-track | `.omo/evidence/final-cross-track-followup/candidate-report.md` |
| Final static | `/tmp/offshore-dl-consolidation-20261003/final-static/final-followup/verification.md` |
| Alternate CPU environment | `.omo/evidence/second-cpu-environment/report.md` |

These verification outputs are not distributed by the integration commits and
are not an independent backup. Keep their working areas until separately
approved retention/restoration is established.

### M4 assertion associations and reproducibility

Only historical-source assertions change association: the canary's historical
scope comparison uses original candidate `c342ca75bead46a0bc0e15ff08ee1aeb19a8f5a4`
(and HPO rebind `8c66094380ad0f19792dd207015f9b71e8fe659c` for its validator)
against their independently recorded review bases. The dry-run candidate source
hash uses its unchanged recorded producing pin. Historical artifact integrity,
canonical identities, policy flags, expected hashes and negative records remain
unchanged. Current validator behavior, launcher AST/source binding and subprocess
checks still exercise the integration checkout. No historical implementation is
imported to stand in for maintained code.

Fresh-checkout provenance requires the original objects reachable through the
retained published `work/resumable-3w-hpo-sdumont2` history at
`b5800be082cb2b1d5e3cf6df53ffa91cc199b219`, together with the main history. The
existing full-history CI checkout provides that distribution; a shallow or
base-only checkout does not. Local rescue refs alone are insufficient. Missing
objects fail closed, without a reconstructed or integration-revision fallback.

### Verification limitations at these checkpoints

Ruff and basedpyright tool identities are recorded per paired run. Maintenance,
profiles and HPO used unchanged Ruff 0.15.7 and basedpyright 1.39.9; diagnostics
and Stage-1 storage/federation used the borrowed environment's Ruff 0.16.4 and
basedpyright 1.39.10. M4 recorded a clean Ruff result without static-tool version
or checkpoint typecheck attribution; final static verification checks that scope
with explicit tool identities. Each comparison uses the same tool on both arms; counts
across different tool versions are not comparable.

Default type checks remain informational and nonclean: RAM has 23 inherited
errors; reporting 18; profiles 240; HPO core 3; storage/schema 1. Differential
checks found no introduced error signatures in those scopes. Reused additions
retain substantial warning debt (including 159 new profile warnings, 343 new
HPO warnings and 1,035 total storage/schema warnings). No suppression or relaxed
checker configuration was used. Multiwell diagnostics have zero errors and 45
warnings; its shared annotation seam preserves the existing module diagnostics.
New sampler and final-replay files have zero type errors; 86 errors present in
the historical replay fixtures were repaired before committing, rather than
being labeled inherited-main debt. The shared experiment retains its 37
existing errors. RNG contracts and grant admission also have zero type errors;
new warning debt is explicit in their checkpoint artifacts.
The fixed CPU lane has zero type errors, 28 unchanged driver warnings and 295
new-file warnings. Its 13 existing driver lint findings match the baseline;
new files have no lint findings. Both shared shell gate variants execute in
isolated tests. Actual allocation/container behavior remains unverified.
The trial-driver slice has 40 inherited errors (37 experiment, three objective)
and no new-file errors; its new warning contexts are recorded. ConvTran,
storage qualification and RF launcher scopes have zero errors. Their added
warning debt is respectively two shared-driver/115 new-file warnings, 250
new-file warnings and three new test warnings. Paired Ruff checks retain only
existing findings; no checker settings or scientific assertions were relaxed.
Core producer/lineage adds no type errors; its 475 warnings and 14 added/10
removed diagnostic contexts are documented. Five current resumed final traces
match the uninterrupted reference. That measured current reference is distinct
from the unchanged historical trial trace pin.

Exact inherited runtime failures retained in baseline/candidate accounting:

- `test_missingness.py::test_threew_runner_fits_imputer_without_heldout_sentinel`:
  its default CUDA fixture is incompatible with the CPU interpreter.
- `test_forecasting_profile_integration.py::test_optuna_objective_threads_forecasting_preprocessing_profile`:
  fake trial lacks `set_user_attr`.
- `test_packaging_imports.py::test_build_experiment_forwards_label_smoothing`
  and `test_patchtst_build_experiment_sanitizes_short_window_kwargs`: missing
  `data.task` in their fixtures.
- `test_production.py::TestGanymedeOutputNaming::{test_default_naming,test_horizon_mode_naming,test_per_well_mode_naming}`:
  original raw Ganymede input is unavailable.
- `test_production.py::TestEmptySplitsGuard::test_empty_splits_returns_zero_folds`:
  OmegaConf rejects the fixture's MagicMock configuration.

The two RAM CUDA skips, two forecasting Ganymede processed-data skips and two
zero-shot installed-package negative-test skips are unchanged. No inherited
failures were removed or added to a failure baseline. The combined comparison
below retains their exact identities and messages.

### Final verification on frozen source

Final frozen source candidate: `9395ac94b37c7575a1ed64f14eba4f67bb556969`, tree
`9a9d5a0a1b6cc2abf0f87dabeb8dce9996d68df8`. Original base is the approved
`3d2cee59ae8a06e1f4630c8508cd36174d55f03e`, tree
`8deb9a7b840be332b0018d73df988d7f6b6e21e7`. Only the two current navigation/
consolidation documents remained dirty while final source checks ran. The final
documentation commit changes no tested source, configuration or test bytes.

Original-base cross-track result: 860 passed, eight exact inherited failures,
six exact inherited skips, no collection errors. Its unchanged dry-run manifest
case runs once from an owned temporary cwd with a script symlink, preventing its
relative `results/post_fix` output from touching either checkout. Candidate uses
the equivalent isolated-cwd arm. Source hashes and tracked baseline state remain
unchanged. The fresh final candidate comparison on `9395ac94` completed with
2,198 passed, the same eight failures and six skips, plus
63 passed storage subtests. There are no introduced failures, collection errors
or skips. All 2,212 top-level node/status pairs also match the earlier `b5b142e1`
arm; its receipt remains separately retained at
`.omo/evidence/final-cross-track/candidate-report.md`. The final receipt is
`.omo/evidence/final-cross-track-followup/candidate-report.md`.

The main final invocation exits 1 with 2,197 passes/eight failures/six skips in
954.027 seconds; the separately isolated dry-run case exits 0 with one pass in
3.119 seconds. Its actual pytest-child import probe passes separately and is not
double-counted in these results. Producer (31), feature variant (16), ConvTran
(7) and ignore tracking (1) all pass. Failure identities and six skip messages
match the original base; seven failure messages match byte-for-byte, and the
eighth differs only in the generated MagicMock ID. No fixture, expected hash,
scientific assertion or tolerance was relaxed.

The exact 108 protected unrun nodes remain declared: 74 real-weight cases, one
zero-shot CUDA case, 28 external data/workbook/campaign cases and five real-data
cache identity cases. Of these, 79 are collected and deselected and 29 are
outside the bounded selectors. The additional main-arm deselection moves the
dry-run case to its isolated invocation, where it passes exactly once. These
are unexecuted acceptance requirements, not synthetic replacements or new skips.

Before and after the final run, all 665 tracked source/script/test/configuration/
dependency-manifest contents match `9395ac94`. The 137 selected/helper snapshots,
original-base source hashes, interpreter/dependency identity and frozen tree
remain exact. Complete argv, cwd, environment, JUnit identities and import
proofs are retained with the final receipt and under
`/tmp/offshore-dl-consolidation-20261003/final-cross-track-followup/`.

CLI help: all 12 existing base routes and all 17 candidate routes pass, including
package/classification/forecasting/CDF, HPO, validators, diagnostics and zero-shot
entrypoints. Actual selected-interpreter imports resolve the respective checkout;
CUDA is unavailable and offline/no-bytecode restrictions remain effective.
Both arms have identical complete installed name/version dependency identity
`86ccdc673ef0ad1cd3b12956f954995abfa0dad882398ba50b399149a6b7a208`.
Commands and captured output: `/tmp/offshore-dl-consolidation-20261003/final-runtime/`,
using `base/` and the fresh `candidate-followup/` receipts for the final comparison.

Changed-path static baseline: 57 existing Python paths, using unchanged borrowed
Ruff 0.16.4 and basedpyright 1.39.10, reports 167 lint findings, 400 type errors
and 3,512 warnings. The earlier `b5b142e1` full scope reported 254 lint findings,
347 inherited type errors and 9,149 warnings. That exposed 119 unwaived lint
findings; the scoped follow-up repairs 100 and retains nineteen. The fresh
191-path final candidate reports 154 lint findings: 130 exact original-base
matches, five explicitly contextual inherited findings and nineteen held
findings. Type checking reports 347 errors (339 exact plus eight contextual
inherited matches), zero introduced error signatures and zero new-file errors.
Warnings remain nonclean: 9,148 total, comprising 3,160 exact inherited, 5,514
new-file warnings and 474 strict-unmatched shared warnings retained for review.
The latter are not silently waived as inherited. Counts alone do not classify
a diagnostic as inherited; the final report preserves the expression/scope
matching and each contextual adjudication.

All 191 Python files parse and compile in memory, all eight changed shell files
pass `bash -n`, and all three configuration files parse. These are syntax
checks, not physical runtime or semantic grant validation. No bytecode,
checker suppression or checker configuration change was introduced. Final
static commands, tool/binary hashes, dependency identity, source hashes and
parent/child imports are retained under `final-static/final-followup/`.

The retained nineteen consist of twelve contractual `ValueError` findings
(`TRY004`), two explicit public reexports (`PLC0414`), one dynamic frozen-object
negative probe (`B010`), and four changed, already failing import blocks (`I001`).
The original combined `sweep_utils` statements preserve module identity and avoid
28 repeated type diagnostics produced by splitting aliases. No exception type,
negative assertion, tolerance, source pin, checker policy or suppression was
changed to obtain a pass. The repair's before/after source hashes and exact held
locations are recorded in its `adapted-paths.json` and `adapted/held-findings.json`.

Bounded preservation recheck: older local `main`, primary HEAD and all three
rescue targets remain exact. GitHub main still equals the approved base.
No committed changes occur under `reports/`, `results/`, `.omo/`, root runtime
data, `.github/`, requirements/environment/lock paths, or the existing historical
worktree/backup/DVC/Stage-2 documents. `pyproject.toml` changes only registration
of the original `real_weights` test marker. The ConvTran search space and original
unfilled fixed-grant template are the declared new configuration scope;
historical scientific artifacts, source/configuration pins and model defaults
are unchanged. The bounded check compares existing registered HEADs/refs rather
than re-auditing dirty contents or active jobs. Exact result fields are retained
in `/tmp/offshore-dl-consolidation-20261003/final-preservation-proof.json`.

## Preservation and verification dependencies

- Dirty/ignored work and the active forecasting checkout remain intact.
- The existing backup proposal remains blocked on independent destination,
  dependency closure and actual restoration. No backup certificate is issued.
- Remote jobs, missing temporary worktree contents, container retention and
  historical environment gaps remain unknown or unresolved.
- M4 original source objects require the retained published legacy history in
  a fresh checkout. Missing objects must fail; no reconstructed fallback.
- Missing collection dependencies such as `jsonschema` require a separate
  environment/dependency proposal, not installation, stubbing or test exclusion.
- Historical source identity and current implementation behavior are distinct
  checks; neither may be weakened to accommodate an integration.

Both approved unchanged CPU environments have neither a `jsonschema` module nor
its distribution. The second is
`/home/samarone/Documents/rrv1-3w-hpo-resume-worktree/.venv`; bounded preflight
recovered that exact path from the accepted Phase-0 report and verified all 140
CPU pins, Python 3.11.14, torch 2.5.1+cpu, locked TiRex identity and integration
parent/child imports. Neither environment was changed. The second environment
was not used for a test arm; its absence checks are in
`.omo/evidence/second-cpu-environment/report.md` and `preflight.log`.
The audited forecasting launch bundle's mandatory
`tests/test_fhpo_manifest_and_receipt.py:21` imports
`jsonschema.Draft202012Validator`; its full acceptance gate is blocked. A separate
verification-environment proposal must supply that dependency consistently with
the declared environment and test child processes. No install, stub, new skip,
mandatory-test exclusion or lock change is part of this integration.
The held launch/batch, budget, imputer and admission source range is
`f2daf1cf5b55735a35f10a03453f77e5be782c73..5c97f2da55d64a9805443a394060dfd359c1ddda`;
the integrated train-pool HPO/MASE leaf does not close this dependent bundle.

Other precise verification inputs remain unavailable/outside execution scope:
the diagnostic inventory/scenario/summary tests need original
`reports/forecasting_repair/forecasting_audit_spec.json` (blob
`65d5f86a3408cd424f7b3a092c15e05826ebc004`), a scientific-threshold policy artifact
absent from base. It was not manufactured or copied into protected evidence.
Stage-2 dataset wiring needs pinned real raw/processed 3W data and its original
manifest `186f8b43304988dc425587bd55c97b788478c7ac47992c28ed3c9ac2be050101`;
the five cache bit-identity nodes retain their real-data assertions.
Zero-shot weight fidelity, physical workbook reconstruction and completed-DL
sample/metric equality require their original external assets and separate
execution authorization. Synthetic checks do not substitute for these gates.

The full segmented launcher/restart gate has another exact source-distribution
gap: `tests/test_stage1_rejection_classification.py::storage_rejection` executes
the `CHILD` string from historical
`.omo/evidence/resumable-3w-hpo-sdumont2/task-13/reproduce-storage-blocker.py`.
That file is absent from both the integration tree and immutable
`b5800be082cb2b1d5e3cf6df53ffa91cc199b219`. It was not copied from dirty evidence,
manufactured or replaced with a new oracle. The full launcher gate's 106
AST-enumerated cases and
its dependent shared/GPU adapter remain blocked on distribution of the original
helper. The original launcher tests also write historical QA paths and select
hardcoded environments; those require isolated-output/interpreter adaptations
before any separately unblocked execution. Storage-leaf success does not close
this lifecycle gate.

The three held launchers are `scripts/slurm_hpo_3w_segment.sh`,
`scripts/slurm_hpo_3w_segment_cpu.sh` and `scripts/submit_hpo_3w_segments.sh`.
Their Stage-1-only model/CPU/lifecycle fixes retain an explicit pending
disposition; integrating gates, RF and the producer has not silently replaced
them with Stage 2. Their spooled-Slurm project-path fallback also needs review
once the original acceptance helper is distributed. Original launcher QA
requires isolated output paths, the selected interpreter and a fake `scontrol`
alongside its existing scheduler fakes; no real scheduler probe was used.
Stage-2 `shared_feature_cache.py`, shared/GPU HPO wiring and dependent submitter
admission remain held behind this lifecycle gate. The 35-case fake-GPU
preflight gate, real-data dataset wiring and historical task-17/18/19 report
inventory are not claimed passed by the integrated fixed-CPU/grant/cache leaves.

## Pending scientific decision note

These alternatives remain unported. The comparison is deliberately bounded to
their contract boundaries, not a new repository-wide audit.

| Alternative and retained identity | Current contract / minimal comparison | Proposed change, dependencies and interpretation |
| --- | --- | --- |
| R31A canonical identity, `a075cd1321c46421215be38aba207687f8c84408` | Current successful held-out evidence requires unique nonnegative row indices, finite horizon rows and exact declared counts; A2/A3 also preserve fit/profile witnesses. | Add canonical well/origin sample identity across datasets, producer, LightGBM and consumers. Requires coordinated identity/schema migration and existing evidence compatibility decisions. Changes which populations can be compared. |
| R31B/R32 claim tuple, `490f47b942e4d0dae04df81dfef0fc7326196854` / `ed16fba2eafc1932013bcfc8b0297ac78a84259f` | Current `_eligible_evidence({"status": "ok"})` returns true under the legacy unreported-metadata policy; explicit diagnostic/false-claim rows are refused. Identity/artifact validation still precedes real artifact ranking. `direct_evaluation_claim(1)` already emits a nonclaim diagnostic tuple. | R32 requires all four fields (`status`, `claim_grade`, `nonclaim_reason`, `max_samples`) and rejects missing/contradictory tuples without filling defaults. Also quarantines stale outputs on malformed-only aggregation. Requires producer, fixture, consumer and aggregation agreement. Changes legacy claim eligibility and publication behavior. |
| R31C atomic rollback, `a2df25019ecfbaf8341431a6a0bd819cd3f74dd8` | Current rollback can unlink the public target and recreate an earlier snapshot after publication. Contract comparison: an ordinary writer occupying the public name during rollback must remain distinguishable from the transaction's published inode. | Proposed private recovery claim uses Linux `renameat2(RENAME_NOREPLACE)` to preserve a newer writer. Requires race-fixture validation and explicit platform support; no metric interpretation change, but this is a preserved unresolved alternative rather than an automatic port. |
| R33A/B/C working alternatives | All three branch refs remain at original R32 `ed16fba2`; their dirty working variants were recorded in Phase 0 and are preserved. | Authoritative identity, concurrent publication and explicit summary repairs remain separate proposals. Mutable worktree changes are not integration sources. |

The eligibility example was read-only evaluated at `ce72c3ff`; the proposed
closed tuple was compared against original R32 source, not executed as new policy.
No artifact was generated, ranked or promoted by that comparison.

Also preserve the R21/R23/R25/R27 refs at `cc605c5f8be2170390ea9f54603ca3ae6fe9d66d`,
`6bff38e6a6c31cd752c07bcee82ebe33b35602b9`,
`c578b5e8a36484311d285fbc1d34f58f21e5aacc`, and
`64c6550972bf0695a0d706b68db6f0d11034ecea`, plus Todo-16 preserved commits
`27bd8fc46c2d8e1911d4b4d826e5e30d8d67d174` and
`14545280713113069c789fed0b85d663308446e2`. Phase 0 identified overlapping
foundations already integrated and residual alternatives; unmatched patches do
not settle scientific equivalence. Their remaining work is pending explicit
decision. The maintained shared missingness helper stays intact.

## PR and retirement proposals

### Local PR #35 replacement draft

Proposed title: **Forecasting preprocessing, HPO and zero-shot evaluation with
preserved closure provenance**.

Replacement body:

> This draft contains 15 commits and 192 changed files from main
> `3d2cee59ae8a06e1f4630c8508cd36174d55f03e` to
> `fbad29de1f45b169468ae9f7edfbdefbf56abcdb`: historical preprocessing inventory
> and diagnostics, A2/A3 profiles, screening/SDumont tooling, corrected
> forecasting HPO search and imputer scope, trial accounting/MASE provenance,
> audited independent and batch scheduling, pinned raw-history zero-shot
> adapters/evaluation, and the sealed HPO/zero-shot closure publication.
>
> The closure `fhpo-20260925T071101Z` preserves its HPO producer
> `3b6854032bfba763a2de7f69b56f93313ab6961f` and evaluator
> `9d4084a5a651251de2a927da8e07b9af61d9b5bc`. Its three accepted, one refusal and
> four infeasible HPO cells, 64 zero-shot cells and eight persistence anchors
> describe scoped accounting; publication is not independent restoration or
> numerical validation. Publication HEAD is not the producing revision.
>
> Earlier source-history reconstructions remain disclosed. Original `f7da5d2`
> and `51fbbca` identities differ from reconstructed equivalents even where
> trees match. New local rescue refs anchor the originals; they do not establish
> backup restoration or hosted-CI availability.
>
> Hosted Blocking CI run [37123165344](https://github.com/samaronejr/offshore-dl/actions/runs/37123165344)
> on this PR head is red in `ruff-delta`, `contract-scientific`, `compile-import`
> and `baseline-vs-head`. The PR remains a draft. Its old four-commit/no-HPO
> description no longer describes the actual branch. Local consolidation checks
> on a separate, unpushed integration branch repair the mask-serialization and
> optional-PatchTST regressions and verify selected reused capabilities; those
> results are not hosted CI results for this PR head. The missing `jsonschema`
> collection dependency and external model/data/provenance requirements remain
> explicit acceptance gaps. Historical evidence, producer pins and failure
> baselines have not been changed to make tests pass.

This draft was checked against read-only GitHub metadata on 2026-10-03. No title,
body, commit, PR state or remote branch was changed. Historical source claims
remain governed by their original manifests rather than this editorial draft.

### Path/ref-specific, unexecuted lifecycle proposal

| Path / ref | Current disposition and condition before any later retirement |
| --- | --- |
| `/home/samarone/Documents/offshore-dl-consolidation-20261003` / `integrate/offshore-dl-consolidation-20261003` | ACTIVE integration/review workspace. Keep local commits until a separately approved publication/merge and all pending capability gates are resolved. |
| `/home/samarone/Documents/final_msc_prh` / `fkmad-improvement` | PROTECTED primary working area; older `main` remains `1add9dfa`. Dirty/ignored files, external assets and process dependencies forbid retirement. |
| `/home/samarone/Documents/final_msc_prh-forecasting-preprocessing` / `forecasting/preprocessing-audit` | ACTIVE/PROTECTED dirty forecasting work and original closure publication. Do not collect its mutable work; no retirement before pending code, evidence restore and jobs are resolved. |
| `/home/samarone/Documents/final_msc_prh-rrv1-runtime-maintenance` / `integrate/rrv1-runtime-maintenance` | Useful maintenance code reused. Conditional future retirement proposal only after its untracked recovery roots and evidence/environment dependencies are independently restored. |
| `/home/samarone/Documents/final_msc_prh-rrv1-main` / `maintenance/evidence-safe-postprocessing` | Earlier maintenance source remains PROTECTED until exact code/evidence disposition and restore checks close; patch equivalence alone is insufficient. |
| `/home/samarone/Documents/final_msc_prh-rrv1-ram-phases1-3` / `rrv1/3w-runtime-shape-correction` | RAM code integrated; this workspace's environment is actively borrowed. Keep it and the unchanged environment until verification and independent environment recoverability are complete. |
| `/home/samarone/Documents/rrv1-3w-hpo-resume-worktree` / `work/resumable-3w-hpo-sdumont2` | INTEGRATION_PENDING/PROTECTED: full resume/launcher disposition and execution dependencies remain open. Retain its published history for M4 provenance. |
| `/home/samarone/Documents/rrv1-3w-hpo-resume-worktree-wt/stage2-3w-sdumont2-w1` / `work/stage2-3w-sdumont2` | INTEGRATION_PENDING/PROTECTED: cache core alone does not close shared wiring, CPU/GPU lifecycle, evidence or real-data gates. |
| `/tmp/offshore-dl-consolidation-20261003/base` / detached approved base | Temporary verification workspace; propose retirement only after final baseline/candidate evidence is retained. No removal executed. |
| Rescue refs and all original R21/R23/R25/R27/R31/R32/R33/Todo-16 alternatives | PROTECTED original identities and dirty alternatives; no deletion or evidence relocation authorized. |

All other Phase-0 working areas keep their accepted ACTIVE, PROTECTED,
INTEGRATION_PENDING or UNKNOWN status. The two inaccessible registrations remain
UNKNOWN; they are not clean or disposable. The bounded follow-up checks have
not re-audited their contents. No entry is certified ready for retirement while
independent restoration, dirty-content, container-retention and remote-job gaps
remain open. The eventual target is integration, classification, forecasting and
temporary maintenance working areas, without a deletion quota or permanent
divergent task branches.
