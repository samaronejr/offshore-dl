# rrv1 M0 Discovery Ledger — Exit Document

> **Issue:** I-15 — Discovery ledger D-1…D-8
> **Campaign:** `rrv1-post-pr8-rerun-validation-20260813`
> **Purpose:** close every discovery item D-1…D-8, resolve every stated assumption A-1…A-7, and consolidate every measured delta between the campaign plan's asserted facts and the reality measured at the campaign SHA.
> **Status:** M0 exit criteria assessment is in [§8](#8-m0-exit-checklist). One exit criterion is blocked by P1.

---

## ⚠️ Read this first: this document may not be committable

`.gitignore:82` ignores the entire `docs/` directory. Every rrv1 doc deliverable, including this
file, is currently invisible to `git status` even with `--untracked-files=all`. `AGENTS.md`
simultaneously names `docs/` an authoritative surface. That contradiction is problem **P1** and it
is unresolved.

The practical consequence is precise and uncomfortable: **the M0 exit evidence exists on disk but
cannot enter the repository history without a user decision.** A milestone artifact that cannot be
committed cannot bind to a commit SHA, and an artifact that cannot bind to a SHA is not provenance
under this campaign's own rules (plan Definition of Done item 1). See [§7 P1](#p1-docs-is-gitignored)
for the two candidate resolutions. Nothing is applied here.

---

## 1. 📌 Measurement header

| Field | Value |
|---|---|
| Campaign SHA | `c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86` (merge of PR #8) |
| Repository tree hash | `dd4d9f2126f208e00113ae953ad74ffa3b232123` |
| First parent (pre-PR #8) | `d8a0a4fa9ac3f5fa1049768b7c09b84d4e1b35ec` |
| PR #8 head | `5da7c6ff4652214a5477c296198b096ed52b2e6d` |
| Campaign worktree | `/home/samarone/Documents/final_msc_prh-rrv1-main`, branch `rrv1/main-c006575a` |
| Protected worktree | `/home/samarone/Documents/final_msc_prh` @ `fkmad-improvement/d2c91de` — **read-only, never written** |
| Measurement dates | 2026-08-13 (env bootstrap, D-3/D-4/D-5/D-6/D-7/D-8, I-16 audit) and 2026-08-14 (D-1, D-2, baseline suite) |
| Interpreter | Python 3.11.14 (`timesfm` pins `python_version < '3.12'`, so 3.11 is the canonical FM interpreter) |
| Environment | `.venv` in the campaign worktree; torch 2.5.1+cu124, CUDA available, NVIDIA RTX 3090 24 GB |
| Release posture at this SHA | `release_status=source_only`, `rerun_required=true`, `performance_status=unknown`, `benchmark_rerun_performed=false`, `promotion_allowed=false` |

**Nothing in this document implies performance.** Every number here is an inventory measurement,
a count, a version, or a source-code contract. No benchmark metric is asserted, revised, or
promoted.

Evidence fragments consolidated by this document:

| Fragment | Covers |
|---|---|
| `docs/rrv1_discovery/m0-import-matrix.md` | environment bootstrap, import matrix, CUDA, pip freeze |
| `docs/rrv1_discovery/d4-d5-registries-and-wells.md` | D-4 delta table, D-5 eligible wells |
| `docs/rrv1_discovery/d3-d7-d8-audit-fkmad-cdf.md` | D-3 label map, D-7 verdict, D-8 verdict |
| `docs/rrv1_discovery/m2-dependency-impact-table.md` | dependency drift verdicts, recommended pins |
| `docs/rrv1_worktrees.md` | I-16 worktree hygiene audit |
| `tests/baselines/inherited_failures.md` / `.txt` | inherited-failure classification ledger |
| `.omo/notepads/rrv1-post-pr8-rerun-validation-20260813/*` | measured learnings, problems P1–P9, decisions |

Two further M0-adjacent deliverables are **in progress under concurrent tasks** and are referenced,
not described, here: `.github/workflows/` plus `docs/ci.md` (WS1), and `scripts/ci/emit_receipt.py`
plus `docs/environment.md` (WS2).

---

## 2. ✅ Discovery closure table (D-1 … D-8)

| Item | Question | Verdict | Evidence |
|---|---|---|---|
| **D-1** | Record both dirty-entry counts on the protected tree at M0 and confirm the read-only policy. | **CLOSED.** Porcelain default **1,114**; `--untracked-files=all` **17,057** at M0, drifting to **17,062** by the I-16 audit. The plan's 17,050 was an earlier `-uall` reading. Policy is unchanged under every count: the tree is read-only. | notepad `learnings.md:7-9`; `docs/rrv1_worktrees.md` §"Measured counts and plan drift" |
| **D-2** | Re-measure the externally supplied "~636 changed-path basedpyright diagnostic identities" at `c006575a`. | **CLOSED.** **615 errors + 4,910 warnings = 5,525 diagnostics** over the 149 changed non-test Python files, using basedpyright 1.39.10 (pyright 1.1.412) in an isolated throwaway venv. Corroborates the external figure within ~3% on the error-severity reading. | notepad `learnings.md:103-125` |
| **D-3** | Confirm the A1–A7 / B1–B9 label mapping against the merged canonical source. | **CLOSED.** All 16 labels map to `reports/verified_theory_implementation_errors.md:24-43` as merged, and each carries at least one executable regression-test node ID. | `docs/rrv1_discovery/d3-d7-d8-audit-fkmad-cdf.md` §D-3 |
| **D-4** | Re-verify plan facts F5, F8, F9 against the merged tree. | **CLOSED with substantial deltas.** 8 MATCH rows, 9 DELTA rows. Registries enumerated; `resolve_results_dir` read fallback discovered; percent-encoding discovered; HPO layout incomplete in plan; manifest order differs. Full detail in [§4](#4-plan-delta-register). | `docs/rrv1_discovery/d4-d5-registries-and-wells.md` §"D-4 delta table" |
| **D-5** | Derive the authoritative per-dataset eligible well sets from merged configs. | **CLOSED.** Authoritative key is `data.preprocessing_contract.well_policy.eligible_wells`. Ganymede 7, SPE Berg 53, Volve 6, Inner Mongolia 29. Verbatim YAML blocks captured. | `docs/rrv1_discovery/d4-d5-registries-and-wells.md` §D-5 |
| **D-6** | Probe the execution venue: cluster identity, partitions, Singularity/Apptainer. | **CLOSED, and the answer is negative.** No SLURM (`sbatch`/`sinfo`/`squeue` absent), no Singularity/Apptainer. Docker present. GPU RTX 3090 24 GB, driver 580.173.02. Datasets local in the protected tree (2.0 G raw + 2.8 G processed). 157 GB free on `/`. | notepad `decisions.md:3-24`; `learnings.md:11-14` |
| **D-7** | Does FK-MAD A0 confirmatory take parameters from Stage-1 HPO or from checked-in fixed params? | **CLOSED — from Stage-1 HPO.** `run_fkmad_fixed_params_eval.py` requires `--source-result` and has no checked-in-parameter mode; the claim-grade validator must pass on that artifact before `hpo.best_params` is applied. **Therefore wave 3W-2 BLOCKS on wave 3W-1.** | `docs/rrv1_discovery/d3-d7-d8-audit-fkmad-cdf.md` §D-7 |
| **D-8** | Do PR #8 changes interfere with the CDF zero-shot / foundation-model path? | **CLOSED — MUST_RERUN.** `run_fm_cdf()` crosses PR #8's new shared fold aggregation (A2/A7 nullable dispersion) and the new strict serializer. Non-interference is not proven, and the conservative rule required positive proof. | `docs/rrv1_discovery/d3-d7-d8-audit-fkmad-cdf.md` §D-8 |

**All eight discovery items are closed.** Two residual open questions sit *inside* closed items and
are named rather than hidden:

1. The exact runtime `MODEL_REGISTRY` key set cannot be fixed from source alone, because 7 of the 14
   keys are import-guarded. It is dependency-state-dependent by design, and the registry guard *is*
   the `model_unavailable` mechanism (`src/offshore_dl/run_experiment.py:65-93,190-213`).
2. `results/hpo/` was observed as an untracked/ignored local tree in an early M0 notepad reading but
   is absent from the merged Git tree and from the clean worktree on fresh measurement. The cause of
   that checkout-state drift was not determined. It does not change any merged source contract.

---

## 3. 🔬 Assumption resolution table (A-1 … A-7)

| Assumption | Plan's stated hypothesis | Measured outcome | Status | Evidence |
|---|---|---|---|---|
| **A-1** | The `ulw-plan` skill is unavailable; the plan follows its evidenced conventions instead. | Process assumption only; the plan artifact exists at `.omo/plans/rrv1-post-pr8-rerun-validation-20260813.md` and was followed. No measurement applies. | **CONFIRMED (process, not measured)** | plan `:22` |
| **A-2** | "~1,113" vs 17,050 is a counting-method difference; policy identical either way. | Exactly right on mechanism, wrong on both numbers. Default porcelain is **1,114** (the user's "~1,113"); `-uall` is **17,057**, later **17,062**, not 17,050. Policy is identical under all readings. | **CONFIRMED (mechanism) / CORRECTED (values)** | notepad `learnings.md:7-9`; `docs/rrv1_worktrees.md` |
| **A-3** | "~636 basedpyright identities" is externally supplied and must be re-measured. | Measured **615 errors** (+4,910 warnings) on 149 changed non-test files. Within ~3% of the external figure; the figure almost certainly counted errors only. | **CONFIRMED, with a material caveat** — no pyright/basedpyright config is committed, so basedpyright ran in its default strict-ish `reportAny`-on mode. The absolute count is highly config- and version-sensitive. | notepad `learnings.md:103-125` |
| **A-4** | A1–A7 / B1–B9 map to the canonical merged `verified_theory_implementation_errors.md`. | Exact map confirmed at `:24-43`, with executable node IDs added for every label. | **CONFIRMED** | `d3-d7-d8-audit-fkmad-cdf.md` §D-3 |
| **A-5** | F5/F8/F9 were read from the dirty tree and must be re-confirmed. | Re-confirmation found 9 deltas across the three facts. The assumption that re-verification was necessary is fully vindicated. | **CONFIRMED as necessary; the underlying facts are PARTIALLY CORRECTED** | `d4-d5-registries-and-wells.md` §D-4 |
| **A-6** | Eligible sets are authoritative only in merged configs; "Inner Mongolia 29 vs 30"; historical sparse-h90 wells are hypotheses, never hard-coded. | Ganymede 7, SPE Berg 53, Volve 6, Inner Mongolia 29 eligible + `56-14X` excluded = 30 total. The 29-vs-30 ambiguity is resolved. All five historical sparse-h90 identifiers are **eligible** in config and none is an exclusion. | **CONFIRMED, ambiguity RESOLVED** | `d4-d5-registries-and-wells.md` §D-5 and §"Historical sparse-h90 identifier cross-check" |
| **A-7** | HPC identity/partitions/Singularity are as encoded in `scripts/*.slurm\|sh`; a cluster probe is part of M0. | Those encodings describe a cluster that **is not reachable from this host**. No SLURM, no Singularity/Apptainer. Docker present, one RTX 3090, datasets local. | **CORRECTED** — the venue assumption does not hold locally. See [§6](#6-what-changed-in-the-campaign-schedule). | notepad `decisions.md:3-24` |

---

## 4. 🧾 Plan-delta register

This is the core deliverable. Every row is a place where the plan's asserted fact differs from what
was measured at `c006575a`. Deltas are the expected product of a milestone whose job was to
challenge the plan; a plan that survived M0 unchallenged would have meant M0 failed.

### 4.1 Repository and process facts

| # | Plan's asserted fact | Measured at `c006575a` | Consequence for later milestones |
|---|---|---|---|
| Δ1 | F1: **17,050** dirty entries on the protected tree. | **1,114** porcelain-default / **17,057** `-uall` at M0, **17,062** `-uall` at the I-16 audit. | None to policy — read-only under every count. Matters only so that a future reader does not treat 17,050 as a checksum. |
| Δ2 | F3: **25** worktrees registered. | **30** at M0; **31** at the I-16 audit (including the rrv1 worktree). Zero stale registrations; git reports none prunable. | `git worktree prune` remains **globally forbidden**. One registration (`todo15-r26-qa-1APBnc/head` @ `d6e4e3e`) is the sole anchor of a commit cited by three evidence files. |
| Δ3 | F4 / WS1: `tests/` has **68 files, ~673 collected**; README repeats 673. | **176 test files**; **3,515 collected** in the authoritative baseline run. PR #8 added a large contract-test surface. | Every plan and README test-count fact is stale. CI job sizing, wall-clock estimates, and the `tests/README.md` header all need revision. |
| Δ4 | F4: **41** inherited failures, matched identity at both ends of PR #8. | **50** inherited failures in the authoritative post-`openpyxl` run (`50 failed, 3,477 passed, 4 skipped, 0 errors`, 2,722 s). The *first* run, before `openpyxl` was discovered, was `78 failed, 3,344 passed, 4 skipped, 92 errors`. Classes: (a) environment 3, (b) test-defect 18, (c) true-red 6, (d) data-absence/optional-dependency 23. | The +9 delta is recorded, not normalized. The comparator gates on **set difference**, never on totals, so a changed total is not itself a failure signal. Four disclosed known-reds (KR-A1-001…004) carry forward. |
| Δ5 | F7: no lockfile, unbounded floors. | Confirmed, and the floors resolved to **major-version-newer** libraries than any historical campaign used: transformers 5.15.0, numpy 2.3.5, scikit-learn 1.8.0, optuna 4.9.0, mlflow 3.15.1, pytest 9.1.1. `tirex-ts` resolved to floating-head commit `2226da4c9fa298ff34ad5af05369851674d622e5`. | Drift-by-default. No predictive model family is `SAFE` for claim promotion under this resolution. See the M2 dependency table for the recommended pin block and the one targeted down-pin (`transformers==4.57.3`). |
| Δ6 | F7: `requires-python >= 3.11`; no ruff / basedpyright / mypy config. | Confirmed exactly. `timesfm`'s `python_version < '3.12'` marker forces 3.11.x for any FM-complete environment ⇒ canonical interpreter **3.11.14**. | Any CI typing lane must ship its own pinned config *and* pinned tool version, otherwise the D-2 baseline drifts for reasons unrelated to code. Recommend informational, blocking only on **new** diagnostics in changed files. |

### 4.2 Model surface, results contract, HPO (F5 / F8 / F9)

| # | Plan's asserted fact | Measured at `c006575a` | Consequence |
|---|---|---|---|
| Δ7 | F5 did not enumerate `MODEL_REGISTRY`. | **7 unconditional** keys (`lstm`, `deeponet`, `deeponet_trunk_clf`, `tcn`, `inception_time`, `convtran`, `chronos`) + **7 import-guarded conditional** keys (`patchtst`, `timesfm`, `tirex`, `fkmad`, `random_forest`, `mambasl`, `convtimenet`) = **14 total** once `mamba-ssm` is installed. | The registry guard *is* the `model_unavailable` mechanism. A missing optional dependency silently shrinks the model universe rather than failing loudly at dispatch — receipts must therefore record the resolved registry, not the source-declared one. |
| Δ8 | F5: standard forecasting `TREE_MODELS = []`. | **CONFIRMED** as a literal `[]` in all four standard forecasting launchers (Ganymede, SPE Berg, Volve, Inner Mongolia); every downstream tree branch is unreachable from the standard matrix. The separate 3W feature launcher uses a *different* non-empty `TREE_MODELS = ["random_forest"]`. | No change to the forecasting matrix. Do not conflate the two `TREE_MODELS` symbols when reading the 3W feature surface. |
| Δ9 | F5: 3W feature-production model surface. | Materially larger and differently shaped than stated: compact `lstm`/`patchtst` were omitted by the plan; there is **no compact `inception_time`**, only `inception_time_raw`; `tirex` is absent from `ALL_MODELS`, so an explicit `--models tirex` is rejected before the TiRex-embeddings+RF path is reached (that path is a separate default run). | 3W Stage-2 planning must be re-derived from `scripts/run_production_3w_features.py`, not from the plan text. |
| Δ10 | F8: `resolve_results_dir` priority is explicit arg > `OFFSHORE_DL_RESULTS_DIR` > `results/post_fix`. | True for **writes only**. The reader (`for_write=False`) has an **undocumented fallback chain**: `post_fix` (if it contains JSON) → **`pre_fix`** → flat `results`. | **This is plan risk R5 made concrete.** A reader can silently land in **quarantined** `pre_fix` audit history and believe it is current evidence. rrv1 must pin `OFFSHORE_DL_RESULTS_DIR` explicitly on every job, and receipts must record the resolved root. |
| Δ11 | F8: forecasting filename contract `(dataset)_h(horizon)_(multi_well\|per_well)[_(well)].json`. | Shape correct, but the well identifier is **URL-percent-encoded** with `quote(safe='')`. Ganymede `49/22-Z01Z` becomes `49%2F22-Z01Z`. Parsing round-trips via `unquote` then re-`quote`; **non-canonical encodings fail**. | Any manifest, expected-grid, or checksum tooling that constructs filenames from raw well text will silently miss Ganymede cells. Manifest cell IDs must use the canonical encoded form. |
| Δ12 | F8: local `results/` contains only `README.md`; campaign trees are HPC-side. | `results/post_fix/` and `results/pre_fix/` are **tracked in the merged Git tree**; `results/hpo/` is **absent** from both the merged tree and the clean worktree. No ignore rule matches any of the three. | The "external-only" mental model is wrong for `post_fix`/`pre_fix`. `results/pre_fix/**` remains quarantined audit history regardless of tracking status. |
| Δ13 | F9: HPO campaign layout `results/hpo/<dataset>/<campaign-id>/<model>.json` + `summary.json` + `optuna/`. | Baseline layout matches, but the real logic has more forms: optional 3W `<preprocessing_profile>/`; optional forecasting `<preprocessing_profile>/<evaluation_track>/`; legacy no-campaign paths; and forecasting result suffixes `<model>_<horizon>.json`. No-campaign summary is `results/hpo/summary_<dataset>.json`. | Manifest path derivation must cover every form or it will mis-locate artifacts and report false `missing` cells. |
| Δ14 | F9: `hpo_3w_models.txt` order `random_forest, deeponet, mambasl, lstm, fkmad, convtimenet, patchtst`. | Same seven-model **set**, different **order**: `lstm, patchtst, deeponet, fkmad, mambasl, convtimenet, random_forest`. The loader preserves file order. | SLURM array index → model mapping must be read from the file, never assumed from the plan text. |
| Δ15 | F9: "FK-MAD 5-seed tooling exists (`slurm_fkmad_fixed_params_seeds.sh`, `submit_fkmad_fixed_params_seeds.sh`, …)". | **Both shell launchers DO NOT EXIST** at `c006575a` — untracked and absent, confirmed by `git ls-files` and filesystem lookup. Merged reports still list them, and `tests/test_fkmad_confirmatory_cli.py:120-146` still shells out to one (exit 127). | Problem **P4**. WS6 must build the tooling or drop the dependency. `run_fkmad_fixed_params_eval.py` does exist and is the surviving executable contract. |
| Δ16 | F9: `run_optuna_hpo.py --dataset` choices `{3w, ganymede, spe_berg, volve}`. | **MATCH.** `inner_mongolia` is genuinely absent from the HPO path. | Inner Mongolia forecasting cells have no HPO wave; plan the matrix accordingly. |

### 4.3 Wells, venue, and claim conflicts

| # | Plan's asserted fact | Measured at `c006575a` | Consequence |
|---|---|---|---|
| Δ17 | A-6: "Inner Mongolia 29 vs 30" ambiguity. | **Resolved: 29 eligible + 1 excluded (`56-14X`) = 30 total.** Volve is 6 eligible + 1 excluded (`NO_15_9-F-4_AH`). SPE Berg 53 with an empty exclusion list. Ganymede 7 with an empty exclusion list. | Per-well cell counts derive from **eligible** sets: 7 + 53 + 6 + 29 = 95 wells. |
| Δ18 | A-6: historical sparse-h90 exclusions (IM `57-14X`,`57-15X`; SPE Berg `well_11`,`well_2`; Volve `NO_15_9-F-5_AH`). | **All five are ELIGIBLE in config and none appears in `excluded_wells`.** | h90 exclusions must be **re-derived from window/coverage feasibility** by the fail-closed producer and emitted as `excluded_by_contract: insufficient_series(...)`. Hard-coding the historical five would fabricate a contract that does not exist. Absent output is never a performance statement. |
| Δ19 | A-7 / plan §7: canonical SIF, `singularity exec --nv`, SLURM partitions `gpu`/`cpu`. | Not available on this host. Docker only. | M4 canaries run **locally** on the RTX 3090 — plan-sanctioned by §9a ("or local CPU if 3W processed data available locally — M0 determines data locality") and §9c ("or local GPU if data present"). M0 determined data **is** local. M5–M7 full matrices remain HPC-only and out of scope for this machine. Plan §7's canonical-SIF requirement **cannot be satisfied here**: M2 is a partial, and must not be claimed complete on this host. |
| Δ20 | Receipts assume SLURM/container identity fields are populated. | For locally executed canaries, `slurm_job_id`, `container_digest`, and `sif_sha256` have no true value. | These fields must be **declared-but-nullable** and never fabricated. A null with a recorded reason is provenance; a fabricated value is fraud. |
| Δ21 | Merged README asserts `C-CDF-003=preserved` for CDF foundation `forecast_error_*` rows. | D-8 shows that path crosses PR #8's changed aggregation (`evaluation/aggregation.py:262-341`) and changed serializer (`utils/serialization.py:47-104`) via `scripts/run_production_cdf.py:235-265,360-391`. | Problem **P5**: a **released claim appears unsupported by the code path**. Conservative default is rerun. This needs explicit scientific adjudication, and the README row should be corrected rather than quietly overridden. |
| Δ22 | Plan I-8 / §4 schedules FK-MAD 5-seed (F2) parallel to the Stage-1 wave (F4). | D-7 proves the parameter source is the Stage-1 HPO artifact's `hpo.best_params`, gated by the claim-grade validator. | **Wave 3W-2 BLOCKS on wave 3W-1.** The plan's parallel scheduling is invalid. See [§6](#6-what-changed-in-the-campaign-schedule). |

### 4.4 Packaging defects discovered during M0

| # | Finding | Measured evidence | Consequence |
|---|---|---|---|
| Δ23 | `openpyxl` is an **undeclared required** dependency. | 240 occurrences of `No module named 'openpyxl'` in the first full-suite JUnit, accounting for ~120 of 170 problem nodes (all 92 errors + 28 failures). It appears nowhere in `pyproject.toml` or `docker/Dockerfile`, yet `preprocess_spe_berg.py`, `preprocess_inner_mongolia.py`, and `preprocess_volve.py` all read `.xlsx` sources. Installing `openpyxl==3.1.5` took `test_spe_berg_dataset.py` + `test_volve_dataset.py` from 63 problems to **63/63 pass**. | Problem **P7**. Three of six datasets cannot be preprocessed without it. This is a genuine packaging defect and must be fixed in `pyproject.toml` core dependencies, not absorbed into the inherited-failure baseline. |
| Δ24 | `pywt` (PyWavelets) is a second undeclared dependency. | 6 nodes in `tests/test_wavelet.py` fail on `WaveletFeatureExtractor requires pywt`. Not declared anywhere. | Problem **P9**. Wavelet feature variants (`wavelet_rf`, `wavelet_deeponet`, 3W Stage-2) depend on it. Decide core vs a `[wavelet]` extra; until then those 6 stay legitimately red. |
| Δ25 | Git worktrees do **not** share untracked directories. | The clean rrv1 worktree's `data/` is a **12 K empty scaffold**. The real 2.0 G `data/raw` + 2.8 G `data/processed` live **only** in the protected dirty tree. | Problem **P8**. M4 canaries need a **read-only** route to that data. A config/env override is preferred over a symlink, because a symlink creates a write path into the protected tree. Decision needed before M4. |
| Δ26 | `mamba-ssm` fails under PEP 517 build isolation. | `ModuleNotFoundError: No module named 'torch'` during requirement discovery, before CUDA-toolchain detection. | Problem **P2**, since **resolved**: installing `causal_conv1d==1.6.2.post1` and `mamba_ssm==2.3.1` with `--no-build-isolation` succeeds (the Dockerfile already does this). `MODEL_REGISTRY` then reaches 14 entries with `fkmad` and `mambasl` present. Avoid `mamba_ssm==2.3.2.post1`: it pulled incompatible Torch 2.13/CUDA 13. |
| Δ27 | Three test modules import `typing.override` (Python 3.12+) while `timesfm` pins `python < 3.12`. | Collection errors on `test_forecasting_target_scale.py`, `test_optuna_aggregate_objective.py`, `test_production.py`. | Problem **P3**, largely resolved by sourcing `override` from `typing_extensions` in the affected modules. The repository shipped tests incompatible with its own declared dependency floor — worth a source-side fix rather than an environment workaround. |

### 4.5 Note on the collected-test-count sequence

Four different collection counts appear across the M0 fragments. They are not contradictory; they
are a chronology, and the sequence is recorded rather than flattened to one number:

| Reading | Count | State of the environment |
|---|---:|---|
| Import-matrix probe | 3,288 collected, 6 collection errors | before `typing.override` and `mamba_ssm` repairs |
| Post-`typing.override` repair | 3,414 collected, 5 errors | `mamba_ssm` still missing |
| Post-`mamba_ssm` install | 3,477 collected, 1 error | one residual `typing.override` error |
| **Authoritative baseline run** | **3,515 collected** | full environment, `openpyxl` installed |

The `inherited_failures.md` provenance note cites 3,531/3,288-era figures in its narrative; the
**3,515** figure attached to the `50 failed / 3,477 passed / 4 skipped / 0 errors` run is the one
bound to JUnit SHA256 `897304ec…` and is the authoritative M1 input. The residual spread reflects
collection-time dependency state, not test-suite instability.

---

## 5. 🚧 Blocking problems P1–P9

| ID | Problem | Status | Decision needed |
|---|---|---|---|
| **P1** | `docs/` is gitignored (`.gitignore:82`); every rrv1 doc deliverable is uncommittable, while `AGENTS.md` calls `docs/` authoritative. | **OPEN — blocks the M0 exit criterion** | **User decision.** Option A: `git add -f docs/rrv1_*.md`, matching the precedent of the two already-tracked `docs/` files but perpetuating the inconsistency. Option B: add a targeted negation (`!docs/rrv1_*`, mirroring the existing `scripts/` / `!scripts/` pattern immediately above line 82). Recommend B. Neither is applied here — editing `.gitignore` is a repository-policy change. |
| **P2** | `mamba-ssm` install failure ⇒ `fkmad` and `mambasl` absent from `MODEL_REGISTRY`. | **RESOLVED** | None. Install with `--no-build-isolation` after torch; pin `mamba-ssm==2.3.1` + `causal-conv1d==1.6.2.post1`. Do not take 2.3.2.post1. |
| **P3** | `typing.override` imported by test modules under a `python < 3.12` FM pin. | **LARGELY RESOLVED** (test import sources changed to `typing_extensions`) | Whether the fix lands as a source PR in the clean worktree, and whether any residual node remains. |
| **P4** | `slurm_fkmad_fixed_params_seeds.sh` and `submit_fkmad_fixed_params_seeds.sh` do not exist; `tests/test_fkmad_confirmatory_cli.py` shells out to one (exit 127). | **OPEN** — disclosed known-red **KR-A1-001** | WS6 must either author the launchers or drop the dependency and repair the test. Do not weaken the assertion. |
| **P5** | README `C-CDF-003=preserved` conflicts with the D-8 MUST_RERUN finding. | **OPEN — needs scientific adjudication** | Conservative default is rerun. The README row should be corrected; a released claim that the code path does not support cannot stand on the strength of having been released. |
| **P6** | Dependency drift: unbounded floors resolved to major-version-newer libraries. | **OPEN, characterised** | The M2 impact table gives per-family verdicts. No predictive family is `SAFE`. One targeted down-pin (`transformers==4.57.3`) plus an exact freeze of everything else, then bridge canaries. |
| **P7** | `openpyxl` undeclared but required by 3 of 6 dataset preprocessors. | **OPEN — source fix required** | Add to `pyproject.toml` core dependencies. Packaging defect, not an inherited test failure. |
| **P8** | Clean worktree has no datasets (12 K scaffold); the 4.8 GB lives only in the protected tree. | **OPEN — blocks M4** | Choose a **read-only** access route. Config/env override strongly preferred over a symlink, because a symlink creates a write path into a tree the campaign has declared untouchable. |
| **P9** | `pywt` undeclared; 6 wavelet nodes red. | **OPEN** | Declare under core or a `[wavelet]` extra. Until then the 6 nodes remain legitimately red and disclosed. |

---

## 6. 🔀 What changed in the campaign schedule

Two M0 findings change the plan's execution graph. Both are consequences of evidence, not of
preference.

**1. Wave 3W-2 now blocks on wave 3W-1 (D-7).** The plan's issue table scheduled FK-MAD five-seed
confirmation (PR-F2) as parallel to the Stage-1 HPO wave (PR-F1), on the open question of whether
A0 confirmatory parameters come from checked-in fixed params. They do not. `run_fkmad_fixed_params_eval.py`
requires `--source-result`, and `load_source_result()` rejects anything that fails the claim-grade
3W HPO validator. There is no checked-in-parameter mode to fall back to, and the two shell launchers
that might have supplied a different policy do not exist (P4). The dependency is hard.

**2. CDF foundation rows must be rerun (D-8).** The plan's §"Foundation-model rows" allowed
historical FM rows to remain `provenance only` *if* D-8 proved the zero-shot CDF path untouched.
It is not untouched, so the plan's own stated default — rerun both families — applies.

```mermaid
flowchart LR
    accTitle: Revised rrv1 3W and CDF wave dependency order after D-7 and D-8
    accDescr: Wave 3W-1 Stage-1 HPO must complete and pass its claim-grade validator before wave 3W-2 FK-MAD five-seed confirmation can start, because the confirmatory evaluator requires a validated Stage-1 source artifact. CDF trained reconstruction and CDF foundation forecast-error are two separate rerun families, both required.

    m4["🧪 M4 canaries<br/>local RTX 3090"]
    w1["📊 Wave 3W-1<br/>Stage-1 HPO<br/>(7 models)"]
    gate{"🔒 claim-grade<br/>validator pass?"}
    w2["🎯 Wave 3W-2<br/>FK-MAD 5 seeds<br/>41 42 73 104 137"]
    w3["🧩 Wave 3W-3<br/>exact 4-member ensemble"]
    cdf_t["🔁 CDF trained<br/>reconstruction rerun"]
    cdf_f["🌐 CDF foundation<br/>forecast-error rerun"]

    m4 --> w1 --> gate
    gate -->|"yes: best_params available"| w2
    gate -->|"no"| blocked["❌ 3W-2 cannot start"]
    w2 --> w3
    m4 --> cdf_t
    m4 --> cdf_f

    classDef process fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef gatecls fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef danger fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d

    class m4,w1,w2,w3,cdf_t,cdf_f process
    class gate gatecls
    class blocked danger
```

**3. Venue split (D-6).** M4 canaries run locally; M5–M7 full matrices remain HPC-only and cannot
run on this host. M2 cannot be completed here because no SIF can be built. Receipts must carry
honest nulls for `slurm_job_id`, `container_digest`, and `sif_sha256` on locally executed work.

---

## 7. 📎 Standing hazards carried into M1+

### P1: `docs/` is gitignored

Covered above and in §5. It is listed again here because it is the only M0 finding that affects
whether this document can function as evidence at all.

### R5 made concrete: the silent `pre_fix` read fallback

`resolve_results_dir(for_write=False)` will fall back to `results/pre_fix/` when `post_fix` holds no
JSON. `results/pre_fix/` is **quarantined audit history, not current benchmark evidence**. A reader
that does not pin its root can therefore consume quarantined artifacts and report them as current
without any error, warning, or log line. Every rrv1 job must set `OFFSHORE_DL_RESULTS_DIR`
explicitly, and every receipt must record the resolved root so a validator can catch the mistake
after the fact.

### Cross-epoch comparisons are version-confounded

No pre-rrv1 `pip freeze` for the May/June 2026 campaign environment exists anywhere in the
repository. "Historical era" in the M2 table therefore means the declared floor, not a recovered
lock. All-rerun rrv1 comparisons can be internally valid under one exact environment; any
historical-vs-rrv1 delta requires paired bridge evidence and must never be attributed to the
repaired protocol alone.

---

## 8. 🏁 M0 exit checklist

Plan M0 exit criteria, assessed honestly:

| # | Exit criterion | Status | Evidence |
|---|---|---|---|
| 1 | `git fetch origin` completed; campaign SHA present locally | **MET** | `d8a0a4f..c006575 main`; fetch verified not to alter the protected tree (1,114 before and after) |
| 2 | Clean worktree at the exact SHA proven | **MET** | `rrv1/main-c006575a` @ `c006575a…`, tree `dd4d9f21…`, porcelain `-uall` = 0 at creation |
| 3 | D-1…D-8 all closed with evidence links | **MET** | [§2](#2--discovery-closure-table-d-1--d-8) |
| 4 | Every assumption A-1…A-7 resolved with evidence | **MET** | [§3](#3--assumption-resolution-table-a-1--a-7) |
| 5 | Deltas vs the plan listed | **MET** | [§4](#4--plan-delta-register) — 27 recorded deltas |
| 6 | Import matrix table produced | **MET** | `docs/rrv1_discovery/m0-import-matrix.md` |
| 7 | Disk / quota probe | **MET** | 157 GB free on `/` (83% used); datasets 2.0 G raw + 2.8 G processed |
| 8 | Full-suite run in the current environment (context only) | **MET** | 50 failed / 3,477 passed / 4 skipped / 0 errors; 3,515 collected; JUnit SHA256 `897304ec…` |
| 9 | I-16 worktree audit filed | **MET** | `docs/rrv1_worktrees.md`; 31 registrations, 0 removals, 0 destructive operations |
| 10 | **`docs/rrv1_discovery.md` merged** with all D-items closed | **NOT MET — blocked by P1** | The document exists and is complete, but `docs/` is gitignored, so it cannot be staged, committed, or merged without a `.gitignore` decision or a forced add |

### Verdict

**M0's substantive discovery work is complete. M0's formal exit is NOT met**, because criterion 10
requires this document to be *merged*, and P1 makes that impossible under current repository
policy. That is a one-line configuration decision away from resolution, but it is a user decision,
not an agent decision, and it must not be papered over: a milestone artifact that cannot bind to a
commit SHA does not satisfy this campaign's own provenance rules.

### Next authorized action

1. **Resolve P1** — user chooses `git add -f` (Option A) or a targeted `.gitignore` negation
   (Option B, recommended). Then commit `docs/rrv1_discovery.md`, `docs/rrv1_discovery/*`, and
   `docs/rrv1_worktrees.md` in the campaign worktree, and re-assert exit criterion 10.
2. **Then** proceed to M1/M2 authoring, already in progress under concurrent tasks:
   `.github/workflows/` + `docs/ci.md` (WS1) and `scripts/ci/emit_receipt.py` + `docs/environment.md`
   (WS2).
3. **Decisions queued before M4**, none of which are authorized by this document: the P8 read-only
   data route; the P7 `openpyxl` and P9 `pywt` declarations; the P5 `C-CDF-003` adjudication; and
   the P4 FK-MAD launcher disposition.

**Not authorized by M0 exit:** any campaign submission, any full matrix, any HPO wave, any claim
promotion, and any `git worktree prune`.

---

## 🔗 Sources

- Campaign plan: `.omo/plans/rrv1-post-pr8-rerun-validation-20260813.md` — grounding facts F1–F10 (`:9-19`), stated assumptions A-1…A-7 (`:21-28`), issue I-15 (`:195`), M0 row (`:496`), step 4 (`:515`).
- Discovery fragments: `docs/rrv1_discovery/m0-import-matrix.md`, `docs/rrv1_discovery/d4-d5-registries-and-wells.md`, `docs/rrv1_discovery/d3-d7-d8-audit-fkmad-cdf.md`, `docs/rrv1_discovery/m2-dependency-impact-table.md`.
- Worktree audit: `docs/rrv1_worktrees.md` (I-16).
- Baseline ledger: `tests/baselines/inherited_failures.md`, `tests/baselines/inherited_failures.txt`.
- Campaign notepad: `.omo/notepads/rrv1-post-pr8-rerun-validation-20260813/{learnings,problems,decisions,issues}.md`.
- Merged validity guard: `reports/verified_theory_implementation_errors.md`.
