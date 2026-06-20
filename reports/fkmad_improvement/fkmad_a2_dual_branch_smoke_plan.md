# fkmad-a2-dual-branch-smoke-campaign-20260620 - Work Plan

## TL;DR

**Decision:** Do not launch A1 full HPO. A1 is frozen as `reject_after_smoke` because the repaired smoke result underperformed the A0 confirmatory mean and A0 AUC-PR.

**Next concrete campaign:** A2 dual-branch FK-MAD for 3W classification only. Test whether FK-MAD can internalize complementary signal by processing the original raw 3W window and a split-fitted preprocessed/classification-profile branch in parallel, then fusing them before the existing Mamba/sharpening/head stack.

**Stop rule:** Full HPO is forbidden until A2 passes a local implementation gate and one HPC smoke gate. No README/dissertation claim is authorized by this plan.

## Evidence baseline

| Item | Value / path |
|---|---|
| Branch | `fkmad-improvement` |
| A1 freeze commit | `a97be5d` |
| A1 final decision | `reports/fkmad_improvement/fkmad_a1_norm_gate_metadata_repair_smoke_status.json`: `reject_after_smoke` |
| A1 smoke macro-F1 | `0.957994623083556` |
| A1 smoke AUC-PR | `0.9524691776248948` |
| A0 confirmatory mean macro-F1 | `0.9595834640566182` |
| A0 confirmatory std macro-F1 | `0.0008903086300956167` |
| A2 promotion macro-F1 floor | `0.9613640813168094` (`A0 mean + 2*A0 std`) |
| A0 confirmatory mean AUC-PR | `0.9543307710305725` |
| A0 Normal↔Hydrate mean | `415.2` |

## Scope constraints

- Classification-only FK-MAD on 3W; no forecasting fork, no anomaly fork, no split protocol change.
- Keep macro-F1 as primary selection metric and use the existing stratified-group holdout/CV protocol.
- Do not reuse A1 campaign ids, A1 result directories, or A1 promotion reports.
- Do not update README/dissertation claims from A2 smoke evidence.
- Use CE as default loss unless a separate later campaign explicitly tests another loss.
- Treat `.omo`, `logs`, `results`, and `mlruns` as runtime/provenance surfaces, not source policy.

## Campaign ids

| Stage | Campaign id |
|---|---|
| Local preflight artifact | `fkmad-a2-dual-branch-preflight-20260620` |
| HPC smoke | `fkmad-a2-dual-branch-smoke-20260620` |
| Full HPO, only if smoke passes | `fkmad-a2-dual-branch-full-20260620` |
| Five-seed confirmation, only if full HPO qualifies | `fkmad-a2-dual-branch-confirm-20260620` |

## Candidate design

### Data contract

- Keep `Dataset.__getitem__()` unchanged.
- Implement the dual branch inside the existing classification preprocessing/profile path so CV train/validation/test boundaries remain controlled by `ExperimentRunner` and `NormalizedSubset`.
- Add an A2 classification profile that returns a concatenated tensor: `[raw_window_channels, split_fitted_profile_channels]`.
- Record `raw_n_vars`, `profile_n_vars`, and `profile_name` in model/campaign metadata so the model can split the tensor deterministically.
- Fit any profile statistics on training fold indices only. Validation/test branches must only call transform/apply.

### Model contract

- Extend `FKMADModel` with an explicit `branch_mode` defaulting to `single`.
- Add `branch_mode="raw_plus_preprocessed"` only for A2.
- In A2 mode, split input on the channel axis using `raw_n_vars`; process raw/profile tensors through separate Fourier-KAN projections; fuse projected tensors with a small bounded scalar or linear fusion; then reuse the existing post-projection normalization, Mamba stack, gated sharpening, attention pooling, and classification head.
- Preserve default/A0/A1 behavior when `branch_mode` is omitted or `single`.
- Reject invalid `branch_mode` and missing `raw_n_vars` early in model construction.

### HPO contract

- Add A2 search space only after local unit tests pass.
- Start smoke with a narrow fixed candidate: `branch_mode=raw_plus_preprocessed`, CE loss, current best stable FK-MAD hyperparameters, and one split-fitted profile.
- Full HPO may search fusion scalar/regularization and a small set of stable architecture knobs, but only after smoke passes.
- All A2 result JSONs must preserve `hpo.best_params.branch_mode`, `best_kwargs.branch_mode`, `raw_n_vars`, `profile_n_vars`, and profile metadata.

## Implementation slices

1. **A2 metadata and report contract**
   - Add A2 status/report generator under `src/offshore_dl/analysis/` or extend the current FK-MAD decision surface without weakening A1.
   - Add tests proving A2 never reads A1 as promotable and records `branch_mode` metadata.

2. **Split-safe dual-branch preprocessing profile**
   - Add profile code in `src/offshore_dl/data/classification_transforms.py` / `classification_window_ops.py`.
   - Add tests that fit uses only train indices and transformed shape is `[L, raw_n_vars + profile_n_vars]`.

3. **FK-MAD dual-branch forward path**
   - Add `branch_mode`, `raw_n_vars`, and dual projection/fusion to `src/offshore_dl/models/fkmad.py`.
   - Add synthetic CPU/CUDA-safe shape tests; use existing CUDA skip style if `mamba_ssm` requires GPU for full forward.

4. **Runner/model-kwargs wiring**
   - Route A2 profile metadata from `ExperimentRunner` into model kwargs.
   - Ensure `run_experiment.py` campaign metadata captures profile/branch details.
   - Add regression tests for model kwargs and HPO best-param persistence.

5. **Local preflight**
   - Run focused pytest for FK-MAD, classification profiles, HPO/refinement/reporting, metrics affected by the branch.
   - Run `ruff check`, `compileall`, and validator/report CLI surfaces.
   - Produce a local preflight report under `reports/fkmad_improvement/` before HPC.

6. **HPC smoke only**
   - Submit fkmad-only smoke with `N_TRIALS=2`, `TRIAL_FOLDS=2`, `FINAL_EVAL=1`, `MAX_PARALLEL=1`, unique A2 smoke campaign id.
   - Validate with `scripts/validate_hpo_3w_results.py --require-best-param branch_mode --write-summary`.
   - Generate A2 smoke decision report.

7. **Full HPO only if smoke passes**
   - Launch full HPO only if smoke metrics satisfy the gate below.
   - Run five-seed confirmation only if full HPO qualifies.

## Smoke gate

A2 smoke may proceed to full HPO only if all hold:

- `test_f1_macro >= 0.9595834640566182` (beats A0 confirmatory mean).
- `test_auc_pr >= 0.9543307710305725`.
- Normal↔Hydrate mean/error count is not worse than `415.2` when available; otherwise report as unknown and block full HPO until diagnostics are generated.
- `hpo.best_params.branch_mode == raw_plus_preprocessed` or the equivalent fixed-candidate metadata is present.
- `best_kwargs.branch_mode == raw_plus_preprocessed`.
- CV aggregate is present and `f1_macro_std <= 0.02`.
- Validator and A2 decision report both pass.

## Full-HPO qualification gate

Full HPO may proceed to five-seed confirmation only if:

- Held-out macro-F1 is at least `0.9613640813168094`, or the A2 report explicitly marks the candidate as research-only and blocks promotion.
- AUC-PR is at least `0.9543307710305725`.
- Normal↔Hydrate mean is at most `415.2`, preferred target `<= 407`.
- No source JSON lacks `branch_mode`, profile metadata, split metadata, CV aggregate, final held-out metrics, or trial count.

## Confirmation gate

Promote only if five-seed confirmation satisfies:

- Mean macro-F1 `>= 0.9613640813168094`.
- At least 4/5 seeds above A0 confirmatory mean `0.9595834640566182`.
- No seed below A0 mean by more than `0.005`.
- Mean AUC-PR `>= 0.9543307710305725`.
- Normal↔Hydrate mean `<= 415.2`; preferred target `<= 407`.
- Existing promotion gate passes.

## HPC smoke command template

Do not run this until implementation and local preflight pass.

```bash
MANIFEST=/tmp/fkmad-a2-smoke-models.txt
printf 'fkmad\n' > "${MANIFEST}"
DRY_RUN=1 \
CAMPAIGN_ID=fkmad-a2-dual-branch-smoke-20260620 \
MANIFEST="${MANIFEST}" \
N_TRIALS=2 \
TRIAL_FOLDS=2 \
FINAL_EVAL=1 \
MAX_PARALLEL=1 \
PREPROCESSING_PROFILE=a2_dual_branch_raw_plus_preprocessed \
bash scripts/submit_hpo_3w_array.sh
```

After dry-run and remote sync, remove `DRY_RUN=1` only for the smoke, not full HPO.

## Non-goals

- No A1 full HPO launch.
- No README/dissertation metric update.
- No new external dependencies.
- No TS2Vec/TSTCC/SupCon work in this campaign.
- No forecasting/anomaly support in FK-MAD.
