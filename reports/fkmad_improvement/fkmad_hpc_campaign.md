# FK-MAD A1 normalization-gate HPC campaign preflight

- Label: FK-MAD A1 normalization-gate
- Base campaign: `fkmad-a1-norm-gate-20260619`
- Smoke campaign: `fkmad-a1-norm-gate-smoke-20260619`
- Full campaign: `fkmad-a1-norm-gate-full-20260619`
- Confirm campaign: `fkmad-a1-norm-gate-confirm-20260619`
- Model: `fkmad`
- Profiles: `A0_current_baseline`
- A1 note: A1 normalization-gate campaign: HPO search, not preprocessing profile, controls input_norm_mode; the preprocessing profile remains A0_current_baseline.
- Remote submission: `not_performed`
- Reason: HPC submission is external/credential-gated; this story prepares dry-run commands and validators only.
- Acceptance: No JSON is accepted unless validate_hpo_3w_results.py passes with held-out f1_macro, cv_aggregate, split metadata, and A1 input_norm_mode metadata.

## Tasks

| Stage | Campaign | Profile | Trials | Folds | Final eval | Expected result |
|---|---|---|---:|---:|---|---|
| smoke | `fkmad-a1-norm-gate-smoke-20260619` | A0_current_baseline | 2 | 2 | yes | `results/hpo/3w/fkmad-a1-norm-gate-smoke-20260619/fkmad.json` |
| full_validation | `fkmad-a1-norm-gate-full-20260619` | A0_current_baseline | 30 | 5 | yes | `results/hpo/3w/fkmad-a1-norm-gate-full-20260619/fkmad.json` |

## Dry-run commands

- `DRY_RUN=1 CAMPAIGN_ID=fkmad-a1-norm-gate-smoke-20260619 N_TRIALS=2 TRIAL_FOLDS=2 FINAL_EVAL=1 MANIFEST=logs/fkmad-a1-norm-gate-smoke-20260619_A0_current_baseline_fkmad.txt bash scripts/submit_hpo_3w_array.sh`
- `DRY_RUN=1 CAMPAIGN_ID=fkmad-a1-norm-gate-full-20260619 N_TRIALS=30 TRIAL_FOLDS=5 FINAL_EVAL=1 MANIFEST=logs/fkmad-a1-norm-gate-full-20260619_A0_current_baseline_fkmad.txt bash scripts/submit_hpo_3w_array.sh`

## Validation commands

- `python scripts/validate_hpo_3w_results.py --campaign-id fkmad-a1-norm-gate-smoke-20260619 --output-dir results/hpo --models fkmad --require-best-param input_norm_mode --write-summary`
- `python scripts/validate_hpo_3w_results.py --campaign-id fkmad-a1-norm-gate-full-20260619 --output-dir results/hpo --models fkmad --require-best-param input_norm_mode --write-summary`
