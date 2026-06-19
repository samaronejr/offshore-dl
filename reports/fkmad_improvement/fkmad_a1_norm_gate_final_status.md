# FK-MAD A1 normalization-gate final status

- Decision: `reject_after_smoke`
- Smoke rejection reason: missing hpo.best_params.input_norm_mode
- Smoke result SHA256: `6f583aa7d146d5dd0c0502f627369359410210a6f979d0e3d1a00364a4f6c530`
- F1-macro: `0.957994623083556`
- Accuracy: `0.9636757798386125`
- AUC-PR: `0.9524691776248948`
- Weighted-F1: `0.9638208656430058`
- Smoke job: `6546` / `6546_0`

## Claim boundary
This report freezes only the A1 normalization-gate campaign decision. No model-improvement claim is made, no README/dissertation update is authorized, and no full HPO or dual-branch confirmation campaign was submitted.

## Smoke evidence paths
- `.omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-adversarial-verify.json`
- `.omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-remote-validation-happy.txt`
- `.omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-remote-validation-failure.txt`
- `.omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-remote-result-inspection.txt`
- `.omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-verify-result-inspection.txt`
- `.omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-verify-no-full-hpo.txt`
- `logs/fkmad-a1-norm-gate-smoke-20260619_A0_current_baseline_fkmad.txt`

## Normal↔Hydrate diagnostics
```json
{
  "bidirectional_errors": 400,
  "hydrate_as_normal": 4,
  "hydrate_label": 8,
  "hydrate_support": 3731,
  "hydrate_to_normal_rate": 0.0010720986330742428,
  "normal_as_hydrate": 396,
  "normal_label": 0,
  "normal_support": 6559,
  "normal_to_hydrate_rate": 0.060375057173349594
}
```

## CV aggregate
```json
{
  "accuracy_invalid_count": 0,
  "accuracy_mean": 0.9620930852900035,
  "accuracy_std": 0.011479061881010628,
  "accuracy_valid_count": 5,
  "auc_pr_invalid_count": 0,
  "auc_pr_mean": 0.9649840686569403,
  "auc_pr_std": 0.014244191416989018,
  "auc_pr_valid_count": 5,
  "edr_invalid_count": 0,
  "edr_mean": 0.9931322309204772,
  "edr_std": 0.0044441260347777446,
  "edr_valid_count": 5,
  "f1_macro_invalid_count": 0,
  "f1_macro_mean": 0.946577007167777,
  "f1_macro_std": 0.01253966625945434,
  "f1_macro_valid_count": 5,
  "f1_weighted_invalid_count": 0,
  "f1_weighted_mean": 0.9620196940675323,
  "f1_weighted_std": 0.011459957433738966,
  "f1_weighted_valid_count": 5
}
```

## Split metadata
```json
{
  "n_cv_folds": 5,
  "n_test": 41515,
  "n_train": 167458,
  "n_trial_folds": 2
}
```

## Future work
Non-actionable research context remains in reports/fkmad_improvement/fkmad_aggressive_research.md.
