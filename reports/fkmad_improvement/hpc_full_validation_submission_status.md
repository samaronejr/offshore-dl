# FK-MAD improvement HPC full-validation submission status

- Campaign: `fkmad-improvement-20260608T145000Z`
- Remote: `LPS_loginServer:/home/samarone.lima/offshore-dl`
- Smoke retry jobs: `31545` baseline and `31546` robust completed Slurm `0:0`.
- Smoke artifacts: produced JSONs but final evaluation was disabled, so they are not acceptable for performance claims.
- Full-validation baseline job: `31554`
- Full-validation robust-profile job: `31555`
- Submitted with: `N_TRIALS=30`, `TRIAL_FOLDS=5`, `FINAL_EVAL=1`, `FORCE=1`
- Current state at last check: queued/pending on `gpu`.

## Monitor

```bash
ssh LPS_loginServer 'squeue -j 31554,31555'
ssh LPS_loginServer 'cd /home/samarone.lima/offshore-dl && ls -ltr logs/hpo_3w_fkmad-improvement-20260608T145000Z_31554_0.* logs/hpo_3w_fkmad-improvement-20260608T145000Z_31555_0.* 2>/dev/null'
```

## Validate only after jobs complete

```bash
ssh LPS_loginServer 'cd /home/samarone.lima/offshore-dl && scripts/singularity_run.sh python scripts/validate_hpo_3w_results.py --campaign-id fkmad-improvement-20260608T145000Z --output-dir /app/results/hpo --models fkmad --write-summary'
ssh LPS_loginServer 'cd /home/samarone.lima/offshore-dl && scripts/singularity_run.sh python scripts/validate_hpo_3w_results.py --campaign-id fkmad-improvement-20260608T145000Z --output-dir /app/results/hpo --models fkmad --preprocessing-profile robust_clip_scale --write-summary'
```

No result claim is allowed until those validators pass.
