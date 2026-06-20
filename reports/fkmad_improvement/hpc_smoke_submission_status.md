# FK-MAD improvement HPC smoke submission status

- Campaign: `fkmad-improvement-20260608T145000Z`
- Remote: `LPS_loginServer:/home/samarone.lima/offshore-dl`
- Submitted stage: smoke only
- Baseline smoke job: `31539`
- Robust profile smoke job: `31540`
- Scheduler state at submission check: both `PENDING` on `gpu`, reason `Priority`
- Scheduler estimated start: `2026-06-09T23:20:58` (from `scontrol show job`)
- Full validation jobs: not submitted yet; wait for smoke logs/results and validator status first.

## Monitor

```bash
ssh LPS_loginServer 'squeue -j 31539,31540'
ssh LPS_loginServer 'cd /home/samarone.lima/offshore-dl && ls -ltr logs/hpo_3w_fkmad-improvement-20260608T145000Z_*'
```

When jobs finish, validate before making any result claim:

```bash
ssh LPS_loginServer 'cd /home/samarone.lima/offshore-dl && python scripts/validate_hpo_3w_results.py --campaign-id fkmad-improvement-20260608T145000Z --output-dir results/hpo --models fkmad --write-summary'
ssh LPS_loginServer 'cd /home/samarone.lima/offshore-dl && python scripts/validate_hpo_3w_results.py --campaign-id fkmad-improvement-20260608T145000Z --output-dir results/hpo --models fkmad --preprocessing-profile robust_clip_scale --write-summary'
```
