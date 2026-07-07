# FK-MAD A0 confirmatory smoke submission status

- Campaign: `fkmad-a0-confirm-smoke-20260611T011305Z`
- Job id: `31687`
- Seed: `42`
- Initial state: `PENDING` (`Priority`)
- Source result: `results/hpo/3w/fkmad-improvement-20260608T145000Z/fkmad.json`

## Monitor

```bash
sacct -j 31687 --format=JobID,JobName%28,State,ExitCode,Elapsed,Start,End -P
```

## Validate after completion

```bash
PYTHONPATH=src python scripts/validate_fkmad_confirmatory_results.py --campaign-id fkmad-a0-confirm-smoke-20260611T011305Z --output-dir results/hpo --source-result results/hpo/3w/fkmad-improvement-20260608T145000Z/fkmad.json --seeds 42 --write-report --allow-unstable
```
