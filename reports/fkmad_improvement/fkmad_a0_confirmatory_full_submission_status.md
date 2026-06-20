# FK-MAD A0 full confirmatory submission status

- Smoke campaign `fkmad-a0-confirm-smoke-20260611T011305Z`: `COMPLETED 0:0` and validated locally.
- Smoke seed `42` test macro-F1: `0.961647`.
- Full campaign: `fkmad-a0-confirm-20260611T050343Z`.
- Full job id: `31692`.
- Seeds: `41 42 73 104 137`.
- Max parallel: `2`.

## Monitor

```bash
sacct -j 31692 --format=JobID,JobName%28,State,ExitCode,Elapsed,Start,End -P
```

## Validate after completion

```bash
PYTHONPATH=src python scripts/validate_fkmad_confirmatory_results.py --campaign-id fkmad-a0-confirm-20260611T050343Z --output-dir results/hpo --source-result results/hpo/3w/fkmad-improvement-20260608T145000Z/fkmad.json --seeds 41 42 73 104 137 --write-report
```
