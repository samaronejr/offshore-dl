# Submission-only array overrides

The submitter accepts `<ROOT> <s0|s1> [--array SPEC] [--chunk N] [--dry-run]`.
Without `--array`, it retains the campaign's full stage array and concurrency limit.
With `--array`, indices must be a nonempty, duplicate-free subset of that stage.
Lists, inclusive ranges, and combinations such as `1-2,3` are accepted; embedded
concurrency limits and range steps are rejected. The submitted concurrency is the
smaller of the stage limit and selected index count. Capacity checks and intent
records use that same selection. Campaign and model configuration files are not
modified.

For the pre-flight resume check (an already staged ROOT with its GO gate):

```sh
scripts/forecasting_hpo_sd2_launch/submit_hpo_cells.sh "$ROOT" s0 --array 1,3 --chunk 2 --dry-run
scripts/forecasting_hpo_sd2_launch/submit_hpo_cells.sh "$ROOT" s0 --array 1,3 --chunk 3 --dry-run
scripts/forecasting_hpo_sd2_launch/submit_hpo_cells.sh "$ROOT" s0 --array 1-3 --dry-run
```

The first two commands emit `--array=1,3%2` with the respective `FHPO_CHUNK`;
the third emits `--array=1-3%3`. Dry runs still validate staging, inventory,
gates, and live scheduler capacity, and write intent records; they never
invoke sbatch.

The read-only campaign checker validates overrides with an explicit stage:

```sh
python scripts/forecasting_hpo_sd2_launch/campaign_check.py \
  --campaign scripts/forecasting_hpo_sd2_launch/campaign.json --stage s0 --array 1,3
```

`--array` requires `--stage`. All full-campaign checks still run; an override does
not relax campaign coverage, artifact identity, or resource policy. A duplicate,
malformed, or out-of-stage selection fails before submission-side effects.
Existing stage/chunk replay protection remains unchanged: a different subset
does not permit reusing a live intent's stage/chunk identity.

Offline regressions: `python -m pytest tests/test_fhpo_array_override.py -q`.
Trial accounting is unchanged: attempted means `n_trials_total`.
