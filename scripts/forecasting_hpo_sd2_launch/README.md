# Forecasting HPO campaign identities

`campaign.json` is the input authority; `manifest.json` is generated, not edited.
All relative local paths in the campaign are relative to the repository root.
The source bundle, seven configs, and thirteen data files are pinned independently
of the reference screening campaign. Dataset fingerprints hash the sorted list
of `{path, sha256}` entries using canonical JSON (sorted keys, compact separators).

Regenerate and record the manifest digest:

```sh
python scripts/forecasting_hpo_sd2_launch/generate_manifest.py --update-campaign
```

Use `--output /tmp/manifest.json` without `--update-campaign` for a read-only
campaign check. No source, data, or model config is written by the generator.

The re-fly campaign is bound to `fhpo-20260917T201045Z` and the v2 compute
bundle. Its scratch root is distinct from the sealed Tier-B campaign and the
two prior fhpo roots; never reuse or write into those roots or evidence. The
generator never mints an ID. Staging must reject an unbound campaign.

Scope (campaign.json `scope` block): volve-only science. Stage s0 pre-flights
cells 1-3 (volve deeponet/tcn/patchtst); stage s1 runs science on cells 0-3.
Cell 0 (volve/lstm) stays in the s1 array so its measured-cost refusal
(NO_TRIAL_FITS on a right-censored lower bound) is a documented receipt, not
an omission; it is not preflighted and is a declared `expected_refusals`
cell for the stage-1 budget projection. Cells 4-7 (ganymede) are excluded as
infeasible at this allocation (D8: no intra-trial checkpointing); their
manifest `stage` is "excluded", so the cell runner refuses them with
CELL_STAGE_MISMATCH even if an array ever named them.

Each `compute_command` is the literal first-chunk contract with K=1, a valid
positive exemplar rather than a promise that all chunks run one trial. The
launcher selects K from measured cost and remaining walltime. The science target
is always 30 attempted trials, where attempted means `n_trials_total` (all five
Optuna states). The measured cost is null until todo 22; the 20 GPU-hour retry
reserve covers one full-walltime expensive-cell chunk retry.

Both stages request `20:00:00`, below the effective 24-hour cap and justified
by `budget.measured_cost` (see `walltime_justification`): one measured volve
trial (50925.551-57148.558 s) fits per chunk, a second never does, and the
dedicated finalize chunk (need 53866.8-64001.9 s) fits inside the 70980 s
usable bound. Measured pace does not imply two s0 trials and final evaluation
fit one chunk; preserve `chunk_exhausted`/resume/finalize and
walltime-failure distinctions. The initial s0 argv is two trials with
`--final-eval` in the preflight namespace; manifest `compute_command` remains
the science first-chunk exemplar described above.

The 170 GPU-hour budget remains reportable, with `halt_on_exceed=false` and an
explicit user authorization recorded in `campaign.json`. `fhpo_tools.py go`
consumes that flag: a projection above the gate emits `GO` with reason
`BUDGET_OVERRUN_AUTHORIZED` and a recorded overrun statement (projected hours,
gate, authorization) instead of `NO_GO/BUDGET_EXCEEDED`. With the flag true or
absent, the gate still halts. `stage_campaign_root.sh` resolves the commit,
tree, bundle hash, and ref from `campaign.json`'s `compute_source`; it carries
no hardcoded pin. See `.omo/evidence/forecasting-hpo-refly/task-r4-campaign.md`
for inventory, arithmetic, and offline dry-runs.

`${ROOT}` denotes the campaign scratch root and `${RESULT_ROOT}` the selected
chunk output directory. `CC` and `A` are chunk/attempt template slots. Chunk
artifacts include the producer's dataset/campaign/profile/track suffix; canonical
artifacts are the collector's final copies, not direct producer output paths.
Pre-flight databases, receipts, and backups occupy separate namespaces from
science runs. No well-mode CLI override is introduced.

## Independent model advancement (opt-in)

The grouped default remains unchanged. On a staged root, enable independent
advancement with the driver (one ready cell per tick, retries first):

```sh
python advance_campaign.py --evid "$ROOT" --stage s1 --cell-mode --dry-run
python advance_campaign.py --evid "$ROOT" --stage s1 --cell-mode
```

A finished model can advance while another model's previous chunk runs. A tick
submits at most once, so repeat the tick to admit other ready models. Direct
submission requires `submit_hpo_cells.sh "$ROOT" s1 --cell-mode --array 1 --chunk 4`;
cell mode rejects multi-cell selections. The new job name is
`<campaign>-s1-chunk-04-cell-01`, or
`<campaign>-s1-chunk-04-attempt-2-cell-01` for a retry. It is still a Slurm array
(`--array=1%1`), preserving array task IDs and the unchanged cell runner.

Safety and transition contract:

- Legacy grouped names and intents reserve their entire stage/chunk/attempt,
  even for indices excluded by an old subset. Cell-scoped identities reserve
  only their cell; different cells may use the same new chunk.
- Before a cell submission, the submitter holds the existing root lock and
  inventories both intent files and JSONL. Every previous writer of that study
  must have a receipt AND terminal task accounting, with no queue entry.
  Missing/unresolved intents, unknown jobs, ambiguous responses, and failed
  scheduler queries fail closed. Queries name only this user's own stage jobs;
  other campaigns are visible only through existing aggregate capacity checks.
- A real cell submission first durably writes
  `submissions/.s1.cell-mode.json` (or `.s0.cell-mode.json`). Updated grouped
  submitters/drivers refuse after this one-way transition. Do not delete the
  latch or intents. Dry runs create neither a latch nor a scheduler job, but
  still query capacity and journal dry-run intents.
- Disable old grouped controllers before enabling cell mode: an old copy of
  the submitter cannot enforce the new latch. Already-running grouped tasks
  may finish normally. Deploy only `advance_campaign.py` and
  `submit_hpo_cells.sh`; retain the driver's sibling **staged** `fhpo_tools.py`
  and its hash check, and leave `slurm_hpo_cell.sh` unchanged.

Collection and monitoring must consume every `submitted` row in
`submissions.jsonl`, keyed by the full `job_name`/`job_id`, never just chunk and
attempt. Match both legacy names and the new `-cell-NN` suffix, including retry
names. Receipts, study DBs, backups, result paths, and log templates are unchanged;
logs already derive their prefix from the actual Slurm job name.

Existing `fhpo_tools.py accounting` remains compatible without deployment:
collect **all** jobs for a `(stage, chunk, attempt)` into the same
`accounting/s1-chunk-04-attempt-1.sacct.txt`, then run `accounting --stage s1
--chunk 4 --attempt 1`. Merge/refresh that source as staggered cells finish; do
not overwrite it with the last cell alone, and do not keep additional per-cell
accounting JSON copies (closure sums every JSON). Each index occurs at most once
for an identity, so the existing duplicate-index check remains valid. Final
artifact collection/validation still selects each cell's own final receipt.
The 30 attempted trials (`attempted := n_trials_total`), three folds, 50 epochs,
search space, compute source, gates, and capacity limits do not change.

Local manifest tests: `python -m pytest tests/test_fhpo_manifest.py -q`.
Validate all identities and invocation contracts with the independent todo-9
checker without the unbound-campaign opt-in:

```sh
python scripts/forecasting_hpo_sd2_launch/campaign_check.py \
  --campaign scripts/forecasting_hpo_sd2_launch/campaign.json
```
