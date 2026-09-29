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

## Node-local parallel batches (new campaign only)

Owner decision, 2026-09-25: the successor science campaign has **15 attempted
trials/model**, three folds, 50 epochs, unchanged search spaces. The historical
campaign above and its 30-trial contract are not modified. Prepare a new root
with `prepare_batch_campaign.py --n-trials-target 15`; it writes explicit
`batch.n_trials_target` and the matching reader-compatible `science.n_trials`.
Neither the coordinator nor batch sizing hardcodes the target. Finalization and
oracle/closure use that target. The existing five-attempt allowance is retained:
evaluated/distinct floors are `max(1, target - 5)` (10 for 15, 25 for legacy 30),
with at least one COMPLETE trial. Qualification is never a science claim.

The per-job GPU cap is `batch.max_gpus_per_job` (1-3, default 3 when absent). On
lncc-h100_shared the partition QoS sh_h100 limits a job to 2 GPUs per node
(3-GPU jobs pend forever with QOSMaxGRESPerNode), so campaigns there use 2:
DeepONet/TCN/PatchTST run 2/2/2 on six GPUs. Each singleton-array job requests one node and 1-3 GPUs, one wave only, 8 CPUs
and 40G per worker, 20 hours. The driver prioritizes the most remaining work:
initial DeepONet/TCN/PatchTST allocation is 3/3/2, with the third GPU rotating
at safe batch boundaries. It counts **all** the user's pending/running GPU
requests, across campaigns/QoS, against eight; the submitter rechecks under its
existing lock. Capacity uses allocated and per-job/per-node/per-task TRES, including
`--gpus` requests that show GRES=N/A, without double-counting typed GPU subcounts. Forty-five trial slots therefore need at least six waves, not
five. Cell 00 still produces a documented NO_TRIAL_FITS refusal through the
legacy runner. At the target, the existing single-GPU finalize runs as before.
Do not run an older controller/submitter alongside this opt-in mode.

Live SQLite exists only on a verified ext4/xfs/tmpfs/btrfs node-local directory
under SLURM_TMPDIR or /tmp, with >=10 GB free; no network/unknown-FS fallback.
All worker/storage/snapshot connections use a 60-second SQLite timeout. Workers
use distinct Slurm steps (`srun --exact --gpus=1 --gpu-bind=single:1`), explicitly
pass the step's CUDA visibility through Singularity cleanenv, assert one H100,
and record its UUID. The coordinator waits for all parameter-stamped admissions,
backs up using SQLite's backup API, and only then releases training. It publishes
every five minutes, immediately after the wave, and at settlement/end. Periodic
and intermediate snapshot errors are logged and retried; admission and final
publication remain mandatory. A separate 1,800-second batch-tail reserve covers
container starts, the post-pass and publication, in addition to overhead and the
1,020-second signal margin. The planner exposes an absolute training deadline;
workers exceeding it are reaped before settlement and final publication.

Numbered immutable generations live beside each canonical DB in `*.generations/`;
`*.generations.json` is the restore commit point. A closed integrity-checked
snapshot is copied to the destination filesystem, fsynced/hashed, then atomically
replaced; the canonical DB is only a compatibility mirror during trial batches.
A crash between canonical and manifest replacement can leave that mirror ahead:
restore uses the manifest, never the mirror. Its study count must equal the
planner's start count before init or any worker can launch; mismatch is
STUDY_STATE_LOST, not a new wave. Historical generations remain intact.
After workers settle, one zero-trial resume pass writes the whole-study artifact,
then the final generation is committed, then `fhpo-batch-receipt-v2` is written
last. Per-worker numbers/seeds/params/UUIDs/invocations/exit codes and the generation
hash are validated against that immutable DB. Legacy finalize receipts remain v1.
The collector `task-r36-s1-collect.py` accepts `FHPO_COLLECT_ROOT` and uses a batch
receipt's generation, not a newer monitoring snapshot. Accounting multiplies
allocation elapsed seconds by AllocTRES GPU count.

USR1/TERM handling covers the wave, settle and post-pass. On interruption or
failure, all child processes are reaped, only this allocation's new trial-number
range is marked FAIL, and a final snapshot precedes the v1 failure receipt.
Attempts are never refunded. The next authorized retry can therefore initialize
without stale RUNNING/WAITING rows. Receipt-validation failures produce explicit
`batch_receipt_invalid:*` receipts; a rejected receipt stops only its model, not
sibling admissions. Science receipts retain `worker_exit_warnings`, also printed
by the driver. Hard node loss or a failed mandatory recovery publication still
requires manual fenced recovery; no successor steals another allocation's rows.
No automatic migration/reuse of old studies or re-staging policy change is provided.

The host coordinator runs on Python 3.9; its stop event is created inside the
running loop and USR1/TERM use `loop.add_signal_handler` (including its wakeup fd).
External signals therefore wake admission, training and post-pass waits promptly.
Recovered completion times use Optuna's naive local-time convention. Teardown
sends TERM to `srun`, whose Slurm 24.05.3 implementation requests SIGKILL for the
remote step. After the grace interval it resends TERM and still awaits `srun`;
it never substitutes killing the client for terminating the actual step.
The verified upstream signal/RPC source is retained in the task evidence.

Runtime boundary: host preparation, submitter, driver, coordinator, receipt and
batch oracle are stdlib-only Python 3.9. Init/settle, GPU/source gates and the
producer run inside the Python 3.11 SIF. The full scientific claim parser uses
the project's Python >=3.11 environment (local analysis or SIF), not host 3.9.
The stdlib host batch tests are runnable independently of protected global test
plugins and the training package:

```sh
uv venv --python 3.9 /tmp/fhpo-batch-py39
uv pip install --python /tmp/fhpo-batch-py39/bin/python 'pytest>=8,<9'
/tmp/fhpo-batch-py39/bin/python -m pytest --noconftest \
  tests/test_fhpo_batch.py tests/test_fhpo_batch_host.py tests/test_fhpo_amendment.py
```

### Qualification and launch

These are operator commands, **not executed by the implementation task**. A new
authorized compute bundle is required: `FHPO_COMPUTE_SOURCE_JSON` must point to
its `{commit,tree,bundle_ref,bundle_sha256,bundle_local_path}` object. No commit or
bundle is created by the preparer. Stage the actual bundle/data/SIF as usual;
source/data/config gates are unchanged. Never repoint the old science root.

On the login node, with the updated launcher available as `$LAUNCH`:

```sh
: "${FHPO_COMPUTE_SOURCE_JSON:?authorized successor source JSON required}"
BASE=/scratch/hubdigital_coppe/samarone.lima
QROOT=$BASE/fhpo-qualify-20260925T060000Z
ROOT=$BASE/fhpo-20260925T060100Z
python3 "$LAUNCH/prepare_batch_campaign.py" --compute-source "$FHPO_COMPUTE_SOURCE_JSON" \
  --root "$QROOT" --campaign-id fhpo-20260925T060000Z --n-trials-target 3 --qualify --max-gpus-per-job 2
bash "$QROOT/bin/stage_campaign_root.sh" "$QROOT"
# Install the authorized GO-stage-1.json for this qualification root before submission.
bash "$QROOT/bin/submit_hpo_cells.sh" "$QROOT" s1 --batch-mode --qualify \
  --array 1 --batch-gpus 2 --chunk 1 --dry-run
bash "$QROOT/bin/submit_hpo_cells.sh" "$QROOT" s1 --batch-mode --qualify \
  --array 1 --batch-gpus 2 --chunk 1
# After the allocation is terminal:
python3 "$QROOT/bin/fhpo_tools.py" validate-batch --evid "$QROOT" \
  --receipt "$QROOT/receipts/cell-01.chunk-01.attempt-1.json"

python3 "$LAUNCH/prepare_batch_campaign.py" --compute-source "$FHPO_COMPUTE_SOURCE_JSON" \
  --root "$ROOT" --campaign-id fhpo-20260925T060100Z --n-trials-target 15 --max-gpus-per-job 2
bash "$ROOT/bin/stage_campaign_root.sh" "$ROOT"
# Install the separately authorized science GO-stage-1.json before submission.
python3 "$ROOT/bin/advance_campaign.py" --evid "$ROOT" --stage s1 --batch-mode --dry-run
python3 "$ROOT/bin/advance_campaign.py" --evid "$ROOT" --stage s1 --batch-mode
```

Repeat the last real driver command per admission tick; it submits at most once
and waits at capacity or while a study has an owner. Initial cell 00 refusal
settlement and scheduling delay may require additional ticks. No timer is
installed. Qualification uses the real models/data/search spaces, **one epoch,
two folds**, separate worker directories and fresh throwaway storage. Expect
roughly 15-30 minutes plus staging/queue time, not a guaranteed deadline. Run the
same qualification on cells 2/3 if desired, never exceeding the live admission
cap. No qualification result may be promoted into the science root.

### Post-staging amendments (`amend_campaign.py`)

A staged root with trials is never re-staged. Operator decisions made after
staging are appended to `$R/amendments/` as immutable, exclusively created,
numbered files (`0001-bin.json`, `0002-walltime.json`, ...). Each records UTC,
reason, the sha256 of `campaign.json`, of `staging-receipt.json` and of the
previous amendment file. The submitter, driver and tool re-validate the whole
chain on every use; an edited, removed, reordered or stray amendment file, or a
changed `campaign.json`, fails closed (submitter exit 76, driver exit 2).
Each submission intent records `walltime`, `walltime_amendment` and
`amendment_head` (sequence + sha256 of the newest amendment) for audit.
A root without `amendments/` behaves exactly as before.

- `walltime`: above the staged time, at most `48:00:00`, for **new submissions
  only**; lowering an earlier amendment is allowed. Check the association
  limit first: `hubdigital_coppe` has `MaxWall=1-00:00:00` on
  `lncc-h100_shared` (`sacctmgr -n -P show assoc user=$USER format=Partition,MaxWall`);
  a longer job pends forever with `AssocMaxWallDurationPerJobLimit`. If a queued
  job's limit is lowered with `scontrol update TimeLimit=`, the planner caps
  its recorded `--time` by the job's actual Slurm limit (`squeue -o %l`).
  The submitter uses the latest walltime amendment of the stage for
  `sbatch --time` and its chunk ceiling; the driver uses it for the ceiling and
  `refusal_is_deterministic`. A submitted job keeps its own limit: the cell
  planner reads the `--time` of *its own* intent
  (`submissions/$SLURM_JOB_NAME.intent.json`), never an amendment, and records
  `walltime_s`/`walltime_source` in `plan.json` and the receipt; the batch
  coordinator's training deadline comes from that plan. Declared
  `scope.expected_refusals` cells (cell 00) are not covered by the amendment,
  so their documented NO_TRIAL_FITS refusal stays a refusal. No queue check is
  needed: running/pending jobs already carry their limit. It requires a bin
  that verifiably contains `amend_campaign.py` (`BIN_AMENDMENT_REQUIRED`).
- `bin`: installs every `*.py`/`*.sh` of an uploaded launcher directory into
  `$R/bin` (each file written to a new inode, verified, then atomically
  renamed; running jobs keep reading their already open script). The previous
  files are kept in `$R/bin.prev-N/`, both hash maps are recorded, and
  `checkout/`, `sif/`, `data/`, `optuna/` and `receipts/` are never touched.
  The current bin must match the accepted hashes exactly, files cannot be
  dropped, and the new launcher must include `amend_campaign.py`. If
  `hpo_batch.py`/`hpo_batch_worker.*` change (files a running allocation opens
  by path at its post-pass/receipt), it refuses while any job of this campaign
  is in `squeue` (`CAMPAIGN_JOBS_ACTIVE`). Submitters accept launcher hashes
  from the latest bin amendment, else the staging receipt, always checked
  against the actual files. If a bin run is interrupted before its amendment
  file appears, submissions fail closed; rerun the same command to resume.

Both subcommands take `$R/.submit.lock` (refused while a submission runs) and
exit 65 with nothing amended when refused.

#### Live campaign fhpo-20260925T071101Z: 30 h walltime for s1

Owner-default decision, 2026-09-28: DeepONet (batch_size 16) needs 14-20+ h per
trial and 4 of 20 trials ran past the ~19.2 h training deadline, so every
subsequent s1 submission requests `30:00:00` (lncc-h100_shared MaxTime and the
QoS MaxWall are unlimited). Folds, epochs, search spaces, the 15-trial target
and cell 00's refusal do not change; the three allocations already running keep
20:00:00.

Upload the launcher of the commit that contains `amend_campaign.py` (a clean
`git archive`, never the working tree), then on the login node amend `bin`
first, walltime second, and check with a driver dry run before the next tick:

```sh
# workstation
COMMIT=$(git rev-parse HEAD)   # the commit containing amend_campaign.py
BASE=/scratch/hubdigital_coppe/samarone.lima
git archive "$COMMIT" scripts/forecasting_hpo_sd2_launch | \
  ssh sdumont "mkdir $BASE/fhpo-launch-$COMMIT && tar -x -C $BASE/fhpo-launch-$COMMIT --strip-components=2"

# login node (set COMMIT to the same 40-hex value)
R=/scratch/hubdigital_coppe/samarone.lima/fhpo-20260925T071101Z
LAUNCH=/scratch/hubdigital_coppe/samarone.lima/fhpo-launch-$COMMIT
python3 "$LAUNCH/amend_campaign.py" bin --root "$R" --from "$LAUNCH" --commit "$COMMIT" \
  --reason "install amendment-aware launcher for the s1 walltime amendment"
python3 "$R/bin/amend_campaign.py" walltime --root "$R" --stage s1 --time 30:00:00 \
  --reason "owner default 2026-09-28: DeepONet bs16 needs 14-20+ h/trial; 4/20 trials hit the 19.2 h deadline"
ls -l "$R/amendments" "$R/bin.prev-1"
(cd "$R/bin" && python3 -c 'import json, amend_campaign as a; r="'"$R"'"
c = json.load(open(r + "/campaign.json")); chain, head = a.load_chain(r)
print(head, [a.effective_walltime(c, chain, "s1", [i]) for i in range(4)])')
python3 "$R/bin/advance_campaign.py" --evid "$R" --stage s1 --batch-mode --dry-run
```

The resolver line must show `('20:00:00', None)` for cell 0 and
`('30:00:00', 2)` for cells 1-3. While all three models still run, the driver
dry run answers WAIT (proving the chain loads) and keeps
`cell=00 STOP:REFUSAL_DETERMINISTIC:NO_TRIAL_FITS`; once a model is ready, its
dry run's `advance/s1.latest.json` `submitter.stdout` shows `--time=30:00:00`.
Then continue the usual `advance_campaign.py ... --batch-mode` ticks. The bin amendment may run while
the current allocations run because this launcher leaves `hpo_batch.py` and
`hpo_batch_worker.*` unchanged; a later launcher that changes them is refused
until no job of the campaign is queued.
