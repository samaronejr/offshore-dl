# rrv1 campaign manifest authority

_Schema-v1 execution and validation authority for reproducible rerun campaigns_

---

## 🛡️ Authority model

An rrv1 campaign directory contains exactly three control files. They have different trust roles and must not be treated as interchangeable.

| File | Role | Mutation rule | Authoritative use |
| --- | --- | --- | --- |
| `manifest.json` | Campaign header and deterministic job plan | Create once; never edit | Defines every executable cell and its provenance contract |
| `events.jsonl` | State-transition ledger | Append complete canonical-JSON lines only | Defines the current state of each attempt |
| `state.json` | Materialized view | Replace atomically; safe to delete and rebuild | Operator convenience only; never evidence by itself |

`manifest.json` carries a SHA-256 `content_hash` over its canonical header and sorted job table. Loading fails closed if the content no longer matches that hash. `events.jsonl` uses one `O_APPEND` write and `fsync` per event. `state.json` is regenerated from the immutable plan plus the ledger and is published through a same-directory temporary file and `os.replace`.

The operational rules are:

1. A job may be submitted only when a planned row exists in the derived manifest state
2. A failed retry becomes a new row with `attempt+1` and a new `job_id`; the failed row remains immutable history
3. An artifact in `completed_unvalidated` is scientifically unusable
4. Only `CampaignManifest.validated_jobs()` exposes rows to aggregators
5. A validator verdict appends exactly one receipt-bearing event; reconcile never auto-promotes a result
6. Freeze succeeds only when every current attempt is terminal and prints every offender otherwise

## 🔄 State machine

```mermaid
stateDiagram-v2
    accTitle: rrv1 Campaign Job Lifecycle
    accDescr: Exact state machine for one campaign job attempt, including explicit validation and new-attempt retry paths from retryable terminal states

    [*] --> Planned: 📋 Manifest row created

    Planned --> Submitted: 🚀 Submission recorded
    Planned --> ExcludedByContract: 🛡️ Contract excludes cell
    Planned --> Cancelled: ❌ Cancel before submission

    Submitted --> Running: ⚙️ Execution starts
    Submitted --> Cancelled: ❌ Cancel queued job
    Submitted --> FailedEnvironment: ❌ Environment probe fails

    Running --> CompletedUnvalidated: 📦 Artifact written
    Running --> FailedEnvironment: ❌ Environment fails
    Running --> FailedExecution: ❌ Execution fails
    Running --> Cancelled: ❌ Cancel running job

    CompletedUnvalidated --> Validated: ✅ Validator accepts receipt
    CompletedUnvalidated --> Invalid: ❌ Validator rejects receipt

    FailedEnvironment --> Planned: 🔄 New job ID, attempt + 1
    FailedExecution --> Planned: 🔄 New job ID, attempt + 1
    Invalid --> Planned: 🔄 New job ID, attempt + 1

    Validated --> [*]: 🏁 Claim-eligible
    ExcludedByContract --> [*]: 🏁 Terminal exclusion
    Cancelled --> [*]: 🏁 Terminal attempt

    note right of CompletedUnvalidated
        Never aggregate, quote,
        plot, or compare this row
    end note
```

The retry arrows create a new row. They never mutate the failed row back to `planned`. `validated`, `excluded_by_contract`, and `cancelled` cannot be retried. `invalid`, `failed_environment`, and `failed_execution` are terminal for their current attempt but may authorize the next attempt.

### Validation status mapping

The derived `validation_status` reuses the existing result-envelope vocabulary.

| Execution status | Validation status |
| --- | --- |
| `planned`, `submitted`, `running` | `waiting` |
| `completed_unvalidated` | `incomplete` |
| `validated` | `complete` |
| `invalid` | `invalid` |
| `failed_environment`, `failed_execution`, `excluded_by_contract`, `cancelled` | `incomplete` |

## 📋 Schema v1

### Campaign header

| Field | Contract |
| --- | --- |
| `manifest_schema_version` | Integer `1` |
| `campaign_id` | `rrv1-<family>-<YYYYMMDDTHHMMSSZ>` |
| `family` | `3w_stage1`, `fkmad_confirm`, `3w_ensemble`, `forecasting`, `cdf`, `canary_3w`, `canary_fc`, or `canary_cdf` |
| `source_commit` | Campaign source commit |
| `repository_tree_hash` | Repository tree hash for dirty-tree detection |
| `container_digest` | Container digest or `null` for an honestly recorded non-container venue |
| `sif_sha256` | Singularity image SHA-256 or `null` when unavailable |
| `created_utc`, `created_by` | Plan creation provenance |
| `results_root` | Artifact root composed with the existing result-root policy |
| `dataset_fingerprints` | Dataset-to-fingerprint object |
| `notes` | Free-text campaign scope note |

### Job row

Each job ID has the exact form:

```text
<campaign_id>/<dataset>/<model>/<task>/<horizon|na>/<well_mode|na>/<selected_well|na>/<seed|na>/<attempt>
```

Host-absolute paths and secrets are forbidden in `job_id`. `expected_artifact_path` is campaign-relative. Each row declares source/tree/dataset/config/container provenance, parameter identity, preprocessing profile, validator, optional scheduler ID, execution and validation statuses, a structured failure reason, and all five timestamps.

The initial attempt is `1`. The initial row is `execution_status=planned`, `validation_status=waiting`, and has only `timestamps.planned` populated.

### Ledger event

Every event is one canonical JSON line with exactly these fields:

```json
{"actor":"campaign_ctl","attempt":1,"evidence_hash":null,"from":"planned","job_id":"rrv1-.../1","reason":{"code":"submitted","text":"submission recorded"},"to":"submitted","ts":"2026-08-13T12:00:00Z"}
```

Validator events use `evidence_hash` for the SHA-256 receipt hash. Retry events identify the prior immutable row inside `reason.prior_job_id`. Derived state stores ledger-prefix hashes so truncation or mutation against the last materialized view raises `LedgerIntegrityError`; deleting `state.json` remains safe because the view can be replayed from the two authoritative files.

## ❌ Failure reasons

Terminal non-validated rows must explain absence without implying performance.

| State | Allowed machine-readable code |
| --- | --- |
| `excluded_by_contract` | `model_unavailable`, `insufficient_series`, `preprocessing_contract` |
| `failed_execution` | `execution_error(<class>)`, `oom`, `timeout`, `orphaned` |
| `failed_environment` | `environment(<probe>)` |
| `invalid` | `validator_reject(<rule>)` |
| `cancelled` | `cancelled` |

Each reason also carries free text. `orphaned` is reserved for reconcile when a `running` row has neither a live scheduler identity nor an artifact.

## 🔧 Operator workflow

The CLI never invokes `sbatch`. Submission is an externally performed action whose scheduler ID or local venue receipt is then recorded.

```bash
.venv/bin/python scripts/campaign_ctl.py plan <campaign-dir> --spec plan.json
.venv/bin/python scripts/campaign_ctl.py submit <campaign-dir> <job-id> --slurm-job-id 12345
.venv/bin/python scripts/campaign_ctl.py reconcile <campaign-dir> --live-job-id 12345 --receipts-dir receipts
.venv/bin/python scripts/campaign_ctl.py validate <campaign-dir> <job-id> --verdict validated --receipt receipts/job.json
.venv/bin/python scripts/campaign_ctl.py status <campaign-dir> --validated-only
.venv/bin/python scripts/campaign_ctl.py retry <campaign-dir> <failed-job-id>
.venv/bin/python scripts/campaign_ctl.py exclude <campaign-dir> <job-id> --code insufficient_series --reason "too few observations"
.venv/bin/python scripts/campaign_ctl.py freeze <campaign-dir>
```

`reconcile` rebuilds state before acting. A non-live `running` row with an artifact becomes `completed_unvalidated`; without an artifact it becomes `failed_execution` with reason `orphaned`. Validator receipt discovery is reported as pending and still requires the explicit `validate` command.

## 🔒 Consumer contract

Aggregation code must not read `state.json` and filter ad hoc. It must load `CampaignManifest` and call `validated_jobs()`. This accessor requires both `execution_status=validated` and `validation_status=complete`, making accidental use of `completed_unvalidated` rows difficult.

Canonical JSON uses `sort_keys=True`, separators `(',', ':')`, `ensure_ascii=False`, and `allow_nan=False`. Inputs pass through `make_serializable`; non-finite values cannot be published as `NaN` or `Infinity` tokens.

## Functional smoke profile

Manifest schema 3 defines three bounded mechanics-only families:
`smoke_fc` for forecasting, `smoke_3w` for 3W classification, and `smoke_cdf`
for CDF anomaly mechanics. A manifest contains exactly 3, 2, and 1 cells for
those families, respectively. These families test that the execution path can
load a verified data slice, run bounded model mechanics, and emit the required
artifacts; they do not measure benchmark performance.

Every smoke-family header has a closed `smoke_policy` object:

| Field | Bound |
| --- | --- |
| `functional_smoke_test_only` | Literal `true` |
| `claim_grade` | Literal `false` |
| `timeout_seconds` | Integer `1..300`, inclusive |
| `max_attempts` | Literal integer `1` |

Every cell has a closed `smoke_budget` object with these common fields:

| Field | Bound |
| --- | --- |
| `sample_cap` | Integer `1..100`, inclusive |
| `slice_fingerprint` | Lowercase `sha256:<64hex>` |

The budget contains exactly one model-keyed branch. A `random_forest` cell uses
only the estimator branch:

| Field | Bound |
| --- | --- |
| `estimator_cap` | Integer `1..20`, inclusive |
| `estimator_max_depth` | Integer `1..8`, inclusive |
| `estimator_n_jobs` | Literal `1` |

Every other model is neural and uses only the neural branch:

| Field | Bound |
| --- | --- |
| `max_epochs` | Integer `1..3`, inclusive |
| `max_batches_per_epoch` | Integer `1..2`, inclusive |

Smoke artifacts always have the non-claim semantics `claim_grade=false` and
`claim_eligible=false`. They are not effective M4 authority and cannot support
promotion, ranking, comparison, or any performance statement. Downstream consumers must reject
smoke-family artifacts from claim-grade aggregations, tables, plots, and
promotion paths, even when execution and mechanics validation succeed. Schema
validation also rejects missing or extra smoke fields, an out-of-bound value, a
malformed slice fingerprint, or a budget that mixes estimator and neural
branches.
