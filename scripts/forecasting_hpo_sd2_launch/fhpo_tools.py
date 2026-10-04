"""Local campaign tooling for the forecasting HPO SDumont2nd launch (fhpo).

Every subcommand reads ONLY the local evidence bundle ``--evid`` (never the
remote root): ``campaign.json`` and ``manifest.json`` are the two bootstrap
inputs and their binding is checked before campaign operations. Pre-campaign
``close`` writes only ``pre-campaign/STOP.json`` without those inputs. ``${ROOT}``
inside manifest paths resolves to ``--evid`` and ``<campaign-id>`` to the bound
campaign id, mirroring the collector's local copy of the remote root.

Subcommands
    accounting      sacct text -> canonical per-chunk accounting JSON
    validate        scientific oracle -> receipts/cell-NN.validated.json
    failed-indices  retry/resubmit selection for one stage chunk
    go              170 GPU-hour budget gate -> GO-stage-N.json / NO_GO-stage-N.json
    close           honest classification -> classification.json (+ closure
                    records); reports campaign-scoped and cumulative
                    cross-campaign GPU-hours (--prior-accounting)

The single trial-count definition is ``attempted := hpo.n_trials_total`` (all
five Optuna states). The science target comes from ``campaign.json``
``science.n_trials`` (30), not the artifact or invocation request; the
pre-flight target comes from ``campaign.json`` ``preflight.n_trials`` (3), the
same field the cell planner reads. PRUNED trials are legitimate attempts; at
most five FAIL trials are allowed. Artifact state counts must agree with the
study database when one is supplied. Finalize authorization additionally
requires a floor of genuinely evaluated trials: ``n_trials_complete >= 1`` and
``n_trials_complete + n_trials_pruned >= 25`` (science) or ``>= 2``
(pre-flight), so a stale RUNNING row can satisfy ``attempted`` for accounting
but can never let a cell finalize over fewer evaluated trials than the floor.

Exit codes
    0 success, 2 evidence/contract error, 3 CANCELLED without a retryable
    disposition, 4 NO_GO, 5 EVID_INPUTS_MISSING.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# Retain the public typing bindings and their real annotation uses.
from typing import Final, Optional, Tuple  # noqa: UP035
from urllib.parse import quote as _uri_quote

JsonObject = dict
Status = str  # "validated" | "failed_execution" | "retry_pending" | "not_terminal"

EXIT_EVIDENCE: Final = 2
EXIT_CANCELLED: Final = 3
EXIT_NO_GO: Final = 4
EXIT_INPUTS: Final = 5

VALIDATED_SCHEMA: Final = "fhpo-validated-v1"
RETRY_AUTHORIZATION_SCHEMA: Final = "fhpo-retry-authorization-v1"
GO_SCHEMA: Final = "fhpo-go-v1"
CLASSIFICATION_SCHEMA: Final = "fhpo-classification-v1"
CLOSURE_BLOCKERS_SCHEMA: Final = "fhpo-closure-blockers-v1"
CLOSURE_RESOLUTION_SCHEMA: Final = "fhpo-closure-resolution-v1"

STATUSES: Final = ("validated", "failed_execution", "retry_pending", "not_terminal")
NOT_TERMINAL_STATUSES: Final = frozenset({"retry_pending", "not_terminal"})

ACTIVE_STATES: Final = frozenset(
    {
        "PENDING",
        "RUNNING",
        "COMPLETING",
        "SUSPENDED",
        "REQUEUED",
        "CONFIGURING",
        "RESIZING",
    }
)

# Enumerated stop codes from the plan's Stop conditions table. The reference
# emitted BUDGET_STOP; this campaign emits BUDGET_EXCEEDED.
STOP_REASONS: Final = (
    "REPAIR_FAILED",
    "PIN_MISMATCH",
    "CONNECTIVITY_FAILED",
    "STAGING_FAILED",
    "PREFLIGHT_FAILED",
    "BUDGET_EXCEEDED",
    "QOS_SUBMIT_LIMIT",
    "GATE_NO_GO",
    "CELL_NOT_TERMINAL",
    "CELL_ATTEMPTS_EXHAUSTED",
    "STUDY_STATE_LOST",
    "QUOTA_EXHAUSTED",
    "COLLECTION_FAILED",
)

SACCT_FIELDS: Final = (
    "JobIDRaw",
    "JobID",
    "JobName",
    "State",
    "ExitCode",
    "ElapsedRaw",
    "Start",
    "End",
    "NodeList",
    "MaxRSS",
    "AllocTRES",
)

N_CELLS: Final = 8
GATE_HOURS: Final = 170.0
N_TRIALS_TARGET: Final = 30
N_TRIAL_FOLDS: Final = 3
N_CV_FOLDS: Final = 3
INPUT_WINDOW: Final = 90
HORIZON: Final = 7
MIN_DISTINCT_TRIALS: Final = 25
# Finalize authorization floor (D6), shared with the cell planner: a cell may
# finalize only over genuinely evaluated trials. The science floor matches the
# MIN_DISTINCT_TRIALS bar; the pre-flight floor is the first contract row.
MIN_EVALUATED_TRIALS: Final = MIN_DISTINCT_TRIALS
MIN_EVALUATED_PREFLIGHT: Final = 2
MAX_FAILED_TRIALS: Final = 5


def science_trial_floor(target: int) -> int:
    """Preserve the legacy five-attempt allowance at a campaign-sized target."""
    return max(1, target - MAX_FAILED_TRIALS)

WALLTIME_S: Final = 20 * 3600
# Chunk-ceiling derivation (D9), shared with the cell planner and submitter.
MARGIN_S: Final = 1020  # 900 s USR1 grace + 120 s slack
CHUNK_HARD_MAX: Final = 64  # runaway-resubmission bound
ZERO_PROGRESS_SLACK: Final = 8
# Documented assumption, NOT measured: volve trial mean 54030.517 s from the
# three completed trials of fhpo-20260916T193836Z (task-r8-budget.md).
ASSUMED_TRIAL_S: Final = 54031.0
SUPERSEDED_PIN: Final = "9ae24a4b086b6fe0c5d17795d6a1a00b28010f3a"
SIF_SHA256: Final = "c6b936c6a3ec5b826f10118e370e85b353777ebf8c1fc0fe91824b931c14786b"

# Sanitized forecasting search-space key sets at the pinned compute commit
# (window_size=90, so the DeepONet short-window branch keys are absent). These
# are the contract the oracle asserts; they mirror
# ``forecasting_search_space`` at the pinned commit and are asserted by tests.
EXPECTED_SEARCH_SPACE_KEYS: Final = {
    "lstm": frozenset(
        {"hidden_size", "num_layers", "dropout", "lr", "batch_size", "scheduler"}
    ),
    "patchtst": frozenset({"d_model", "n_heads", "n_layers", "lr", "dropout"}),
    "deeponet": frozenset({"rank", "lr", "dropout", "batch_size", "scheduler"}),
    "tcn": frozenset({"n_channels", "n_layers", "kernel_size", "dropout", "lr"}),
}

# sha256 of the sanitized search space per model at the pinned commit. The
# oracle copies ``hpo.search_space_sha256`` from the artifact and compares it
# against these pinned values; a match proves the producer ran the sanitized
# space, not merely a self-consistent one.
EXPECTED_SEARCH_SPACE_SHA256: Final = {
    "lstm": "0dff791edfdbfa8262f801466f2d1cb1a12a5616ea9b97a8df4954db9f261d06",
    "patchtst": "9a8d4e451023409b5f12e45e4c8e2e57125b4aefa66a4aad444ede3637af97b1",
    "deeponet": "52aed5595908eaa67f45696c6d5925147c15875fcf7eff0f6df27ddb2208d1e1",
    "tcn": "5fd954c64e2027972ac6ff6b024bd8eba1d6d21bd3d8f726f6f5119e8c47d4a6",
}

FORBIDDEN_SCHEDULER: Final = frozenset(
    {"reduce_on_plateau", "reduceonplateau", "ReduceLROnPlateau"}
)
FORBIDDEN_BEST_PARAMS: Final = frozenset(
    {"loss_type", "focal_gamma", "branch_width", "branch_type"}
)
REQUIRED_TEST_METRICS: Final = ("mae", "rmse", "r2", "r2_prod", "mase")
RETRY_DISPOSITIONS: Final = frozenset(
    {"failed_execution", "killed_walltime", "killed_external"}
)
RESUBMIT_DISPOSITIONS: Final = frozenset({"chunk_exhausted"})
MAX_ATTEMPTS: Final = 2


def _assumed_per_trial_s(measured_cost: object) -> float:
    """Largest usable per-trial cost across the measured-cost model, else the
    documented volve assumption. Lenient by design: the ceiling derivation
    tolerates a partial cost model."""
    values: list = []
    if isinstance(measured_cost, dict):
        cells = measured_cost.get("cells")
        entries = cells.values() if isinstance(cells, dict) else []
        for entry in entries:
            if isinstance(entry, dict):
                value = entry.get("per_trial_s")
                if _finite(value) and float(value) > 0:
                    values.append(float(value))
        flat = measured_cost.get("per_trial_s")
        if _finite(flat) and float(flat) > 0:
            values.append(float(flat))
    return max(values) if values else ASSUMED_TRIAL_S


def derive_max_chunk(*, target: int, per_trial_s: float, walltime_s: int) -> int:
    """Derived chunk ceiling (D9): the largest legal chunk index.

    A chunk always adds at least one attempted trial once it starts (a
    walltime kill leaves a stale RUNNING row that still counts), so the
    worst case is one attempted trial per chunk: ``target`` chunks. The
    healthy-path estimate ``ceil(target * per_trial_s / usable)`` is larger
    only when a single trial cannot fit one chunk, in which case it
    correctly prices the one-trial-per-chunk crawl. One extra chunk index
    covers the finalize invocation and ZERO_PROGRESS_SLACK covers chunks
    consumed without progress. Callers bound the result by CHUNK_HARD_MAX.
    """
    usable_s = walltime_s - MARGIN_S
    if usable_s <= 0:
        raise ToolError(EXIT_EVIDENCE, "WALLTIME_BELOW_MARGIN %d" % walltime_s)  # noqa: UP031  # Public numeric inputs retain percent-d coercion.
    healthy = math.ceil(target * per_trial_s / usable_s)
    return max(healthy, target) + 1 + ZERO_PROGRESS_SLACK

LAUNCH_DIR: Final = Path(__file__).resolve().parent
REPO_ROOT: Final = LAUNCH_DIR.parents[1]

_INTERFERENCE_PATTERNS: Final = (
    re.compile(r"\bscancel\b"),
    re.compile(r"(?<![\w-])--requeue\b"),
    re.compile(r"\bsudo\b"),
)


class ToolError(Exception):
    """A contract violation in the local evidence bundle."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code: int = code
        self.message: str = message


# --------------------------------------------------------------------------- io


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def check_batch_receipt(row: Mapping[str, object], root: Optional[Path] = None) -> None:  # noqa: UP045  # Retain the used Optional binding and annotation identity.
    """Legacy cells are unchanged; versioned batch receipts fail closed."""
    schema = row.get("schema")
    if isinstance(schema, str) and schema.startswith("fhpo-batch-"):
        import importlib
        if str(LAUNCH_DIR) not in sys.path:
            sys.path.insert(0, str(LAUNCH_DIR))
        batch = importlib.import_module("hpo_batch")
        try:
            batch.validate_receipt(row, root)
        except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as error:
            raise ToolError(EXIT_EVIDENCE, "BATCH_RECEIPT_REJECTED:" + str(error)) from error


def _canonical_sha256(value: object) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: UP017  # datetime.UTC is unavailable on supported Python 3.9 hosts.


def _read_json(path: Path, *, code: int = EXIT_EVIDENCE) -> JsonObject:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ToolError(code, "UNREADABLE %s: %s" % (path, error)) from error  # noqa: UP031  # Preserve path/error conversion protocols and evaluation order.
    except json.JSONDecodeError as error:
        raise ToolError(code, "INVALID_JSON %s: %s" % (path, error)) from error  # noqa: UP031  # Preserve path/error string protocols in the refusal.
    if not isinstance(value, dict):
        raise ToolError(code, "NOT_A_JSON_OBJECT %s" % path)  # noqa: UP031  # Preserve single-operand tuple-sensitive string conversion.
    return value


def _write_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _write_json_list(path: Path, payload: Sequence) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(
        json.dumps(list(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ------------------------------------------------------------------ json fields


def _field(obj: Mapping, key: str, where: str) -> object:
    if key not in obj:
        raise ToolError(EXIT_EVIDENCE, "MISSING_FIELD %s.%s" % (where, key))  # noqa: UP031  # Negative-field cases require the existing string protocol and refusal.
    return obj[key]


def _req_str(obj: Mapping, key: str, where: str) -> str:
    value = _field(obj, key, where)
    if not isinstance(value, str):
        raise ToolError(EXIT_EVIDENCE, "FIELD_TYPE %s.%s expected string" % (where, key))  # noqa: UP031  # Preserve field-label conversion and refusal behavior.
    return value


def _opt_str(obj: Mapping, key: str) -> Optional[str]:  # noqa: UP045  # Retain the used Optional binding and annotation identity.
    value = obj.get(key)
    return value if isinstance(value, str) else None


def _opt_bool(obj: Mapping, key: str, where: str) -> bool:
    """Absent means True: the budget gate halts unless a campaign opts out."""
    value = obj.get(key)
    if value is None:
        return True
    if not isinstance(value, bool):
        raise ToolError(
            EXIT_EVIDENCE, "FIELD_TYPE %s.%s expected boolean" % (where, key)  # noqa: UP031  # Preserve field-label string protocols in negative cases.
        )
    return value


def _req_int(obj: Mapping, key: str, where: str) -> int:
    value = _field(obj, key, where)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(EXIT_EVIDENCE, "FIELD_TYPE %s.%s expected integer" % (where, key))  # noqa: UP031  # Preserve field-label string protocols in negative cases.
    return value


def _opt_int(obj: Mapping, key: str) -> int | None:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _req_number(obj: Mapping, key: str, where: str) -> float:
    value = _field(obj, key, where)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(EXIT_EVIDENCE, "FIELD_TYPE %s.%s expected number" % (where, key))  # noqa: UP031  # Preserve field-label string protocols in negative cases.
    return float(value)


def _req_obj(obj: Mapping, key: str, where: str) -> JsonObject:
    value = _field(obj, key, where)
    if not isinstance(value, dict):
        raise ToolError(EXIT_EVIDENCE, "FIELD_TYPE %s.%s expected object" % (where, key))  # noqa: UP031  # Preserve field-label string protocols in negative cases.
    return value


def _req_list(obj: Mapping, key: str, where: str) -> list:
    value = _field(obj, key, where)
    if not isinstance(value, list):
        raise ToolError(EXIT_EVIDENCE, "FIELD_TYPE %s.%s expected array" % (where, key))  # noqa: UP031  # Preserve field-label string protocols in negative cases.
    return value


def _finite(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


# ---------------------------------------------------------------------- schema


@dataclass(frozen=True)
class Stage:
    label: str
    array: str
    limit: int
    gate: str | None

    @property
    def indices(self) -> Tuple[int, ...]:  # noqa: UP006  # Retain the used Tuple binding and annotation identity.
        indices: list = []
        for part in self.array.split(","):
            ends = [int(value) for value in part.split("-")]
            indices.extend(range(ends[0], ends[-1] + 1))
        return tuple(indices)


@dataclass(frozen=True)
class Campaign:
    name: str | None
    manifest_sha256: str
    stages: tuple[Stage, ...]
    gate_hours: float
    retry_reserve_hours: float
    halt_on_exceed: bool
    budget_override_reason: str | None
    n_trials: int
    seed: int
    trial_folds: int
    retry_dispositions: frozenset
    resubmit_dispositions: frozenset
    max_attempts: int
    remote_root: str | None
    compute_commit: str
    walltime_s: int
    preflight_trials: int
    max_chunk: int
    max_chunk_preflight: int
    expected_refusals: frozenset
    scope: Mapping


@dataclass(frozen=True)
class Cell:
    array_index: int
    cell_id: str
    model: str
    dataset: str
    scenario: str
    horizon: str
    preprocessing_profile: str
    evaluation_track: str
    stage: str
    study_name: str
    expected_study_db_path: str
    canonical_artifact_path: str
    preflight_artifact_path: str
    preflight_study_db_path: str
    receipt_template: str
    preflight_receipt_template: str
    compute_command: str


@dataclass(frozen=True)
class AccountingRow:
    job_id_raw: str
    array_job_id: str
    array_index: int
    state: str
    exit_code: str | None
    elapsed_s: int | None
    start: str | None
    end: str | None
    node: str | None
    max_rss_kib: int | None
    alloc_tres: str | None

    @property
    def base_state(self) -> str:
        return self.state.split()[0] if self.state.split() else self.state

    @property
    def active(self) -> bool:
        return self.base_state.rstrip("+") in ACTIVE_STATES

    @property
    def cancelled(self) -> bool:
        return self.base_state.startswith("CANCELLED")

    def as_json(self) -> JsonObject:
        return {
            "job_id_raw": self.job_id_raw,
            "array_job_id": self.array_job_id,
            "array_index": self.array_index,
            "state": self.state,
            "exit_code": self.exit_code,
            "elapsed_s": self.elapsed_s,
            "start": self.start,
            "end": self.end,
            "node": self.node,
            "max_rss_kib": self.max_rss_kib,
            "alloc_tres": self.alloc_tres,
        }


def _parse_walltime(text: str) -> int:
    match = re.fullmatch(r"([0-9]+):([0-5][0-9]):([0-5][0-9])", text)
    if match is None:
        raise ToolError(EXIT_EVIDENCE, "WALLTIME_SHAPE %r" % text)  # noqa: UP031  # Preserve raw-input repr and tuple-sensitive refusal semantics.
    hours, minutes, seconds = (int(group) for group in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def _parse_campaign(payload: JsonObject) -> Campaign:
    manifest = _req_obj(payload, "manifest", "campaign")
    stages: list = []
    for entry in _req_list(payload, "stages", "campaign"):
        if not isinstance(entry, dict):
            raise ToolError(EXIT_EVIDENCE, "FIELD_TYPE campaign.stages[] expected object")
        stage = entry
        label = _req_str(stage, "label", "campaign.stages[]")
        stages.append(
            Stage(
                label=label,
                array=_req_str(stage, "array", "campaign.stages[%s]" % label),  # noqa: UP031  # Retain string-subclass conversion across supported Python versions.
                limit=_req_int(stage, "limit", "campaign.stages[%s]" % label),  # noqa: UP031  # Retain string-subclass conversion across supported Python versions.
                gate=_opt_str(stage, "gate"),
            )
        )
    budget = _req_obj(payload, "budget", "campaign")
    retry = _req_obj(payload, "retry", "campaign")
    science = _req_obj(payload, "science", "campaign")
    slurm = _req_obj(payload, "slurm", "campaign")
    source = _req_obj(payload, "compute_source", "campaign")
    remote = payload.get("remote")
    remote_root = _opt_str(remote, "root") if isinstance(remote, dict) else None
    name = payload.get("campaign")
    n_trials = _req_int(science, "n_trials", "campaign.science")
    if "batch" in payload:
        target = _req_int(_req_obj(payload, "batch", "campaign"), "n_trials_target", "campaign.batch")
        if target < 1 or target != n_trials:
            raise ToolError(EXIT_EVIDENCE, "BATCH_TARGET_MISMATCH")
    walltime_s = _parse_walltime(_req_str(slurm, "time", "campaign.slurm"))
    # preflight.n_trials is the single source of truth for the pre-flight
    # target (D7). Bundles recorded before the field existed default to the
    # documented contract value 3; the cell planner refuses a campaign that
    # lacks it, so a new campaign cannot silently drift.
    preflight_block = payload.get("preflight")
    preflight_trials = 3
    if isinstance(preflight_block, dict):
        value = preflight_block.get("n_trials")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ToolError(
                EXIT_EVIDENCE,
                "FIELD_TYPE campaign.preflight.n_trials expected positive int",
            )
        preflight_trials = value
    # scope.expected_refusals declares science-stage cells that are expected
    # to refuse at plan time (e.g. volve/lstm's NO_TRIAL_FITS on its censored
    # lower bound): they stay in the stage array for a documented refusal
    # receipt but are excluded from the budget projection, which they can
    # never feed. Bundles recorded before the scope block existed default to
    # no declared refusals, preserving the original gate behavior.
    scope = payload.get("scope")
    expected_refusals: frozenset = frozenset()
    if isinstance(scope, dict):
        refusals = scope.get("expected_refusals")
        if isinstance(refusals, dict):
            expected_refusals = frozenset(
                int(key) for key in refusals
                if isinstance(key, str) and re.fullmatch(r"[0-9]+", key)
            )
    per_trial_s = _assumed_per_trial_s(budget.get("measured_cost"))
    max_chunk = min(
        derive_max_chunk(
            target=n_trials, per_trial_s=per_trial_s, walltime_s=walltime_s
        ),
        CHUNK_HARD_MAX,
    )
    max_chunk_preflight = min(
        derive_max_chunk(
            target=preflight_trials, per_trial_s=per_trial_s,
            walltime_s=walltime_s,
        ),
        CHUNK_HARD_MAX,
    )
    return Campaign(
        name=name if isinstance(name, str) else None,
        manifest_sha256=_req_str(manifest, "sha256", "campaign.manifest"),
        stages=tuple(stages),
        gate_hours=_req_number(budget, "gate_hours", "campaign.budget"),
        retry_reserve_hours=_req_number(
            budget, "retry_reserve_hours", "campaign.budget"
        ),
        halt_on_exceed=_opt_bool(budget, "halt_on_exceed", "campaign.budget"),
        budget_override_reason=_opt_str(budget, "override_reason"),
        n_trials=n_trials,
        seed=_req_int(science, "seed", "campaign.science"),
        trial_folds=_req_int(science, "trial_folds", "campaign.science"),
        retry_dispositions=frozenset(
            value
            for value in _req_list(retry, "retry_dispositions", "campaign.retry")
            if isinstance(value, str)
        ),
        resubmit_dispositions=frozenset(
            value
            for value in _req_list(retry, "resubmit_dispositions", "campaign.retry")
            if isinstance(value, str)
        ),
        max_attempts=_req_int(retry, "max_attempts", "campaign.retry"),
        remote_root=remote_root,
        compute_commit=_req_str(source, "commit", "campaign.compute_source"),
        walltime_s=walltime_s,
        preflight_trials=preflight_trials,
        max_chunk=max_chunk,
        max_chunk_preflight=max_chunk_preflight,
        expected_refusals=expected_refusals,
        # The raw scope block is retained for closure reporting: excluded
        # cells and declared expected refusals carry per-cell reasons and
        # evidence pointers that the classifier and matrix must surface.
        scope=scope if isinstance(scope, dict) else {},
    )


def _parse_cells(payload: JsonObject) -> tuple[Cell, ...]:
    cells: list = []
    for position, entry in enumerate(_req_list(payload, "cells", "manifest")):
        if not isinstance(entry, dict):
            raise ToolError(EXIT_EVIDENCE, "FIELD_TYPE manifest.cells[] expected object")
        raw = entry
        where = "manifest.cells[%d]" % position
        index = _req_int(raw, "array_index", where)
        if index != position:
            raise ToolError(
                EXIT_EVIDENCE, "CELL_ORDER %s array_index=%d" % (where, index)  # noqa: UP031  # Retain mixed string/numeric refusal conversion.
            )
        cells.append(
            Cell(
                array_index=index,
                cell_id=_req_str(raw, "cell_id", where),
                model=_req_str(raw, "model", where),
                dataset=_req_str(raw, "dataset", where),
                scenario=_req_str(raw, "scenario", where),
                horizon=_req_str(raw, "horizon", where),
                preprocessing_profile=_req_str(raw, "preprocessing_profile", where),
                evaluation_track=_req_str(raw, "evaluation_track", where),
                stage=_req_str(raw, "stage", where),
                study_name=_req_str(raw, "study_name", where),
                expected_study_db_path=_req_str(raw, "expected_study_db_path", where),
                canonical_artifact_path=_req_str(
                    raw, "canonical_artifact_path", where
                ),
                preflight_artifact_path=_req_str(
                    raw, "preflight_artifact_path", where
                ),
                preflight_study_db_path=_req_str(
                    raw, "preflight_study_db_path", where
                ),
                receipt_template=_req_str(raw, "receipt_template", where),
                preflight_receipt_template=_req_str(
                    raw, "preflight_receipt_template", where
                ),
                compute_command=_req_str(raw, "compute_command", where),
            )
        )
    if not cells:
        raise ToolError(EXIT_EVIDENCE, "EMPTY_MANIFEST manifest.cells")
    return tuple(cells)


@dataclass(frozen=True)
class Bundle:
    evid: Path
    campaign: Campaign
    cells: tuple[Cell, ...]

    def cell(self, index: int) -> Cell:
        if index < 0 or index >= len(self.cells):
            raise ToolError(EXIT_EVIDENCE, "UNKNOWN_CELL %d" % index)  # noqa: UP031  # Public Bundle indices retain percent-d coercion.
        return self.cells[index]

    def stage(self, label: str) -> Stage:
        for stage in self.campaign.stages:
            if stage.label == label:
                return stage
        raise ToolError(EXIT_EVIDENCE, "UNKNOWN_STAGE %s" % label)  # noqa: UP031  # Public Bundle labels retain tuple-sensitive refusal semantics.

    def resolve(self, template: str) -> Path:
        """Resolve a manifest ``${ROOT}``/``<campaign-id>`` path under evid."""
        campaign_id = self.campaign.name or "<campaign-id>"
        text = template.replace("${RESULT_ROOT}", "${ROOT}/results")
        text = text.replace("${ROOT}", str(self.evid))
        text = text.replace("<campaign-id>", campaign_id)
        path = Path(text)
        resolved = path.resolve()
        if not str(resolved).startswith(str(self.evid.resolve())):
            raise ToolError(EXIT_EVIDENCE, "PATH_ESCAPE %s" % template)  # noqa: UP031  # Retain template string-subclass conversion in refusals.
        return resolved

    def canonical_artifact(self, cell: Cell) -> Path:
        return self.resolve(cell.canonical_artifact_path)

    def preflight_artifact(self, cell: Cell) -> Path:
        return self.resolve(cell.preflight_artifact_path)

    def study_db(self, cell: Cell) -> Path:
        return self.resolve(cell.expected_study_db_path)

    def preflight_study_db(self, cell: Cell) -> Path:
        return self.resolve(cell.preflight_study_db_path)

    def chunk_artifacts(self, cell: Cell) -> list:
        """All fetched chunk artifacts for a cell, chunk-sorted."""
        base = self.evid / "results" / ("cell-%02d" % cell.array_index)  # noqa: UP031  # Public indices retain numeric coercion and zero padding.
        found: list = []
        if not base.is_dir():
            return found
        for chunk in sorted(base.glob("chunk-*")):
            if not chunk.is_dir():
                continue
            suffix = Path(
                "%s/%s/%s/%s/%s_h7.json"  # noqa: UP031  # Retain field conversion/evaluation order in public artifact paths.
                % (
                    cell.dataset,
                    self.campaign.name or "<campaign-id>",
                    cell.preprocessing_profile,
                    cell.evaluation_track,
                    cell.model,
                )
            )
            candidate = chunk / suffix
            if candidate.is_file():
                found.append(candidate)
        return found

    def receipt(self, index: int, chunk: int, attempt: int) -> Path:
        return (
            self.evid
            / "receipts"
            / ("cell-%02d.chunk-%02d.attempt-%d.json" % (index, chunk, attempt))  # noqa: UP031  # Public receipt coordinates retain float coercion and padding.
        )

    def preflight_receipt(self, index: int, chunk: int, attempt: int) -> Path:
        return (
            self.evid
            / "receipts"
            / "preflight"
            / ("cell-%02d.chunk-%02d.attempt-%d.json" % (index, chunk, attempt))  # noqa: UP031  # Public preflight coordinates retain float coercion and padding.
        )

    def validated(self, index: int) -> Path:
        return self.evid / "receipts" / ("cell-%02d.validated.json" % index)  # noqa: UP031  # Public validated paths retain float coercion and padding.

    def preflight_validated(self, index: int) -> Path:
        return (
            self.evid / "receipts" / "preflight" / ("cell-%02d.validated.json" % index)  # noqa: UP031  # Public validated paths retain float coercion and padding.
        )

    def receipts_for(self, index: int, *, preflight: bool = False) -> list:
        """All fetched receipts for a cell as (chunk, attempt, path)."""
        found: list = []
        ceiling = (
            self.campaign.max_chunk_preflight
            if preflight
            else self.campaign.max_chunk
        )
        for chunk in range(1, ceiling + 1):
            for attempt in range(1, MAX_ATTEMPTS + 1):
                path = (
                    self.preflight_receipt(index, chunk, attempt)
                    if preflight
                    else self.receipt(index, chunk, attempt)
                )
                if path.is_file():
                    found.append((chunk, attempt, path))
        return found

    def accounting_json(self, label: str) -> Path:
        return self.evid / "accounting" / (label + ".json")

    def accounting_text(self, label: str) -> Path:
        return self.evid / "accounting" / (label + ".sacct.txt")


def load_bundle(evid: Path) -> Bundle:
    campaign_path = evid / "campaign.json"
    manifest_path = evid / "manifest.json"
    for path in (campaign_path, manifest_path):
        if not path.is_file():
            raise ToolError(EXIT_INPUTS, "EVID_INPUTS_MISSING %s" % path)  # noqa: UP031  # Retain path string conversion in missing-input refusals.
    try:
        campaign = _parse_campaign(_read_json(campaign_path))
        actual = sha256_file(manifest_path)
        if actual != campaign.manifest_sha256:
            raise ToolError(
                EXIT_INPUTS,
                "manifest.sha256 expected=%s actual=%s"  # noqa: UP031  # Retain string-subclass and evaluation-order behavior.
                % (campaign.manifest_sha256, actual),
            )
        cells = _parse_cells(_read_json(manifest_path))
        if len(cells) != N_CELLS or campaign.gate_hours != GATE_HOURS:
            raise ToolError(
                EXIT_INPUTS,
                "expected %d cells and gate_hours=%s" % (N_CELLS, GATE_HOURS),
            )
    except (ToolError, OSError, UnicodeError) as error:
        raise ToolError(EXIT_INPUTS, "EVID_INPUTS_MISSING %s" % error) from error  # noqa: UP031  # Preserve exception string conversion across Python versions.
    return Bundle(evid=evid.resolve(), campaign=campaign, cells=cells)


# ------------------------------------------------------------------ accounting


def _parse_max_rss(value: str) -> int | None:
    text = value.strip()
    if not text:
        return None
    units = {"K": 1.0, "M": 1024.0, "G": 1024.0 * 1024.0, "T": 1024.0 * 1024.0 * 1024.0}
    factor = units.get(text[-1].upper())
    number = text[:-1] if factor is not None else text
    try:
        return int(float(number) * (factor if factor is not None else 1.0))
    except ValueError as error:
        raise ToolError(EXIT_EVIDENCE, "MALFORMED_MAXRSS %r" % value) from error  # noqa: UP031  # Preserve raw-value repr and tuple-sensitive refusal behavior.


def parse_sacct(text: str) -> list:
    rows: list = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split("|")
        if len(parts) != len(SACCT_FIELDS):
            raise ToolError(
                EXIT_EVIDENCE,
                f"MALFORMED_SACCT_ROW line={number:d} fields={len(parts):d} expected={len(SACCT_FIELDS):d}",
            )
        job_id_raw, job_id, _name, state, exit_code, elapsed, start, end, node, rss, tres = parts
        array_job_id, _, index_text = job_id.partition("_")
        if "[" in index_text or "]" in index_text:
            raise ToolError(
                EXIT_EVIDENCE, "NOT_TERMINAL %s unexpanded array element" % job_id  # noqa: UP031  # Retain accounting identifier string conversion.
            )
        if not index_text.isdigit():
            raise ToolError(
                EXIT_EVIDENCE, "MALFORMED_JOBID %r line=%d" % (job_id, number)  # noqa: UP031  # Retain mixed repr/numeric refusal formatting.
            )
        if elapsed.strip() and not elapsed.strip().isdigit():
            raise ToolError(
                EXIT_EVIDENCE, "MALFORMED_ELAPSEDRAW %r line=%d" % (elapsed, number)  # noqa: UP031  # Retain mixed repr/numeric refusal formatting.
            )
        rows.append(
            AccountingRow(
                job_id_raw=job_id_raw.strip(),
                array_job_id=array_job_id.strip(),
                array_index=int(index_text),
                state=state.strip(),
                exit_code=exit_code.strip() or None,
                elapsed_s=int(elapsed.strip()) if elapsed.strip() else None,
                start=start.strip() or None,
                end=end.strip() or None,
                node=node.strip() or None,
                max_rss_kib=_parse_max_rss(rss),
                alloc_tres=tres.strip() or None,
            )
        )
    return rows


def _accounting_rows_from_list(value: list, where: str) -> list:
    rows: list = []
    for entry in value:
        if not isinstance(entry, dict):
            raise ToolError(EXIT_EVIDENCE, "NOT_A_JSON_OBJECT %s[]" % where)  # noqa: UP031  # Preserve tuple-sensitive public location conversion.
        raw = entry
        rows.append(
            AccountingRow(
                job_id_raw=_req_str(raw, "job_id_raw", where),
                array_job_id=_req_str(raw, "array_job_id", where),
                array_index=_req_int(raw, "array_index", where),
                state=_req_str(raw, "state", where),
                exit_code=_opt_str(raw, "exit_code"),
                elapsed_s=_opt_int(raw, "elapsed_s"),
                start=_opt_str(raw, "start"),
                end=_opt_str(raw, "end"),
                node=_opt_str(raw, "node"),
                max_rss_kib=_opt_int(raw, "max_rss_kib"),
                alloc_tres=_opt_str(raw, "alloc_tres"),
            )
        )
    return rows


def load_accounting(path: Path) -> list:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ToolError(EXIT_EVIDENCE, "UNREADABLE %s: %s" % (path, error)) from error  # noqa: UP031  # Retain path/error protocols and evaluation order.
    except json.JSONDecodeError as error:
        raise ToolError(EXIT_EVIDENCE, "INVALID_JSON %s: %s" % (path, error)) from error  # noqa: UP031  # Retain path/error protocols and evaluation order.
    if not isinstance(value, list):
        raise ToolError(EXIT_EVIDENCE, "NOT_A_JSON_ARRAY %s" % path)  # noqa: UP031  # Preserve tuple-sensitive path string conversion.
    return _accounting_rows_from_list(value, path.name)


def accounting_files(bundle: Bundle) -> list:
    directory = bundle.evid / "accounting"
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.glob("*.json") if path.is_file())


def accounting_label(stage: str, chunk: int, attempt: int | None) -> str:
    label = "%s-chunk-%02d" % (stage, chunk)  # noqa: UP031  # Public accounting labels retain numeric coercion and padding.
    if attempt is not None:
        label += "-attempt-%d" % attempt  # noqa: UP031  # Public attempt values retain percent-d float coercion.
    return label


def cmd_accounting(
    bundle: Bundle, stage_label: str, chunk: int, attempt: int | None
) -> int:
    stage = bundle.stage(stage_label)
    allowed = set(stage.indices)
    label = accounting_label(stage_label, chunk, attempt)
    source = bundle.accounting_text(label)
    if not source.is_file():
        raise ToolError(EXIT_EVIDENCE, "SACCT_TEXT_MISSING %s" % source)  # noqa: UP031  # Preserve path string conversion in the refusal.
    rows = parse_sacct(source.read_text(encoding="utf-8"))
    seen: set = set()
    for row in rows:
        if row.array_index in seen:
            raise ToolError(
                EXIT_EVIDENCE, "DUPLICATE_INDEX %s %d" % (label, row.array_index)  # noqa: UP031  # Retain label protocol and numeric coercion in refusals.
            )
        if row.array_index not in allowed:
            raise ToolError(
                EXIT_EVIDENCE, "INDEX_OUT_OF_STAGE %s %d" % (label, row.array_index)  # noqa: UP031  # Retain label protocol and numeric coercion in refusals.
            )
        seen.add(row.array_index)
    ordered = sorted(rows, key=lambda row: row.array_index)
    _write_json_list(bundle.accounting_json(label), [row.as_json() for row in ordered])
    print("ACCOUNTING stage=%s chunk=%d rows=%d" % (stage_label, chunk, len(ordered)))  # noqa: UP031  # Preserve public label/coordinate conversion in CLI output.
    return 0


def _sum_elapsed_seconds(rows: Sequence, where: str) -> int:
    """Sum elapsed over every non-active accounting row, once each."""
    seconds = 0
    for row in rows:
        if row.active:
            continue
        if row.elapsed_s is None or row.elapsed_s < 0:
            raise ToolError(
                EXIT_EVIDENCE,
            "ACCOUNTING_ELAPSED_MISSING %s cell=%d" % (where, row.array_index),  # noqa: UP031  # Retain public location/numeric refusal conversion.
            )
        # AllocTRES reports total GPUs (typed subcounts are not additive).
        match = re.search(r"(?:^|,)gres/gpu=([0-9]+)(?:,|$)", row.alloc_tres or "")
        gpus = int(match.group(1)) if match else 1
        seconds += row.elapsed_s * gpus
    return seconds


def consumed_seconds(bundle: Bundle) -> tuple[int, dict]:
    """Campaign-scoped allocated seconds over every accounting JSON."""
    seconds = 0
    hashes: dict = {}
    for path in accounting_files(bundle):
        hashes[path.name] = sha256_file(path)
        seconds += _sum_elapsed_seconds(load_accounting(path), str(path))
    return seconds, hashes


def consumed_hours(bundle: Bundle) -> tuple[float, dict]:
    """Sum elapsed over EVERY non-active accounting row, pre-flight included."""
    seconds, hashes = consumed_seconds(bundle)
    return seconds / 3600.0, hashes


def _rows_from_accounting_value(value: object, where: str) -> list:
    """Extract canonical accounting rows from a JSON value.

    Accepted shapes: a bare array of canonical rows (the cmd_accounting
    output), or an object carrying rows under "accounting_rows"/"rows", or
    an object with a "campaigns" array whose entries carry
    "production_accounting_rows" (the task-r8 budget audit shape). Anything
    else is rejected loudly rather than silently summed as zero.
    """
    if isinstance(value, list):
        return _accounting_rows_from_list(value, where)
    if isinstance(value, dict):
        for key in ("accounting_rows", "rows"):
            candidate = value.get(key)
            if isinstance(candidate, list):
                return _accounting_rows_from_list(candidate, where)
        campaigns = value.get("campaigns")
        if isinstance(campaigns, list):
            rows: list = []
            for entry in campaigns:
                if isinstance(entry, dict):
                    nested = entry.get("production_accounting_rows")
                    if isinstance(nested, list):
                        rows.extend(
                            _accounting_rows_from_list(nested, where)
                        )
            if rows:
                return rows
        consumed = value.get("consumed")
        if isinstance(consumed, dict):
            # The task-r8 budget audit nests campaigns under "consumed".
            return _rows_from_accounting_value(consumed, where)
    raise ToolError(
        EXIT_EVIDENCE,
        "ACCOUNTING_SOURCE_SHAPE %s: expected a canonical row array, an "  # noqa: UP031  # Preserve public location string protocol and tuple-sensitive refusal.
        "object with accounting_rows/rows, or campaigns[]."
        "production_accounting_rows" % where,
    )


def load_accounting_source(path: Path) -> tuple[int, int, str]:
    """Load one prior-campaign accounting source.

    Returns (elapsed_seconds, row_count, sha256). Accepted inputs: a
    canonical accounting JSON (array of rows, or an object carrying rows),
    or a canonical ``*.sacct.txt`` in the SACCT_FIELDS pipe format. The
    source is hashed so the cumulative figure is re-checkable against the
    exact bytes that produced it.
    """
    if not path.is_file():
        raise ToolError(EXIT_EVIDENCE, "ACCOUNTING_SOURCE_MISSING %s" % path)  # noqa: UP031  # Preserve public path string protocol and tuple-sensitive refusal.
    digest = sha256_file(path)
    if path.suffix == ".json":
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except OSError as error:
            raise ToolError(
                EXIT_EVIDENCE, "UNREADABLE %s: %s" % (path, error)  # noqa: UP031  # Retain path/error protocols and evaluation order.
            ) from error
        except json.JSONDecodeError as error:
            raise ToolError(
                EXIT_EVIDENCE, "INVALID_JSON %s: %s" % (path, error)  # noqa: UP031  # Retain path/error protocols and evaluation order.
            ) from error
        rows = _rows_from_accounting_value(value, path.name)
    else:
        rows = parse_sacct(path.read_text(encoding="utf-8"))
    return _sum_elapsed_seconds(rows, str(path)), len(rows), digest


def expand_accounting_sources(paths: Sequence) -> list:
    """Expand --prior-accounting inputs into hashed per-file sources.

    Each entry is a file (a directory expands to its *.json files); the
    same file twice is rejected so spend can never be double-counted.
    """
    sources: list = []
    seen: set = set()
    for raw in paths:
        path = Path(raw)
        files = sorted(path.glob("*.json")) if path.is_dir() else [path]
        if path.is_dir() and not files:
            raise ToolError(
                EXIT_EVIDENCE, "ACCOUNTING_SOURCE_EMPTY %s" % path  # noqa: UP031  # Preserve path string conversion in the refusal.
            )
        for file_path in files:
            resolved = str(file_path.resolve())
            if resolved in seen:
                raise ToolError(
                    EXIT_EVIDENCE,
                    "ACCOUNTING_SOURCE_DUPLICATE %s" % file_path,  # noqa: UP031  # Preserve path string conversion in the refusal.
                )
            seen.add(resolved)
            seconds, rows, digest = load_accounting_source(file_path)
            sources.append({
                "path": str(file_path),
                "scope": "prior_campaign",
                "sha256": digest,
                "rows": rows,
                "elapsed_seconds": seconds,
                "gpu_hours": round(seconds / 3600.0, 6),
            })
    return sources


# --------------------------------------------------------------------- oracle


def _oracle_module_sha256() -> str | None:
    return sha256_file(Path(__file__))


def _load_oracle_deps():
    """Import the pinned claim parser; add repo ``src`` to sys.path if needed."""
    try:
        from offshore_dl.training.hpo_result_schema import (
            ClaimGradeHpoResult,
            assess_hpo_model_result,
        )
    except ImportError:
        src = str(REPO_ROOT / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from offshore_dl.training.hpo_result_schema import (
            ClaimGradeHpoResult,
            assess_hpo_model_result,
        )
    return assess_hpo_model_result, ClaimGradeHpoResult


def _distinct_params(trials: object) -> int | None:
    if not isinstance(trials, list):
        return None
    seen: set = set()
    for trial in trials:
        if not isinstance(trial, dict):
            continue
        params = trial.get("params")
        if not isinstance(params, dict):
            continue
        seen.add(json.dumps(params, sort_keys=True, separators=(",", ":")))
    return len(seen)


def _db_verdict(
    db_path: Path, study_name: str, expected_trials: int,
    expected_states: Mapping[str, int],
    expected_imputer_fits: int | None = None,
) -> str | None:
    """Return a reject reason, or None when the study DB checks out."""
    if not db_path.is_file():
        return "study_db_missing:%s" % db_path  # noqa: UP031  # Preserve public path conversion in the recorded reason token.
    try:
        connection = sqlite3.connect(
            f"file:{_uri_quote(str(db_path))!s}?mode=ro", uri=True, timeout=60
        )
    except sqlite3.Error as error:
        return "study_db_unopenable:%s" % error  # noqa: UP031  # Retain exception string conversion in the recorded reason token.
    try:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()
        if not integrity or integrity[0] != "ok":
            return "study_db_integrity:%r" % (integrity,)  # noqa: UP031  # Preserve repr protocol and explicit single-tuple operand semantics.
        try:
            names = [
                row[0]
                for row in connection.execute("SELECT study_name FROM studies")
            ]
        except sqlite3.Error as error:
            return "study_db_corrupt:%s" % error  # noqa: UP031  # Retain exception string conversion in the recorded reason token.
        if study_name not in names:
            return "study_db_name_mismatch:expected=%s found=%r" % (study_name, names)  # noqa: UP031  # Retain mixed string/repr conversion and evaluation order.
        try:
            states = dict(connection.execute(
                "SELECT t.state, COUNT(*) FROM trials t JOIN studies s "
                "ON t.study_id = s.study_id WHERE s.study_name = ? GROUP BY t.state",
                (study_name,),
            ))
            count = sum(states.values())
        except sqlite3.Error as error:
            return "study_db_corrupt:%s" % error  # noqa: UP031  # Retain exception string conversion in the recorded reason token.
        if count != expected_trials:
            return "study_db_trial_count:expected=%d found=%d" % (  # noqa: UP031  # Public expected counts retain percent-d coercion.
                expected_trials,
                count,
            )
        expected = {state: count for state, count in expected_states.items() if count}
        if states != expected:
            # Retain the historical reason token for mismatched state evidence,
            # not as a synonym for legitimate PRUNED/FAIL attempts.
            return "study_db_trial_states:n_trials_diverged:expected=%r actual=%r" % (  # noqa: UP031  # Preserve dictionary repr and evaluation order in recorded refusal tokens.
                expected, states
            )
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if expected_imputer_fits is not None and "study_user_attributes" in tables:
            attrs = dict(connection.execute(
                "SELECT a.key,a.value_json FROM study_user_attributes a JOIN studies s ON a.study_id=s.study_id WHERE s.study_name=?", (study_name,)))
            if json.loads(attrs.get("batch_storage", "false")):
                fits = [json.loads(row[0]) for row in connection.execute(
                    "SELECT a.value_json FROM trial_user_attributes a JOIN trials t ON a.trial_id=t.trial_id JOIN studies s ON s.study_id=t.study_id WHERE s.study_name=? AND a.key='imputer_fit_calls'", (study_name,))]
                if any(type(value) is not int or value < 0 for value in fits) or sum(fits) != expected_imputer_fits:
                    return "study_db_imputer_count_mismatch"
        return None
    finally:
        connection.close()


def oracle_verdict(
    artifact: JsonObject,
    cell: Cell,
    *,
    preflight: bool,
    db_path: Path | None,
    study_name: str | None,
    campaign_id: str | None,
    campaign_trial_target: int,
    preflight_trial_target: int,
) -> tuple[str, str | None, dict]:
    """Return (status, reason, details) for one artifact payload.

    ``status`` is ``validated`` or ``failed_execution``; ``reason`` is None on
    accept and a machine-readable ``code:detail`` string on reject.
    """
    assess_hpo_model_result, claim_grade_cls = _load_oracle_deps()
    # Both targets come from campaign.json (D7): science.n_trials and
    # preflight.n_trials are the single sources of truth the cell planner
    # reads too, so the oracle and the cell can never drift apart.
    target = preflight_trial_target if preflight else campaign_trial_target
    details: dict = {"n_trials_target": target}

    def reject(reason: str) -> tuple[str, str, dict]:
        return "failed_execution", reason, details

    # Envelope / error-payload discrimination. An error payload can occupy the
    # exact path a success would use, so existence is never proof.
    if artifact.get("artifact_kind") == "hpo_error" or isinstance(
        artifact.get("error"), dict
    ):
        return reject("error_payload:%s" % artifact.get("artifact_kind"))  # noqa: UP031  # Raw artifact fields retain tuple-sensitive string conversion.
    hpo = artifact.get("hpo")
    if not isinstance(hpo, dict):
        return reject("hpo_missing")

    # Reject known stale parameters before legacy envelopes or missing space
    # metadata can hide the scientific reason for rejection.
    best_params = hpo.get("best_params")
    if isinstance(best_params, dict):
        stale = sorted(best_params.keys() & FORBIDDEN_BEST_PARAMS)
        if stale:
            return reject(f"stale_search_space:best_params stale={stale!r}")

    # attempted := n_trials_total only. Legacy n_trials is diagnostic context,
    # never a fallback count: even legacy n_trials == target must be rejected.
    n_total = hpo.get("n_trials_total")
    if not isinstance(n_total, int) or isinstance(n_total, bool):
        legacy = hpo.get("n_trials")
        context = ""
        if isinstance(legacy, int) and not isinstance(legacy, bool):
            context = " legacy_n_trials=%d%s%d" % (  # noqa: UP031  # Retain legacy count coercion and mixed-conversion evaluation order.
                legacy, "!=" if legacy != target else "==", target
            )
        return reject("trial_count:n_trials_total_missing:%r%s" % (n_total, context))  # noqa: UP031  # Raw values retain repr/string protocols in negative cases.
    details["n_trials_total"] = n_total
    if n_total != target:
        return reject("trial_count:n_trials_total:%d!=%d" % (n_total, target))  # noqa: UP031  # Public trial targets retain percent-d numeric coercion.

    if artifact.get("validation_status") != "complete":
        return reject(
            "validation_status:%r" % artifact.get("validation_status")  # noqa: UP031  # Raw artifact values retain tuple-sensitive repr semantics.
        )
    if artifact.get("final_eval") is not True:
        return reject("final_eval:%r" % artifact.get("final_eval"))  # noqa: UP031  # Raw artifact values retain tuple-sensitive repr semantics.
    if hpo.get("converged_early") is not False:
        return reject("converged_early:%r" % hpo.get("converged_early"))  # noqa: UP031  # Raw artifact values retain tuple-sensitive repr semantics.

    # Imputer fit-scope proof: cumulative fits must be positive, while the
    # per-invocation count (checked below) can legitimately be 0 on finalize.
    cumulative = hpo.get("imputer_fit_calls_cumulative")
    if not isinstance(cumulative, int) or isinstance(cumulative, bool):
        return reject("imputer_fit_calls_cumulative:missing_or_invalid:%r" % cumulative)  # noqa: UP031  # Invalid raw counters retain tuple-sensitive repr semantics.
    if cumulative <= 0:
        return reject("imputer_fit_calls_cumulative:%d" % cumulative)  # noqa: UP031  # Retain the existing counter conversion in the oracle reason.
    details["imputer_fit_calls_cumulative"] = cumulative

    foreign = hpo.get("n_trials_foreign_started_during_run")
    if foreign != 0:
        return reject("foreign_trials:%r" % foreign)  # noqa: UP031  # Raw foreign-trial values retain tuple-sensitive repr semantics.

    # MedianPruner is deliberate: pruning consumes attempts, not the failure
    # allowance. Runtime failures are tolerated up to the campaign limit of 5.
    n_failed = hpo.get("n_trials_failed")
    n_pruned = hpo.get("n_trials_pruned")
    if (
        not isinstance(n_failed, int) or isinstance(n_failed, bool) or n_failed < 0
        or not isinstance(n_pruned, int) or isinstance(n_pruned, bool) or n_pruned < 0
    ):
        return reject("trial_states:failed_or_pruned_missing_or_invalid")
    details["n_trials_failed"] = n_failed
    details["n_trials_pruned"] = n_pruned
    if n_failed > MAX_FAILED_TRIALS:
        return reject("failed_trials:n_trials_failed:%d>%d" % (n_failed, MAX_FAILED_TRIALS))  # noqa: UP031  # Preserve the oracle's numeric conversion contract.

    # Finalize authorization floor (D6): attempted := n_trials_total stays the
    # accounting definition, but a stale RUNNING row must never let a cell
    # finalize over fewer genuinely evaluated trials than the floor. The cell
    # planner refuses finalize on the same rule, so the two agree.
    n_complete = hpo.get("n_trials_complete")
    if not isinstance(n_complete, int) or isinstance(n_complete, bool) or n_complete < 0:
        return reject("trial_states:complete_missing_or_invalid")
    details["n_trials_complete"] = n_complete
    if n_complete < 1:
        return reject("complete_trials:%d<1" % n_complete)  # noqa: UP031  # Preserve the oracle's numeric conversion contract.
    evaluated = n_complete + n_pruned
    floor = MIN_EVALUATED_PREFLIGHT if preflight else science_trial_floor(target)
    details["n_trials_evaluated"] = evaluated
    details["evaluated_floor"] = floor
    if evaluated < floor:
        return reject("evaluated_trials:%d<%d" % (evaluated, floor))  # noqa: UP031  # Preserve the oracle's numeric conversion contract.

    if artifact.get("claim_grade") is not True:
        return reject("claim_grade:%r" % artifact.get("claim_grade"))  # noqa: UP031  # Raw claim grades retain tuple-sensitive repr semantics.
    if campaign_id is not None:
        observed_id = artifact.get("campaign_id")
        if observed_id is None and isinstance(artifact.get("campaign"), dict):
            observed_id = artifact["campaign"].get("campaign_id")
        if observed_id != campaign_id:
            return reject(
                "campaign_id_mismatch:expected=%s actual=%r" % (campaign_id, observed_id)  # noqa: UP031  # Retain public string/repr protocols and evaluation order.
            )

    # Full search-space identity: the declared space must be exactly the
    # sanitized allowlist for this model, its copied sha256 must match the
    # pinned value, and best_params must draw exactly those keys. This runs
    # before the claim assessment so a stale-space artifact is rejected for
    # the stale-space reason rather than a generic claim-incomplete one.
    space = hpo.get("search_space")
    if not isinstance(space, dict):
        return reject("search_space_missing")
    expected_keys = EXPECTED_SEARCH_SPACE_KEYS.get(cell.model)
    if expected_keys is None:
        return reject("unknown_model:%s" % cell.model)  # noqa: UP031  # Public Cell model values retain tuple-sensitive string conversion.
    space_keys = frozenset(space.keys())
    if space_keys != expected_keys:
        extra = sorted(space_keys - expected_keys)
        missing = sorted(expected_keys - space_keys)
        return reject(
            "stale_search_space:extra=%r missing=%r" % (extra, missing)  # noqa: UP031  # Preserve repr conversion/evaluation order in search-space refusals.
        )
    space_sha = hpo.get("search_space_sha256")
    if space_sha != _canonical_sha256(space):
        return reject("search_space_sha256_inconsistent:%r" % space_sha)  # noqa: UP031  # Raw digest values retain tuple-sensitive repr semantics.
    pinned_sha = EXPECTED_SEARCH_SPACE_SHA256.get(cell.model)
    if space_sha != pinned_sha:
        return reject(
            "search_space_sha256_mismatch:expected=%s actual=%r"  # noqa: UP031  # Retain mixed string/repr protocols and evaluation order.
            % (pinned_sha, space_sha)
        )
    best_params = hpo.get("best_params")
    if not isinstance(best_params, dict) or not best_params:
        return reject("best_params_missing")
    best_keys = frozenset(best_params.keys())
    if best_keys != expected_keys:
        stale = sorted(best_keys & FORBIDDEN_BEST_PARAMS)
        extra = sorted(best_keys - expected_keys)
        missing = sorted(expected_keys - best_keys)
        return reject(
            "stale_search_space:best_params stale=%r extra=%r missing=%r"  # noqa: UP031  # Retain repr conversion/evaluation order for malformed parameters.
            % (stale, extra, missing)
        )
    scheduler = best_params.get("scheduler")
    if scheduler in FORBIDDEN_SCHEDULER:
        return reject("forbidden_scheduler:%r" % scheduler)  # noqa: UP031  # Raw scheduler values retain tuple-sensitive repr semantics.
    for key, value in best_params.items():
        spec = space.get(key)
        if (isinstance(spec, dict) and isinstance(spec.get("choices"), list)
                and value not in spec["choices"]):
            return reject(
                "param_out_of_choices:%s=%r" % (key, value)  # noqa: UP031  # Retain arbitrary parameter string/repr conversion protocols.
            )

    # Claim-grade completeness via the pinned parser (best-trial linkage,
    # per-trial fold coverage, provenance, cv_aggregate, test/cv metrics).
    assessment = assess_hpo_model_result(artifact, dataset=cell.dataset)
    if not isinstance(assessment, claim_grade_cls):
        issues = getattr(assessment, "issues", ())
        first = issues[0] if issues else None
        code = getattr(first, "code", "incomplete")
        field = getattr(first, "field", "artifact")
        return reject("claim_incomplete:%s:%s" % (code, field))  # noqa: UP031  # Preserve returned string-subclass behavior across Python versions.

    n_declared = hpo.get("n_trials")
    if n_declared != n_total:
        return reject("n_trials_field:%r!=%d" % (n_declared, n_total))  # noqa: UP031  # Retain raw repr and numeric coercion in negative cases.
    trials = hpo.get("trials")
    if not isinstance(trials, list):
        return reject("trials_missing")
    if len(trials) != n_total:
        return reject("trials_len:%d!=%d" % (len(trials), n_total))  # noqa: UP031  # Preserve the oracle's numeric conversion contract.

    # Invocation requests do not define the campaign target. Science artifacts
    # come from the full-target invocation or zero-trial finalize; preflight
    # invocations request 2, 1, or 0.
    requested = hpo.get("n_trials_requested")
    if not isinstance(requested, int) or isinstance(requested, bool):
        return reject("n_trials_requested_missing:%r" % requested)  # noqa: UP031  # Raw requested counts retain tuple-sensitive repr semantics.
    details["n_trials_requested"] = requested
    allowed_requests = (0, 1, 2) if preflight else (0, campaign_trial_target)
    if requested not in allowed_requests:
        return reject("n_trials_requested:%d" % requested)  # noqa: UP031  # Preserve the oracle's numeric conversion contract.
    if requested == 0:
        # The finalize form runs zero trials over the complete study.
        existing = hpo.get("n_trials_existing_before_run")
        if existing != n_total:
            return reject(
                "finalize_existing:%r!=%d" % (existing, n_total)  # noqa: UP031  # Retain raw repr and numeric coercion in negative cases.
            )

    invocation = hpo.get("imputer_fit_calls")
    if not isinstance(invocation, int) or isinstance(invocation, bool) or invocation < 0:
        return reject("imputer_fit_calls:%r" % invocation)  # noqa: UP031  # Raw invocation counters retain tuple-sensitive repr semantics.
    if invocation > cumulative:
        return reject(
            "imputer_fit_calls_exceeds_cumulative:%d>%d" % (invocation, cumulative)  # noqa: UP031  # Preserve the oracle's numeric conversion contract.
        )

    # Distinct searched configurations: a re-seeded sampler on resume can
    # re-propose an evaluated vector, so the attempt budget can cover fewer
    # distinct configurations than n_trials_total.
    distinct = _distinct_params(trials)
    details["n_trials_distinct"] = distinct
    if distinct is None:
        return reject("n_trials_distinct_missing")
    distinct_floor = science_trial_floor(target)
    if not preflight and distinct < distinct_floor:
        return reject("n_trials_distinct:%d<%d" % (distinct, distinct_floor))  # noqa: UP031  # Preserve the oracle's numeric conversion contract.

    best_value = hpo.get("best_value")
    if not _finite(best_value):
        return reject("best_value:%r" % best_value)  # noqa: UP031  # Raw best values retain tuple-sensitive repr semantics.

    test_metrics = artifact.get("test_metrics")
    if not isinstance(test_metrics, dict):
        return reject("test_metrics_missing")
    for name in REQUIRED_TEST_METRICS:
        if not _finite(test_metrics.get(name)):
            return reject("test_metrics.%s:%r" % (name, test_metrics.get(name)))  # noqa: UP031  # Retain raw metric repr and field evaluation order.
    cv_aggregate = artifact.get("cv_aggregate")
    if not isinstance(cv_aggregate, dict):
        return reject("cv_aggregate_missing")
    for key in ("mae_mean", "mae_std"):
        if not _finite(cv_aggregate.get(key)):
            return reject("cv_aggregate.%s:%r" % (key, cv_aggregate.get(key)))  # noqa: UP031  # Retain raw aggregate repr and field evaluation order.

    split = artifact.get("split_metadata")
    if not isinstance(split, dict):
        return reject("split_metadata_missing")
    expected_split = {
        "input_window": INPUT_WINDOW,
        "horizon": HORIZON,
        "n_cv_folds": N_CV_FOLDS,
        "n_trial_folds": N_TRIAL_FOLDS,
    }
    for key, expected in expected_split.items():
        if split.get(key) != expected:
            return reject(
                "split_metadata.%s:expected=%r actual=%r"  # noqa: UP031  # Retain raw split repr and field evaluation order.
                % (key, expected, split.get(key))
            )

    if db_path is not None and study_name is not None:
        expected_states: dict[str, int] = {
            state: hpo["n_trials_" + field]
            for state, field in (
                ("COMPLETE", "complete"), ("PRUNED", "pruned"),
                ("FAIL", "failed"), ("RUNNING", "running"), ("WAITING", "waiting"),
            )
        }
        reason = _db_verdict(db_path, study_name, n_total, expected_states, cumulative)
        if reason is not None:
            return reject(reason)
        details["study_db_sha256"] = sha256_file(db_path)

    details["best_value"] = best_value
    details["best_params"] = best_params
    details["search_space_sha256"] = space_sha
    return "validated", None, details


def cmd_validate(
    bundle: Bundle,
    *,
    cell_index: int | None,
    preflight: bool,
    artifact_override: Path | None,
    db_override: Path | None,
    campaign_id_override: str | None,
) -> int:
    campaign_trial_target = bundle.campaign.n_trials
    raw_campaign = _read_json(bundle.evid / "campaign.json")
    if "batch" not in raw_campaign and campaign_trial_target != N_TRIALS_TARGET:
        raise ToolError(
            EXIT_INPUTS,
            "CAMPAIGN_TRIAL_TARGET campaign.science.n_trials:%d!=%d"  # noqa: UP031  # Retain public campaign target numeric coercion.
            % (campaign_trial_target, N_TRIALS_TARGET),
        )
    campaign_id = campaign_id_override or bundle.campaign.name
    if campaign_id is None and artifact_override is None:
        # An unbound campaign cannot resolve <campaign-id> study names.
        raise ToolError(
            EXIT_INPUTS,
            "CAMPAIGN_UNBOUND validate needs a bound campaign id or --campaign-id",
        )
    indices = (
        [cell_index] if cell_index is not None else list(range(len(bundle.cells)))
    )
    validator = {
        "module": "scripts/forecasting_hpo_sd2_launch/fhpo_tools.py",
        "module_sha256": _oracle_module_sha256(),
    }
    rejected = 0
    for index in indices:
        cell = bundle.cell(index)
        if artifact_override is not None:
            artifact_path = artifact_override
        elif preflight:
            artifact_path = bundle.preflight_artifact(cell)
        else:
            artifact_path = bundle.canonical_artifact(cell)
        if artifact_override is not None:
            # Standalone mode checks the DB only when one is supplied.
            db_path = db_override
        elif preflight:
            db_path = bundle.preflight_study_db(cell)
        else:
            db_path = bundle.study_db(cell)
        study_name = (
            cell.study_name.replace("<campaign-id>", campaign_id)
            if campaign_id is not None
            else None
        )
        verdict_path = (
            bundle.preflight_validated(index) if preflight else bundle.validated(index)
        )
        status: Status
        reason: str | None
        details: dict = {}
        artifact_sha256: str | None = None
        if not artifact_path.is_file():
            status, reason = "not_terminal", "artifact_missing:%s" % artifact_path  # noqa: UP031  # Retain path string conversion in recorded verdicts.
        else:
            artifact_sha256 = sha256_file(artifact_path)
            try:
                artifact = _read_json(artifact_path)
            except ToolError as error:
                status, reason = "failed_execution", "artifact_unreadable:%s" % error.message  # noqa: UP031  # Retain exception-message string protocol in recorded verdicts.
            else:
                status, reason, details = oracle_verdict(
                    artifact,
                    cell,
                    preflight=preflight,
                    db_path=db_path,
                    study_name=study_name,
                    campaign_id=campaign_id,
                    campaign_trial_target=campaign_trial_target,
                    preflight_trial_target=bundle.campaign.preflight_trials,
                )
        receipts = bundle.receipts_for(index, preflight=preflight)
        for _, _, receipt_path in receipts:
            check_batch_receipt(_read_json(receipt_path), bundle.evid)
        payload = {
            "schema": VALIDATED_SCHEMA,
            "mode": "preflight" if preflight else "science",
            "cell_id": cell.cell_id,
            "array_index": index,
            "status": status,
            "reason": reason,
            "artifact_path": str(artifact_path),
            "artifact_sha256": artifact_sha256,
            "study_db_path": str(db_path) if db_path is not None else None,
            "receipts_seen": len(receipts),
            "source_commit": _latest_commit(bundle, index, preflight=preflight),
            "campaign": campaign_id,
            "validator": validator,
            "details": details,
            "utc": _utc_now(),
        }
        _write_json(verdict_path, payload)
        if status != "validated":
            rejected += 1
        print(
            "VALIDATE cell=%02d mode=%s status=%s%s"  # noqa: UP031  # Retain mixed numeric/string conversion and evaluation order in CLI output.
            % (index, "preflight" if preflight else "science", status,
               (" reason=" + reason) if reason else "")
        )
    print(f"VALIDATE_SUMMARY validated={len(indices) - rejected:d} rejected={rejected:d}")
    return 0


def _latest_commit(bundle: Bundle, index: int, *, preflight: bool) -> str | None:
    for _chunk, _attempt, path in reversed(bundle.receipts_for(index, preflight=preflight)):
        commit = _opt_str(_read_json(path), "compute_commit")
        if commit is not None:
            return commit
    return None


# -------------------------------------------------------------- failed indices


def _receipt_disposition(path: Path) -> str | None:
    row = _read_json(path)
    check_batch_receipt(row, path.parent.parent)
    return _opt_str(row, "disposition")


def cmd_failed_indices(
    bundle: Bundle, stage_label: str, chunk: int, write_authorization: bool
) -> int:
    stage = bundle.stage(stage_label)
    ceiling = (
        bundle.campaign.max_chunk_preflight
        if stage_label == "s0"
        else bundle.campaign.max_chunk
    )
    if not 1 <= chunk <= ceiling:
        raise ToolError(EXIT_EVIDENCE, "CHUNK_RANGE %d" % chunk)  # noqa: UP031  # Public chunk values retain percent-d numeric coercion.
    preflight = stage_label == "s0"
    retry: list = []
    resubmit: list = []
    exhausted: list = []
    terminal: list = []
    missing: list = []
    reasons: dict = {}
    for index in stage.indices:
        latest: tuple[int, Path] | None = None
        for attempt in range(1, bundle.campaign.max_attempts + 1):
            path = (
                bundle.preflight_receipt(index, chunk, attempt)
                if preflight
                else bundle.receipt(index, chunk, attempt)
            )
            if path.is_file():
                latest = (attempt, path)
        if latest is None:
            missing.append(index)
            continue
        attempt, path = latest
        disposition = _receipt_disposition(path)
        if disposition in bundle.campaign.retry_dispositions:
            if attempt < bundle.campaign.max_attempts:
                retry.append(index)
                reasons[str(index)] = "batch:%s" % disposition  # noqa: UP031  # Raw receipt dispositions retain tuple-sensitive string conversion.
            else:
                exhausted.append(index)
                reasons[str(index)] = "attempts_exhausted:%s" % disposition  # noqa: UP031  # Raw receipt dispositions retain tuple-sensitive string conversion.
        elif disposition in bundle.campaign.resubmit_dispositions:
            resubmit.append(index)
            reasons[str(index)] = "resubmit:%s" % disposition  # noqa: UP031  # Raw receipt dispositions retain tuple-sensitive string conversion.
        elif disposition == "artifact_ready":
            terminal.append(index)
        elif disposition in TERMINAL_DISPOSITIONS:
            # finalize_blocked / STUDY_STATE_LOST / failed_setup are
            # terminal: they land in exhausted, but labelled as the known
            # terminal states they are, never as an unexpected receipt.
            exhausted.append(index)
            reasons[str(index)] = "terminal:%s" % disposition  # noqa: UP031  # Raw receipt dispositions retain tuple-sensitive string conversion.
        else:
            exhausted.append(index)
            reasons[str(index)] = "unexpected_disposition:%s" % (
                disposition or "none"
            )
    result = {
        "stage": stage_label,
        "chunk": chunk,
        "retry": retry,
        "resubmit": resubmit,
        "exhausted": exhausted,
        "terminal": terminal,
        "missing": missing,
        "reasons": reasons,
    }
    if write_authorization:
        payload = {
            "schema": RETRY_AUTHORIZATION_SCHEMA,
            "campaign": bundle.campaign.name,
            "stage": stage_label,
            "chunk": chunk,
            "indices": retry,
            "resubmit_indices": resubmit,
            "reasons": reasons,
            "utc": _utc_now(),
        }
        _write_json(
            bundle.evid
            / "retry"
            / ("%s-chunk-%02d.retry-authorization.json" % (stage_label, chunk)),  # noqa: UP031  # Public labels/chunks retain string protocol and numeric coercion.
            payload,
        )
    print(json.dumps(result, sort_keys=True))
    return 0


# --------------------------------------------------------------------- budget


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    ordered = sorted(float(v) for v in values if _finite(v))
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    rank = fraction * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _cell_timing(bundle: Bundle, cell: Cell) -> dict:
    """Measured timing evidence for one cell from every fetched artifact.

    Per-trial fit samples pool pre-flight and science artifacts (same
    trial_folds); final_eval_s and overhead take the max observed so a
    no-final-eval chunk cannot under-project.
    """
    fits: list = []
    final_eval_s = 0.0
    overhead_s = 0.0
    attempted = 0
    paths = [bundle.canonical_artifact(cell), bundle.preflight_artifact(cell)]
    paths.extend(bundle.chunk_artifacts(cell))
    for path in paths:
        if not path.is_file():
            continue
        try:
            artifact = _read_json(path)
        except ToolError:
            continue
        timing = artifact.get("timing")
        if isinstance(timing, dict):
            for value in timing.get("trial_fit_s") or []:
                if _finite(value):
                    fits.append(float(value))
            final_eval_s = max(final_eval_s, float(timing.get("final_eval_s") or 0.0))
            overhead_s = max(
                overhead_s,
                float(timing.get("setup_s") or 0.0)
                + float(timing.get("dataset_build_s") or 0.0),
            )
        hpo = artifact.get("hpo")
        # Only science artifacts advance the science study's attempted count;
        # the pre-flight DB is a separate namespace with its own 2-3 trials.
        if path != bundle.preflight_artifact(cell) and isinstance(hpo, dict):
            total = hpo.get("n_trials_total")
            if isinstance(total, int) and not isinstance(total, bool):
                attempted = max(attempted, total)
    return {
        "fits": fits,
        "final_eval_s": final_eval_s,
        "overhead_s": overhead_s,
        "attempted": attempted,
    }


def _project_cell_seconds(timing: dict, fraction: float, walltime_s: int,
                          target: int = N_TRIALS_TARGET) -> float | None:
    fit = _percentile(timing["fits"], fraction)
    if fit is None:
        return None
    remaining = max(0, target - timing["attempted"])
    work_s = fit * remaining * N_TRIAL_FOLDS + timing["final_eval_s"]
    jobs = max(1, math.ceil(work_s / walltime_s))
    return work_s + timing["overhead_s"] * jobs


def _validated_status(bundle: Bundle, index: int, *, preflight: bool = False) -> str | None:
    path = (
        bundle.preflight_validated(index) if preflight else bundle.validated(index)
    )
    if not path.is_file():
        return None
    return _opt_str(_read_json(path), "status")


def cmd_go(bundle: Bundle, stage_number: int) -> int:
    decided = _utc_now()
    consumed, hashes = consumed_hours(bundle)
    validated = [
        cell.array_index
        for cell in bundle.cells
        if _validated_status(bundle, cell.array_index) == "validated"
    ]
    pending: list = []
    reason: str | None = None
    overrun: dict | None = None
    projected_p50_s = 0.0
    projected_p90_s = 0.0
    per_cell: dict = {}

    stage_labels = {stage.label for stage in bundle.campaign.stages}
    if "s%d" % stage_number not in stage_labels:  # noqa: UP031  # Public stage numbers retain percent-d numeric coercion.
        raise ToolError(
            EXIT_EVIDENCE,
            "UNKNOWN_STAGE s%d is not a stage of this campaign" % stage_number,  # noqa: UP031  # Preserve the same public stage coercion in refusal messages.
        )
    if stage_number == 0:
        receipt_path = bundle.evid / "staging-receipt.json"
        staging_ok = False
        if receipt_path.is_file():
            receipt = _read_json(receipt_path)
            staging_ok = (
                receipt.get("schema") == "fhpo-staging-v1"
                and receipt.get("optuna_dir_writable") is True
                and receipt.get("commit") == bundle.campaign.compute_commit
                and receipt.get("sif_sha256") == SIF_SHA256
            )
        science_dbs = [
            cell.array_index
            for cell in bundle.cells
            if bundle.study_db(cell).exists()
        ]
        if not staging_ok:
            decision, reason = "NO_GO", "STAGING_NOT_VERIFIED"
        elif science_dbs:
            decision, reason = "NO_GO", "SCIENCE_NAMESPACE_DIRTY"
            pending = science_dbs
        else:
            decision, reason = "GO", "STAGING_VERIFIED"
    else:
        # Required validated set: every science stage before this one, plus
        # (for stage 1) a validated pre-flight for every cell the pre-flight
        # stage covers. Cells outside s0's array are never preflighted, so
        # requiring all eight would deadlock a scoped campaign.
        required: list = []
        for stage in bundle.campaign.stages:
            if stage.label == "s0":
                continue
            number = int(stage.label[1:])
            if number < stage_number:
                required.extend(stage.indices)
        pending = [index for index in required if index not in validated]
        if stage_number == 1:
            preflight_pending = [
                index
                for index in bundle.stage("s0").indices
                if _validated_status(bundle, index, preflight=True)
                != "validated"
            ]
            if preflight_pending:
                decision, reason = "NO_GO", "PREFLIGHT_NOT_VALIDATED"
                pending = sorted(set(pending) | set(preflight_pending))
        if reason is None:
            if pending:
                decision, reason = "NO_GO", "NOT_TERMINAL"
            else:
                # The projection covers only cells this campaign can still
                # schedule: science-stage cells minus declared expected
                # refusals. Excluded cells never produce timing evidence, so
                # projecting them would be a permanent MEASUREMENT_MISSING.
                science_scope = {
                    index
                    for stage in bundle.campaign.stages
                    if stage.label != "s0"
                    for index in stage.indices
                }
                unmeasured: list = []
                for cell in bundle.cells:
                    if cell.array_index not in science_scope:
                        continue
                    if cell.array_index in validated:
                        continue
                    if cell.array_index in bundle.campaign.expected_refusals:
                        continue
                    timing = _cell_timing(bundle, cell)
                    p50 = _project_cell_seconds(
                        timing, 0.50, bundle.campaign.walltime_s, bundle.campaign.n_trials
                    )
                    p90 = _project_cell_seconds(
                        timing, 0.90, bundle.campaign.walltime_s, bundle.campaign.n_trials
                    )
                    if p50 is None or p90 is None:
                        unmeasured.append(cell.array_index)
                        continue
                    projected_p50_s += p50
                    projected_p90_s += p90
                    per_cell["%02d" % cell.array_index] = {  # noqa: UP031  # Public Cell indices retain numeric coercion and serialized zero padding.
                        "attempted": timing["attempted"],
                        "fit_samples": len(timing["fits"]),
                        "projected_hours_p50": round(p50 / 3600.0, 3),
                        "projected_hours_p90": round(p90 / 3600.0, 3),
                    }
                if unmeasured:
                    decision, reason = "NO_GO", "MEASUREMENT_MISSING"
                    pending = unmeasured
                else:
                    projected_p90 = projected_p90_s / 3600.0
                    total_p90 = (
                        consumed + projected_p90 + bundle.campaign.retry_reserve_hours
                    )
                    if total_p90 > bundle.campaign.gate_hours:
                        if bundle.campaign.halt_on_exceed:
                            decision, reason = "NO_GO", "BUDGET_EXCEEDED"
                        else:
                            authorization = (
                                bundle.campaign.budget_override_reason
                                or "user authorized overrun 2026-09-16"
                            )
                            decision, reason = "GO", "BUDGET_OVERRUN_AUTHORIZED"
                            overrun = {
                                "projected_hours_p90": round(projected_p90, 3),
                                "gate_hours": bundle.campaign.gate_hours,
                                "total_hours_with_reserve": round(total_p90, 3),
                                "authorization": authorization,
                                "statement": (
                                    "projected %.3f GPU-hours plus %.3f reserve "  # noqa: UP031  # Retain floating coercion, authorization string protocol and evaluation order.
                                    "exceeds the %.3f GPU-hour gate; overrun "
                                    "authorized: %s"
                                    % (
                                        projected_p90,
                                        bundle.campaign.retry_reserve_hours,
                                        bundle.campaign.gate_hours,
                                        authorization,
                                    )
                                ),
                            }
                    else:
                        decision, reason = "GO", "BUDGET_OK"
    projected_p50 = projected_p50_s / 3600.0
    projected_p90 = projected_p90_s / 3600.0

    payload = {
        "schema": GO_SCHEMA,
        "campaign": bundle.campaign.name,
        "stage": stage_number,
        "decided_utc": decided,
        "decision": decision,
        "reason": reason,
        "gate_hours": bundle.campaign.gate_hours,
        "retry_reserve_hours": bundle.campaign.retry_reserve_hours,
        "consumed_hours": round(consumed, 3),
        "projected_hours": round(projected_p90, 3),
        "projected_hours_p50": round(projected_p50, 3),
        "projected_hours_p90": round(projected_p90, 3),
        "total_hours": round(consumed + projected_p90, 3),
        "total_hours_with_reserve": round(
            consumed + projected_p90 + bundle.campaign.retry_reserve_hours, 3
        ),
        "overrun": overrun,
        "per_cell": per_cell,
        "terminal_cells": sorted(validated),
        "validated_cells": sorted(validated),
        "pending_cells": sorted(pending),
        "science_scope_cells": sorted(
            index
            for stage in bundle.campaign.stages
            if stage.label != "s0"
            for index in stage.indices
        ),
        "expected_refusals": sorted(bundle.campaign.expected_refusals),
        "accounting_sha256s": hashes,
    }
    go_path = bundle.evid / ("GO-stage-%d.json" % stage_number)  # noqa: UP031  # Public stage values retain percent-d coercion in artifact names.
    if decision == "GO":
        _write_json(go_path, payload)
        print("GO stage=%d reason=%s total=%.3f" % (stage_number, reason, consumed + projected_p90))  # noqa: UP031  # Preserve mixed numeric/string conversion and evaluation order.
        if overrun is not None:
            print("OVERRUN %s" % overrun["statement"])  # noqa: UP031  # Retain statement string protocol in CLI output.
        return 0
    _write_json(bundle.evid / ("NO_GO-stage-%d.json" % stage_number), payload)  # noqa: UP031  # Public stage values retain percent-d coercion in artifact names.
    if go_path.exists():
        # A stale snapshot must never leave a stage authorization in place.
        go_path.replace(bundle.evid / ("superseded-GO-stage-%d.json" % stage_number))  # noqa: UP031  # Public stage values retain percent-d coercion in artifact names.
    print("NO_GO stage=%d reason=%s" % (stage_number, reason))  # noqa: UP031  # Preserve public numeric/string conversion in CLI output.
    return EXIT_NO_GO


# ---------------------------------------------------------------------- close


def cmd_close_pre_campaign(evid: Path, stop_reason: str, stopping_todo: int) -> int:
    """Record a Tier-A stop without manufacturing campaign deliverables."""
    stop_path = evid / "pre-campaign" / "STOP.json"
    produced = {
        str(path.relative_to(evid)) for path in evid.rglob("*") if path.is_file()
    }
    produced.add("pre-campaign/STOP.json")
    _write_json(stop_path, {
        "schema": "fhpo-pre-campaign-stop-v1",
        "tier": "A",
        "campaign": None,
        "stop_code": stop_reason,
        "stop_reason": stop_reason,
        "stopping_todo": stopping_todo,
        "produced": sorted(produced),
        "not_produced": [
            name for name in (
                "campaign.json", "manifest.json", "classification.json",
                "matrix.csv", "MANIFEST.sha256",
            ) if not (evid / name).exists()
        ],
        "campaign_bundle_created": False,
        "utc": _utc_now(),
    })
    print("CLOSE tier=A stop=%s stopping_todo=%d note=%s" % (  # noqa: UP031  # Preserve public stop/path protocols, numeric coercion and evaluation order.
        stop_reason, stopping_todo, stop_path
    ))
    return 0


def _journal_rows(path: Path) -> list:
    if not path.is_file():
        return []
    rows: list = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ToolError(
                EXIT_EVIDENCE, "INVALID_JSON %s:%d: %s" % (path, number, error)  # noqa: UP031  # Retain path/error protocols and mixed-conversion refusal behavior.
            ) from error
        if not isinstance(value, dict):
            raise ToolError(EXIT_EVIDENCE, "NOT_A_JSON_OBJECT %s:%d" % (path, number))  # noqa: UP031  # Retain path protocol and mixed-conversion refusal behavior.
        rows.append(value)
    return rows


def _noninterference(bundle: Bundle, journal: Sequence) -> list:
    """Failed non-interference checks (empty == passed). Scope: journalled
    argv, submission output, and launcher shell scripts only."""
    failures: list = []
    for row in journal:
        argv = row.get("argv")
        tokens = (
            [token for token in argv if isinstance(token, str)]
            if isinstance(argv, list)
            else []
        )
        for token in tokens:
            for pattern in _INTERFERENCE_PATTERNS:
                if pattern.search(token):
                    failures.append("journal_argv:%s" % token)  # noqa: UP031  # String subclasses retain their existing conversion in audit findings.
    submissions = bundle.evid / "submissions"
    if submissions.is_dir():
        for path in sorted(submissions.glob("*.sbatch.std*")):
            text = path.read_text(encoding="utf-8", errors="replace")
            for pattern in _INTERFERENCE_PATTERNS:
                if pattern.search(text):
                    failures.append("%s:%s" % (path.name, pattern.pattern))  # noqa: UP031  # Preserve audit path/pattern conversion and evaluation order.
    for path in sorted(LAUNCH_DIR.glob("*.sh")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in _INTERFERENCE_PATTERNS:
            if pattern.search(text):
                failures.append("%s:%s" % (path.name, pattern.pattern))  # noqa: UP031  # Preserve audit path/pattern conversion and evaluation order.
    return sorted(set(failures))


# ------------------------------------------------------- cell closure status

# Cell-level closure outcomes. A scoped campaign distinguishes cells that
# were attempted and rejected from cells that were never scheduled (excluded
# as infeasible) and cells kept in the array only to document a refusal.
CELL_STATUSES: Final = (
    "accepted_with_artifact",
    "attempted_but_rejected",
    "expected_refusal",
    "excluded_infeasible",
    "attempted_open",
    "not_attempted",
)

# Terminal receipt dispositions: no resubmission can change the outcome.
# finalize_blocked (exit 74, D6) is deliberately distinct from the
# resubmittable chunk_exhausted; STUDY_STATE_LOST (exit 74) is likewise
# terminal. failed_setup is terminal in practice (a setup defect repeats).
TERMINAL_DISPOSITIONS: Final = frozenset(
    {"finalize_blocked", "STUDY_STATE_LOST", "failed_setup"}
)


def _study_counts(db_path: Path, study_name: str) -> dict | None:
    """Five-state trial counts for one study DB, or None when untrusted.

    Read-only; mirrors the cell planner's study_trial_counts. A missing,
    unopenable, or integrity-failing DB returns None (unknown), never a
    fabricated zero.
    """
    if not db_path.is_file():
        return None
    try:
        connection = sqlite3.connect(
            f"file:{_uri_quote(str(db_path))!s}?mode=ro", uri=True
        )
    except sqlite3.Error:
        return None
    try:
        try:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()
        except sqlite3.Error:
            return None
        if not integrity or integrity[0] != "ok":
            return None
        try:
            rows = connection.execute(
                "SELECT t.state, COUNT(*) FROM trials t JOIN studies s "
                "ON t.study_id = s.study_id WHERE s.study_name = ? "
                "GROUP BY t.state",
                (study_name,),
            ).fetchall()
        except sqlite3.Error:
            return None
    finally:
        connection.close()
    counts = {"total": 0, "complete": 0, "pruned": 0, "failed": 0,
              "running": 0, "waiting": 0}
    names = {"COMPLETE": "complete", "PRUNED": "pruned", "FAIL": "failed",
             "RUNNING": "running", "WAITING": "waiting"}
    for state, number in rows:
        key = names.get(state)
        if key is not None:
            counts[key] += int(number)
            counts["total"] += int(number)
    return counts


def _receipt_summaries(bundle: Bundle, index: int) -> list:
    """Every fetched receipt for a cell, both namespaces, chunk-sorted.

    Each summary carries the fields closure reporting needs: disposition,
    exit code, chunk role (D11), plan reason (NO_TRIAL_FITS /
    FINALIZE_NO_WALLTIME / finalize_blocked reasons), and the five-state
    trial counts so the per-chunk progression of attempted (n_trials_total)
    and COMPLETE can be verified for resume monotonicity.
    """
    found: list = []
    for namespace, preflight in (("science", False), ("preflight", True)):
        for chunk, attempt, path in bundle.receipts_for(
            index, preflight=preflight
        ):
            try:
                receipt = _read_json(path)
            except ToolError:
                found.append({
                    "namespace": namespace, "chunk": chunk,
                    "attempt": attempt, "path": str(path),
                    "unreadable": True,
                })
                continue
            found.append({
                "namespace": namespace,
                "chunk": chunk,
                "attempt": attempt,
                "path": str(path),
                "disposition": _opt_str(receipt, "disposition"),
                "exit_code": _opt_int(receipt, "exit_code"),
                "chunk_role": _opt_str(receipt, "chunk_role"),
                "plan_reason": _opt_str(receipt, "plan_reason"),
                "final_eval": receipt.get("final_eval"),
                "n_trials_total": _opt_int(receipt, "n_trials_total"),
                "n_trials_complete": _opt_int(receipt, "n_trials_complete"),
                "n_trials_pruned": _opt_int(receipt, "n_trials_pruned"),
                "n_trials_failed": _opt_int(receipt, "n_trials_failed"),
                "n_trials_running": _opt_int(receipt, "n_trials_running"),
                "n_trials_waiting": _opt_int(receipt, "n_trials_waiting"),
                "n_trials_distinct": _opt_int(receipt, "n_trials_distinct"),
                "compute_commit": _opt_str(receipt, "compute_commit"),
                "artifact_sha256": _opt_str(receipt, "artifact_sha256"),
            })
    found.sort(
        key=lambda row: (
            0 if row["namespace"] == "preflight" else 1,
            row["chunk"],
            row["attempt"],
        )
    )
    return found


def _chunk_progression(summaries: Sequence) -> dict:
    """Per-namespace, per-chunk progression of attempted and COMPLETE.

    attempted := n_trials_total stays the accounting definition; COMPLETE is
    reported separately so a stale RUNNING row never reads as completed
    work. Monotonicity is reported, not judged: attempted must never
    regress across chunk indices (the state guard enforces it), and
    COMPLETE strictly increasing per chunk is the resume proof the
    orchestrator pre-registered.
    """
    progression: dict = {}
    for namespace in ("preflight", "science"):
        rows = [s for s in summaries
                if s["namespace"] == namespace and not s.get("unreadable")]
        by_chunk: dict = {}
        for row in rows:
            by_chunk[row["chunk"]] = row  # later attempt wins
        series = [
            {
                "chunk": row["chunk"],
                "attempt": row["attempt"],
                "n_trials_total": row["n_trials_total"],
                "n_trials_complete": row["n_trials_complete"],
                "n_trials_running": row["n_trials_running"],
                "disposition": row["disposition"],
                "chunk_role": row["chunk_role"],
            }
            for _chunk, row in sorted(by_chunk.items())
        ]
        totals = [row["n_trials_total"] for row in series
                  if row["n_trials_total"] is not None]
        completes = [row["n_trials_complete"] for row in series
                     if row["n_trials_complete"] is not None]
        progression[namespace] = {
            "chunks": series,
            "attempted_monotonic": all(
                later >= earlier for earlier, later in zip(totals, totals[1:])  # noqa: RUF007  # itertools.pairwise is unavailable on supported Python 3.9 hosts.
            ),
            "complete_monotonic": all(
                later >= earlier
                for earlier, later in zip(completes, completes[1:])  # noqa: RUF007  # itertools.pairwise is unavailable on supported Python 3.9 hosts.
            ),
            "complete_strictly_increasing": all(
                later > earlier
                for earlier, later in zip(completes, completes[1:])  # noqa: RUF007  # itertools.pairwise is unavailable on supported Python 3.9 hosts.
            ),
        }
    return progression


def _scope_declared(scope: Mapping, index: int) -> tuple[str, dict | None]:
    """(declared, entry) for a cell: excluded_infeasible | expected_refusal
    | none, with the scope block's per-cell reason/evidence entry."""
    if not isinstance(scope, dict):
        return "none", None
    key = str(index)
    excluded = scope.get("excluded_cells")
    if isinstance(excluded, dict) and isinstance(excluded.get(key), dict):
        return "excluded_infeasible", excluded[key]
    refusals = scope.get("expected_refusals")
    if isinstance(refusals, dict) and isinstance(refusals.get(key), dict):
        return "expected_refusal", refusals[key]
    return "none", None


def cell_closure_status(bundle: Bundle, index: int) -> dict:
    """Classify one cell's closure outcome from receipts, verdicts, scope.

    Observed evidence always outranks the declared scope: an excluded cell
    that somehow produced receipts is reported by what it did, with
    scope_consistent="violated", never silently relabelled. A declared
    expected refusal becomes status "expected_refusal" only once a
    NO_TRIAL_FITS (or finalize_blocked) receipt is observed; before that it
    is honestly "attempted_open"/"not_attempted" with
    scope_consistent="unresolved".
    """
    cell = bundle.cell(index)
    declared, scope_entry = _scope_declared(bundle.campaign.scope, index)
    summaries = _receipt_summaries(bundle, index)
    receipts = [s for s in summaries if not s.get("unreadable")]
    unreadable = len(summaries) - len(receipts)
    science_receipts = [s for s in receipts if s["namespace"] == "science"]
    preflight_receipts = [s for s in receipts
                          if s["namespace"] == "preflight"]
    latest = science_receipts[-1] if science_receipts else (
        preflight_receipts[-1] if preflight_receipts else None
    )
    latest_disp = latest["disposition"] if latest else None
    latest_reason = latest["plan_reason"] if latest else None

    science_verdict = _validated_status(bundle, index)
    preflight_verdict = _validated_status(bundle, index, preflight=True)
    science_reason = None
    verdict_path = bundle.validated(index)
    if verdict_path.is_file():
        science_reason = _opt_str(_read_json(verdict_path), "reason")
    artifact_path = bundle.canonical_artifact(cell)
    artifact_present = artifact_path.is_file()
    artifact_hpo: dict = {}
    if artifact_present:
        try:
            artifact = _read_json(artifact_path)
        except ToolError:
            artifact = {}
        if isinstance(artifact.get("hpo"), dict):
            artifact_hpo = artifact["hpo"]

    refusal_observed = any(
        s["disposition"] == "chunk_exhausted"
        and s["plan_reason"] == "NO_TRIAL_FITS"
        for s in receipts
    ) or any(s["disposition"] == "finalize_blocked" for s in receipts)

    ceiling = (
        bundle.campaign.max_chunk
        if latest and latest["namespace"] == "science"
        else bundle.campaign.max_chunk_preflight
    )
    ceiling_reached = bool(latest) and latest["chunk"] >= ceiling
    attempts_exhausted = (
        latest is not None
        and latest_disp in bundle.campaign.retry_dispositions
        and latest["attempt"] >= bundle.campaign.max_attempts
    )

    anomalies: list = []
    if unreadable:
        anomalies.append("unreadable_receipts:%d" % unreadable)
    if science_verdict == "validated" and not artifact_present:
        anomalies.append("validated_verdict_without_artifact")
    if (
        latest_disp == "artifact_ready"
        and latest.get("final_eval") is True
        and science_verdict != "validated"
    ):
        # A finalize artifact exists but the oracle has not accepted it:
        # validation pending or rejected. Worth flagging; a trial chunk's
        # diagnostic artifact_ready mid-flight is normal, not anomalous.
        anomalies.append("finalize_artifact_without_validated_verdict")

    if science_verdict == "validated" and artifact_present:
        status = "accepted_with_artifact"
        terminal = True
        reason = "oracle ACCEPT: validated canonical artifact"
    elif science_verdict == "failed_execution":
        status = "attempted_but_rejected"
        terminal = True
        reason = "oracle REJECT: %s" % (science_reason or "no reason recorded")
    elif preflight_verdict == "failed_execution" and not science_receipts:
        # The pre-flight oracle rejected this cell's artifact; the cell
        # cannot reach science. Reported as rejected, not as still open.
        status = "attempted_but_rejected"
        terminal = True
        reason = "preflight oracle REJECT: %s" % (
            _opt_str(_read_json(bundle.preflight_validated(index)), "reason")
            or "no reason recorded"
        )
    elif latest_disp == "artifact_ready":
        # The cell produced an artifact but the oracle has not accepted it:
        # either validation is still pending or a trial chunk's diagnostic
        # artifact is the last receipt. Open, not rejected - the oracle has
        # not spoken.
        status = "attempted_open"
        terminal = False
        reason = (
            "artifact_ready, oracle verdict %s"
            % (science_verdict or "absent")
        )
    elif latest_disp in TERMINAL_DISPOSITIONS:
        status = "attempted_but_rejected"
        terminal = True
        reason = "%s%s (terminal, exit %s)" % (  # noqa: UP031  # Raw receipt fields retain string protocols and evaluation order.
            latest_disp,
            " %s" % latest_reason if latest_reason else "",  # noqa: UP031  # Preserve tuple-sensitive raw receipt reason conversion.
            latest["exit_code"],
        )
    elif declared == "expected_refusal" and refusal_observed:
        status = "expected_refusal"
        terminal = True
        reason = (
            "declared expected refusal observed: %s"
            % (latest_reason or "NO_TRIAL_FITS")
        )
    elif attempts_exhausted or ceiling_reached:
        status = "attempted_but_rejected"
        terminal = True
        reason = "%s%s (%s)" % (  # noqa: UP031  # Raw receipt fields retain string protocols and evaluation order.
            latest_disp or "no_receipt",
            " %s" % latest_reason if latest_reason else "",  # noqa: UP031  # Preserve tuple-sensitive raw receipt reason conversion.
            "attempts exhausted" if attempts_exhausted
            else "derived chunk ceiling reached",
        )
    elif receipts:
        status = "attempted_open"
        terminal = False
        reason = "%s%s" % (  # noqa: UP031  # Raw receipt fields retain string protocols and evaluation order.
            latest_disp or "receipt without disposition",
            " %s" % latest_reason if latest_reason else "",  # noqa: UP031  # Preserve tuple-sensitive raw receipt reason conversion.
        )
    elif declared == "excluded_infeasible":
        status = "excluded_infeasible"
        terminal = True
        reason = (
            scope_entry.get("reason")
            if isinstance(scope_entry, dict)
            else None
        ) or "declared excluded in campaign scope"
    else:
        status = "not_attempted"
        terminal = False
        reason = (
            "declared expected refusal, no refusal receipt observed"
            if declared == "expected_refusal"
            else "no receipts, no verdict"
        )

    if declared == "excluded_infeasible":
        scope_consistent = (
            "consistent" if status == "excluded_infeasible" else "violated"
        )
    elif declared == "expected_refusal":
        if refusal_observed:
            scope_consistent = "consistent"
        elif status in ("attempted_open", "not_attempted"):
            scope_consistent = "unresolved"
        else:
            scope_consistent = "violated"
    else:
        scope_consistent = "n/a"

    progression = _chunk_progression(summaries)
    study_name = cell.study_name.replace(
        "<campaign-id>", bundle.campaign.name or "<campaign-id>"
    )
    db_counts = {
        "science": _study_counts(bundle.study_db(cell), study_name),
        "preflight": _study_counts(
            bundle.preflight_study_db(cell), study_name
        ),
    }
    db_consistent: bool | None = None
    if latest is not None:
        counts = db_counts.get(latest["namespace"])
        if counts is not None and latest["n_trials_total"] is not None:
            db_consistent = (
                counts["total"] == latest["n_trials_total"]
                and counts["complete"] == latest["n_trials_complete"]
                and counts["running"] == latest["n_trials_running"]
            )
            if db_consistent is False:
                anomalies.append("study_db_counts_diverge_from_receipt")

    return {
        "array_index": index,
        "cell_id": cell.cell_id,
        "model": cell.model,
        "dataset": cell.dataset,
        "scenario": cell.scenario,
        "horizon": cell.horizon,
        "preprocessing_profile": cell.preprocessing_profile,
        "evaluation_track": cell.evaluation_track,
        "manifest_stage": cell.stage,
        "status": status,
        "terminal": terminal,
        "reason": reason,
        "declared_scope": declared,
        "scope_reason": (
            scope_entry.get("reason")
            if isinstance(scope_entry, dict)
            else None
        ),
        "scope_evidence": (
            scope_entry.get("evidence")
            if isinstance(scope_entry, dict)
            else None
        ),
        "scope_consistent": scope_consistent,
        "science_verdict": science_verdict,
        "science_verdict_reason": science_reason,
        "preflight_verdict": preflight_verdict,
        "latest_disposition": latest_disp,
        "latest_plan_reason": latest_reason,
        "latest_exit_code": latest["exit_code"] if latest else None,
        "latest_chunk_role": latest["chunk_role"] if latest else None,
        # attempted := n_trials_total, from the latest receipt when one
        # exists, else from the canonical artifact itself (an accepted
        # cell's artifact is authoritative for its own counts). COMPLETE
        # is reported separately - never conflated.
        "n_trials_attempted": (
            latest["n_trials_total"] if latest
            else _opt_int(artifact_hpo, "n_trials_total")
        ),
        "n_trials_complete": (
            latest["n_trials_complete"] if latest
            else _opt_int(artifact_hpo, "n_trials_complete")
        ),
        "n_trials_running": (
            latest["n_trials_running"] if latest
            else _opt_int(artifact_hpo, "n_trials_running")
        ),
        "n_trials_distinct": (
            latest["n_trials_distinct"] if latest
            else _distinct_params(artifact_hpo.get("trials"))
        ),
        "n_receipts": len(receipts),
        "n_science_receipts": len(science_receipts),
        "n_preflight_receipts": len(preflight_receipts),
        "chunk_progression": progression,
        "db_consistent": db_consistent,
        "artifact_present": artifact_present,
        "artifact_sha256": (
            latest["artifact_sha256"] if latest else None
        ),
        "source_commit": (
            latest["compute_commit"] if latest else None
        ),
        "anomalies": anomalies,
    }


def cmd_close(
    bundle: Bundle,
    stop_reason: str | None,
    stopping_todo: int | None,
    resolve_stop: bool,
    prior_accounting: Sequence = (),
) -> int:
    verdicts: dict = {}
    for cell in bundle.cells:
        status = _validated_status(bundle, cell.array_index)
        verdicts[cell.array_index] = status or "not_terminal"
    counts = {status: 0 for status in STATUSES}
    for status in verdicts.values():
        counts[status if status in counts else "not_terminal"] += 1
    validated = sorted(index for index, s in verdicts.items() if s == "validated")
    missing_cells = sorted(index for index, s in verdicts.items() if s != "validated")

    # Per-cell closure outcomes: scope-aware, so an excluded cell is never
    # mistaken for a failure and a declared refusal is never mistaken for a
    # silently dropped cell.
    outcomes = {
        cell.array_index: cell_closure_status(bundle, cell.array_index)
        for cell in bundle.cells
    }
    excluded_cells = sorted(
        index for index, outcome in outcomes.items()
        if outcome["status"] == "excluded_infeasible"
    )
    expected_refusal_cells = sorted(
        index for index, outcome in outcomes.items()
        if outcome["status"] == "expected_refusal"
    )
    scope_violations = sorted(
        index for index, outcome in outcomes.items()
        if outcome["scope_consistent"] == "violated"
    )
    # A scoped campaign closes when every cell is accounted for: validated,
    # cleanly excluded, or observed in its declared refusal. Cells outside
    # all three are unaccounted - the honest NOT_CLOSED set.
    unaccounted_cells = sorted(
        index for index, outcome in outcomes.items()
        if index not in validated
        and outcome["status"] not in ("excluded_infeasible", "expected_refusal")
    )

    # Campaign-scoped spend plus cumulative cross-campaign spend. The
    # production gate's total_hours is campaign-scoped by design; closure
    # reporting must show both, clearly labelled, or a fresh campaign reads
    # "within budget" while cumulative spend is already past the gate.
    consumed_s = 0
    accounting_sources: list = []
    for path in accounting_files(bundle):
        rows = load_accounting(path)
        file_seconds = _sum_elapsed_seconds(rows, str(path))
        consumed_s += file_seconds
        accounting_sources.append({
            "path": str(path),
            "scope": "campaign",
            "sha256": sha256_file(path),
            "rows": len(rows),
            "elapsed_seconds": file_seconds,
            "gpu_hours": round(file_seconds / 3600.0, 6),
        })
    prior_sources = expand_accounting_sources(prior_accounting)
    prior_s = sum(source["elapsed_seconds"] for source in prior_sources)
    accounting_sources.extend(prior_sources)
    cumulative_s = consumed_s + prior_s
    consumed = consumed_s / 3600.0

    classification_path = bundle.evid / "classification.json"
    resolution_note: dict | None = None
    prior_reason: str | None = None
    prior_todo: int | None = None
    if classification_path.is_file():
        previous = _read_json(classification_path)
        prior_reason = _opt_str(previous, "stop_reason")
        prior_todo = _opt_int(previous, "stopping_todo")
        if stop_reason is None and not resolve_stop:
            # A recorded stop persists; it is never silently erased.
            stop_reason = prior_reason
            stopping_todo = prior_todo
    if prior_reason is not None and prior_reason != stop_reason:
        resolution_note = {
            "schema": CLOSURE_RESOLUTION_SCHEMA,
            "resolution": "superseded_stop",
            "prior_stop_reason": prior_reason,
            "prior_stopping_todo": prior_todo,
            "new_stop_reason": stop_reason,
            "reason": (
                "explicit --resolve-stop"
                if resolve_stop
                else "explicit --stop-reason superseded the recorded stop"
            ),
            "utc": _utc_now(),
        }

    closed = not unaccounted_cells and stop_reason is None
    classification = "CLOSED" if closed else "NOT_CLOSED"
    journal = _journal_rows(bundle.evid / "submissions.jsonl")
    journal += _journal_rows(bundle.evid / "journal-local.jsonl")
    failures = _noninterference(bundle, journal)

    payload = {
        "schema": CLASSIFICATION_SCHEMA,
        "campaign": bundle.campaign.name,
        "classification": classification,
        "validated": counts["validated"],
        "failed": counts["failed_execution"],
        "retry_pending": counts["retry_pending"],
        "not_terminal": counts["not_terminal"],
        "validated_cells": validated,
        "missing_cells": missing_cells,
        "unaccounted_cells": unaccounted_cells,
        "excluded_cells": excluded_cells,
        "expected_refusal_cells": expected_refusal_cells,
        "scope_violations": scope_violations,
        "cell_outcomes": [
            {
                "array_index": outcome["array_index"],
                "cell_id": outcome["cell_id"],
                "status": outcome["status"],
                "terminal": outcome["terminal"],
                "declared_scope": outcome["declared_scope"],
                "scope_consistent": outcome["scope_consistent"],
                "reason": outcome["reason"],
            }
            for _index, outcome in sorted(outcomes.items())
        ],
        "consumed_seconds": consumed_s,
        "consumed_hours": round(consumed, 3),
        "consumed_hours_unrounded": consumed,
        "consumed_scope": (
            "campaign: allocated GPU-hours from this campaign's accounting/*.json "
            "only; the production gate's total_hours uses this same scope"
        ),
        "prior_consumed_seconds": prior_s,
        "prior_consumed_hours": round(prior_s / 3600.0, 6),
        "cumulative_consumed_seconds": cumulative_s,
        "cumulative_consumed_hours": round(cumulative_s / 3600.0, 6),
        "cumulative_scope": (
            "cross-campaign: campaign-scoped spend plus every --prior-accounting "
            "source; this is the honest figure to compare against gate_hours"
        ),
        "accounting_sources": accounting_sources,
        "gate_hours": bundle.campaign.gate_hours,
        "stop_reason": stop_reason,
        "stopping_todo": stopping_todo,
        "sibling_noninterference_checks": "passed" if not failures else "FAILED",
        "sibling_noninterference_failures": failures,
        "sibling_noninterference_scope": (
            "journalled argv, submission output, and launcher shell scripts; "
            "not signals sent by any process"
        ),
        "status_semantics": (
            "missing_cells lists cells without a validated science artifact "
            "(legacy semantics: it includes declared excluded and expected "
            "refusal cells). unaccounted_cells is the closure set: cells "
            "neither validated nor cleanly excluded nor observed in their "
            "declared refusal; classification is CLOSED only when "
            "unaccounted_cells is empty and no stop is recorded. "
            "cell_outcomes distinguishes accepted_with_artifact, "
            "attempted_but_rejected, expected_refusal, excluded_infeasible, "
            "attempted_open, and not_attempted per cell."
        ),
        "utc": _utc_now(),
    }
    _write_json(classification_path, payload)
    if stop_reason is not None:
        _write_json(
            bundle.evid / "closure-blockers.json",
            {
                "schema": CLOSURE_BLOCKERS_SCHEMA,
                "campaign": bundle.campaign.name,
                "blockers": [
                    {
                        "code": stop_reason,
                        "stopping_todo": stopping_todo,
                        "missing_cells": missing_cells,
                    }
                ],
                "utc": _utc_now(),
            },
        )
    if resolution_note is not None:
        _write_json(bundle.evid / "closure-resolution.json", resolution_note)
    print(
        "CLOSE classification=%s validated=%d missing=%d consumed_hours=%.3f stop=%s"  # noqa: UP031  # Preserve mixed coercion and evaluation order in closure CLI output.
        % (
            classification,
            counts["validated"],
            len(missing_cells),
            consumed,
            stop_reason or "null",
        )
    )
    return 0


# ------------------------------------------------------------------------ cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fhpo_tools.py",
        description="Local accounting, validation, budget-gate and closure tooling.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def with_evid(name: str, help_text: str) -> argparse.ArgumentParser:
        sub = subparsers.add_parser(name, help=help_text, description=help_text)
        sub.add_argument("--evid", required=True, type=Path, help="campaign evidence root")
        return sub

    accounting = with_evid(
        "accounting", "parse a stage-chunk sacct dump into canonical JSON"
    )
    accounting.add_argument("--stage", required=True, choices=("s0", "s1", "s2", "s3"))
    accounting.add_argument("--chunk", required=True, type=int)
    accounting.add_argument("--attempt", type=int, default=None)

    validate = with_evid("validate", "validate cells with the scientific oracle")
    validate.add_argument("--cell", default=None, help="array index, e.g. 00")
    validate.add_argument(
        "--preflight",
        action="store_true",
        help="validate the pre-flight artifact/DB instead of the science canonical",
    )
    validate.add_argument(
        "--artifact",
        type=Path,
        default=None,
        help="standalone artifact path (overrides the bundle path)",
    )
    validate.add_argument(
        "--db", type=Path, default=None, help="standalone Optuna DB path"
    )
    validate.add_argument(
        "--campaign-id",
        default=None,
        help="campaign id used to resolve <campaign-id> when the campaign is unbound",
    )

    batch = with_evid("validate-batch", "validate a batch receipt and its immutable generation (not a science claim)")
    batch.add_argument("--receipt", required=True, type=Path)

    failed = with_evid(
        "failed-indices", "list cells eligible for retry or chunk resubmission"
    )
    failed.add_argument("--stage", required=True, choices=("s0", "s1", "s2", "s3"))
    failed.add_argument("--chunk", required=True, type=int)
    failed.add_argument(
        "--write-authorization",
        action="store_true",
        help="also write retry/<stage>-chunk-NN.retry-authorization.json",
    )

    go = with_evid("go", "decide the 170 GPU-hour budget gate for a stage")
    go.add_argument("--stage", required=True, type=int, choices=(0, 1, 2, 3))

    close = with_evid("close", "write a campaign classification or pre-campaign STOP note")
    close.add_argument("--stop-reason", choices=STOP_REASONS, default=None)
    close.add_argument("--stopping-todo", type=int, default=None)
    close.add_argument(
        "--resolve-stop",
        action="store_true",
        help="record an explicit supersession of a previously recorded stop",
    )
    close.add_argument(
        "--prior-accounting",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "prior-campaign accounting source (canonical JSON, an object "
            "carrying rows, a canonical .sacct.txt, or a directory of JSONs); "
            "repeatable. Summed into the cumulative cross-campaign GPU-hour "
            "figure reported alongside the campaign-scoped one."
        ),
    )
    return parser


def _cell_index(value: str) -> int:
    try:
        return int(value, 10)
    except ValueError as error:
        raise ToolError(EXIT_EVIDENCE, "INVALID_CELL %r" % value) from error  # noqa: UP031  # Preserve raw-input repr and tuple-sensitive refusal semantics.


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(None if argv is None else list(argv))
    command = args.command
    evid = args.evid
    try:
        if command == "close":
            if (args.stop_reason is None) != (args.stopping_todo is None):
                raise ToolError(
                    EXIT_EVIDENCE,
                    "STOP_REASON_AND_TODO_TOGETHER --stop-reason needs --stopping-todo",
                )
            if not (evid / "campaign.json").exists():
                if args.stop_reason is None or args.resolve_stop:
                    raise ToolError(
                        EXIT_EVIDENCE,
                        "PRE_CAMPAIGN_STOP_REQUIRED needs --stop-reason and "
                        "--stopping-todo, without --resolve-stop",
                    )
                return cmd_close_pre_campaign(evid, args.stop_reason, args.stopping_todo)
        bundle = load_bundle(evid)
        if command == "validate-batch":
            row = _read_json(args.receipt)
            if row.get("schema") != "fhpo-batch-receipt-v2":
                raise ToolError(EXIT_EVIDENCE, "BATCH_SCHEMA_REQUIRED")
            check_batch_receipt(row, bundle.evid)
            print("BATCH_VALIDATED " + str(args.receipt))
            return 0
        if command == "accounting":
            return cmd_accounting(bundle, args.stage, args.chunk, args.attempt)
        if command == "failed-indices":
            return cmd_failed_indices(
                bundle, args.stage, args.chunk, args.write_authorization
            )
        if command == "validate":
            cell = _cell_index(args.cell) if args.cell is not None else None
            if args.artifact is not None and cell is None:
                raise ToolError(
                    EXIT_EVIDENCE, "--artifact requires --cell to pick the model"
                )
            return cmd_validate(
                bundle,
                cell_index=cell,
                preflight=args.preflight,
                artifact_override=args.artifact,
                db_override=args.db,
                campaign_id_override=args.campaign_id,
            )
        if command == "go":
            return cmd_go(bundle, args.stage)
        return cmd_close(
            bundle,
            args.stop_reason,
            args.stopping_todo,
            args.resolve_stop,
            prior_accounting=args.prior_accounting,
        )
    except ToolError as error:
        print("fhpo: %s" % error.message, file=sys.stderr)  # noqa: UP031  # Preserve exception-message conversion in external CLI diagnostics.
        return error.code
    except (OSError, UnicodeError) as error:
        print("fhpo: EVIDENCE_UNREADABLE %s" % error, file=sys.stderr)  # noqa: UP031  # Preserve exception string protocol in external CLI diagnostics.
        return EXIT_EVIDENCE


if __name__ == "__main__":
    raise SystemExit(main())
