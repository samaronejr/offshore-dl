"""Local campaign tooling for the direct SDumont2nd task-24 forecasting launch.

Every subcommand reads ONLY the local evidence bundle ``$EVID`` (never the
remote root): ``campaign.json`` and ``manifest.json`` are the two bootstrap
inputs and their binding is checked before anything else happens.

Subcommands
    accounting      sacct text -> canonical per-stage accounting JSON
    failed-indices  retry selection (+ the retry authorization the submitter needs)
    validate        tracked scientific oracle -> cell-NN.validated.json
    go              65-compute-hour budget gate -> GO-stage-N.json
    close           matrix.csv + classification.json + campaign-summary.md + MANIFEST.sha256

Exit codes
    0 success, 2 evidence/contract error, 3 CANCELLED without a retryable
    disposition, 4 NO_GO, 5 EVID_INPUTS_MISSING.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal, TypeAlias, cast

JsonObject: TypeAlias = dict[str, object]
Status: TypeAlias = Literal["validated", "failed_execution", "retry_pending", "not_terminal"]

EXIT_EVIDENCE: Final = 2
EXIT_CANCELLED: Final = 3
EXIT_NO_GO: Final = 4
EXIT_INPUTS: Final = 5

VALIDATED_SCHEMA: Final = "fsd2-validated-receipt-v1"
RETRY_AUTHORIZATION_SCHEMA: Final = "fsd2-retry-authorization-v1"
GO_SCHEMA: Final = "fsd2-go-v1"

STATUSES: Final = ("validated", "failed_execution", "retry_pending", "not_terminal")
NOT_TERMINAL_STATUSES: Final = frozenset({"retry_pending", "not_terminal"})
TERMINAL_STATUSES: Final = frozenset({"validated", "failed_execution"})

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

STOP_REASONS: Final = (
    "BUDGET_STOP",
    "INFRA_DEFECT",
    "SIF_REBUILD_MISMATCH",
    "SIF_FETCH_AUTH_REQUIRED",
    "STAGING_FAILED",
    "UNKNOWN_SBATCH_RESPONSE",
    "QOS_SUBMIT_LIMIT",
    "SCRATCH_CAPACITY_REQUIRED",
    "QOS_LIMITS_CHANGED",
    "TOOL_MISSING",
    "ROOT_EXISTS",
)

# Sibling 3W HPO array tasks (plan Constants); never signalled, cancelled or resubmitted.
SIBLING_IDS: Final = (
    "608321",
    "608322",
    "608323",
    "608324",
    "608325",
    "608577",
    "608578",
    "608579",
    "608580",
    "608581",
    "609090",
    "609091",
    "609092",
    "609093",
    "609094",
)
INTERFERENCE_TOKEN: Final = "scancel"

CONTRACT_MODULE: Final = "offshore_dl.data.forecasting_artifact_contract"
SELECTION_MODULE: Final = "offshore_dl.data.forecasting_selection_identity"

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

LAUNCH_DIR: Final = Path(__file__).resolve().parent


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
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path, *, code: int = EXIT_EVIDENCE) -> JsonObject:
    try:
        value = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except OSError as error:
        raise ToolError(code, f"UNREADABLE {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise ToolError(code, f"INVALID_JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise ToolError(code, f"NOT_A_JSON_OBJECT {path}")
    return cast(JsonObject, value)


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    _ = tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _ = tmp.replace(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    _ = tmp.write_text(text, encoding="utf-8")
    _ = tmp.replace(path)


# ------------------------------------------------------------------ json fields


def _field(obj: Mapping[str, object], key: str, where: str) -> object:
    if key not in obj:
        raise ToolError(EXIT_EVIDENCE, f"MISSING_FIELD {where}.{key}")
    return obj[key]


def _req_str(obj: Mapping[str, object], key: str, where: str) -> str:
    value = _field(obj, key, where)
    if not isinstance(value, str):
        raise ToolError(EXIT_EVIDENCE, f"FIELD_TYPE {where}.{key} expected string")
    return value


def _opt_str(obj: Mapping[str, object], key: str) -> str | None:
    value = obj.get(key)
    return value if isinstance(value, str) else None


def _req_int(obj: Mapping[str, object], key: str, where: str) -> int:
    value = _field(obj, key, where)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(EXIT_EVIDENCE, f"FIELD_TYPE {where}.{key} expected integer")
    return value


def _opt_int(obj: Mapping[str, object], key: str) -> int | None:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _req_number(obj: Mapping[str, object], key: str, where: str) -> float:
    value = _field(obj, key, where)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(EXIT_EVIDENCE, f"FIELD_TYPE {where}.{key} expected number")
    return float(value)


def _req_obj(obj: Mapping[str, object], key: str, where: str) -> JsonObject:
    value = _field(obj, key, where)
    if not isinstance(value, dict):
        raise ToolError(EXIT_EVIDENCE, f"FIELD_TYPE {where}.{key} expected object")
    return cast(JsonObject, value)


def _req_list(obj: Mapping[str, object], key: str, where: str) -> list[object]:
    value = _field(obj, key, where)
    if not isinstance(value, list):
        raise ToolError(EXIT_EVIDENCE, f"FIELD_TYPE {where}.{key} expected array")
    return cast(list[object], value)


# ---------------------------------------------------------------------- schema


@dataclass(frozen=True, slots=True)
class Stage:
    label: str
    first: int
    last: int
    limit: int
    gate: str | None

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(range(self.first, self.last + 1))


@dataclass(frozen=True, slots=True)
class Campaign:
    name: str
    manifest_sha256: str
    stages: tuple[Stage, ...]
    gate_hours: float
    scenario_weights: Mapping[str, float]
    canary_cells: Mapping[str, int]
    retry_dispositions: frozenset[str]
    remote_root: str | None


@dataclass(frozen=True, slots=True)
class Cell:
    array_index: int
    cell_id: str
    model: str
    dataset: str
    mode: str
    well: str | None
    horizon: int
    scenario_id: str
    preprocessing_profile: str
    expected_artifact_path: str
    compute_command: str
    compute_commit: str | None

    @property
    def artifact_suffix(self) -> str:
        prefix = f"results/cell-{self.array_index:02d}/"
        if not self.expected_artifact_path.startswith(prefix):
            raise ToolError(
                EXIT_EVIDENCE,
                f"ARTIFACT_PATH_SHAPE cell-{self.array_index:02d} {self.expected_artifact_path}",
            )
        suffix = self.expected_artifact_path[len(prefix) :]
        if Path(suffix).is_absolute() or ".." in Path(suffix).parts:
            raise ToolError(EXIT_EVIDENCE, f"ARTIFACT_PATH_ESCAPE {suffix}")
        return suffix


@dataclass(frozen=True, slots=True)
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


def _parse_campaign(payload: JsonObject) -> Campaign:
    manifest = _req_obj(payload, "manifest", "campaign")
    stages: list[Stage] = []
    for entry in _req_list(payload, "stages", "campaign"):
        if not isinstance(entry, dict):
            raise ToolError(EXIT_EVIDENCE, "FIELD_TYPE campaign.stages[] expected object")
        stage = cast(JsonObject, entry)
        label = _req_str(stage, "label", "campaign.stages[]")
        array = _req_str(stage, "array", f"campaign.stages[{label}]")
        head, _, tail = array.partition("-")
        if not head.isdigit() or not tail.isdigit():
            raise ToolError(EXIT_EVIDENCE, f"STAGE_ARRAY_SHAPE {label} {array}")
        stages.append(
            Stage(
                label=label,
                first=int(head),
                last=int(tail),
                limit=_req_int(stage, "limit", f"campaign.stages[{label}]"),
                gate=_opt_str(stage, "gate"),
            )
        )
    budget = _req_obj(payload, "budget", "campaign")
    weights_raw = _req_obj(budget, "scenario_weights", "campaign.budget")
    weights: dict[str, float] = {
        key: _req_number(weights_raw, key, "campaign.budget.scenario_weights")
        for key in weights_raw
    }
    canary_raw = _req_obj(budget, "canary_cells", "campaign.budget")
    canary: dict[str, int] = {
        key: _req_int(canary_raw, key, "campaign.budget.canary_cells") for key in canary_raw
    }
    retry = _req_obj(payload, "retry", "campaign")
    dispositions = {
        value
        for value in _req_list(retry, "retry_dispositions", "campaign.retry")
        if isinstance(value, str)
    }
    remote = payload.get("remote")
    remote_root = _opt_str(cast(JsonObject, remote), "root") if isinstance(remote, dict) else None
    return Campaign(
        name=_req_str(payload, "campaign", "campaign"),
        manifest_sha256=_req_str(manifest, "sha256", "campaign.manifest"),
        stages=tuple(stages),
        gate_hours=_req_number(budget, "gate_hours", "campaign.budget"),
        scenario_weights=weights,
        canary_cells=canary,
        retry_dispositions=frozenset(dispositions),
        remote_root=remote_root,
    )


def _parse_cells(payload: JsonObject) -> tuple[Cell, ...]:
    cells: list[Cell] = []
    for position, entry in enumerate(_req_list(payload, "cells", "manifest")):
        if not isinstance(entry, dict):
            raise ToolError(EXIT_EVIDENCE, "FIELD_TYPE manifest.cells[] expected object")
        raw = cast(JsonObject, entry)
        where = f"manifest.cells[{position}]"
        index = _req_int(raw, "array_index", where)
        if index != position:
            raise ToolError(EXIT_EVIDENCE, f"CELL_ORDER {where} array_index={index}")
        cells.append(
            Cell(
                array_index=index,
                cell_id=_req_str(raw, "cell_id", where),
                model=_req_str(raw, "model", where),
                dataset=_req_str(raw, "dataset", where),
                mode=_req_str(raw, "mode", where),
                well=_opt_str(raw, "well"),
                horizon=_req_int(raw, "horizon", where),
                scenario_id=_req_str(raw, "scenario_id", where),
                preprocessing_profile=_req_str(raw, "preprocessing_profile", where),
                expected_artifact_path=_req_str(raw, "expected_artifact_path", where),
                compute_command=_req_str(raw, "compute_command", where),
                compute_commit=_opt_str(raw, "compute_commit"),
            )
        )
    if not cells:
        raise ToolError(EXIT_EVIDENCE, "EMPTY_MANIFEST manifest.cells")
    return tuple(cells)


@dataclass(frozen=True, slots=True)
class Bundle:
    evid: Path
    campaign: Campaign
    cells: tuple[Cell, ...]

    def cell(self, index: int) -> Cell:
        if index < 0 or index >= len(self.cells):
            raise ToolError(EXIT_EVIDENCE, f"UNKNOWN_CELL {index}")
        return self.cells[index]

    def stage(self, label: str) -> Stage:
        for stage in self.campaign.stages:
            if stage.label == label:
                return stage
        raise ToolError(EXIT_EVIDENCE, f"UNKNOWN_STAGE {label}")

    def stage_of(self, index: int) -> Stage:
        for stage in self.campaign.stages:
            if stage.first <= index <= stage.last:
                return stage
        raise ToolError(EXIT_EVIDENCE, f"UNSTAGED_CELL {index}")

    def accounting_json(self, label: str) -> Path:
        return self.evid / "accounting" / f"{label}.json"

    def accounting_text(self, label: str) -> Path:
        return self.evid / "accounting" / f"{label}.sacct.txt"

    def authorization(self, label: str) -> Path:
        return self.evid / "retry" / f"{label}.retry-authorization.json"

    def receipt(self, index: int, attempt: int) -> Path:
        return self.evid / "receipts" / f"cell-{index:02d}.attempt-{attempt}.json"

    def validated(self, index: int) -> Path:
        return self.evid / "receipts" / f"cell-{index:02d}.validated.json"

    def artifact(self, cell: Cell, attempt: int) -> Path:
        path = self.evid / "results" / f"cell-{cell.array_index:02d}" / f"attempt-{attempt}" / cell.artifact_suffix
        if not path.resolve().is_relative_to(self.evid / "results"):
            raise ToolError(EXIT_EVIDENCE, f"ARTIFACT_PATH_ESCAPE {path}")
        return path


def load_bundle(evid: Path) -> Bundle:
    campaign_path = evid / "campaign.json"
    manifest_path = evid / "manifest.json"
    for path in (campaign_path, manifest_path):
        if not path.is_file():
            raise ToolError(EXIT_INPUTS, f"EVID_INPUTS_MISSING {path}")
    try:
        campaign = _parse_campaign(_read_json(campaign_path))
        actual = sha256_file(manifest_path)
        if actual != campaign.manifest_sha256:
            raise ToolError(EXIT_INPUTS, f"manifest.sha256 expected={campaign.manifest_sha256} actual={actual}")
        cells = _parse_cells(_read_json(manifest_path))
        if len(cells) != 40 or campaign.gate_hours != 65:
            raise ToolError(EXIT_INPUTS, "expected 40 cells and gate_hours=65")
    except (ToolError, OSError, UnicodeError) as error:
        raise ToolError(EXIT_INPUTS, f"EVID_INPUTS_MISSING {error}") from error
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
        raise ToolError(EXIT_EVIDENCE, f"MALFORMED_MAXRSS {value!r}") from error


def parse_sacct(text: str) -> list[AccountingRow]:
    rows: list[AccountingRow] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split("|")
        if len(parts) != len(SACCT_FIELDS):
            raise ToolError(
                EXIT_EVIDENCE,
                f"MALFORMED_SACCT_ROW line={number} fields={len(parts)} expected={len(SACCT_FIELDS)}",
            )
        job_id_raw, job_id, _name, state, exit_code, elapsed, start, end, node, rss, tres = parts
        array_job_id, _, index_text = job_id.partition("_")
        if "[" in index_text or "]" in index_text:
            raise ToolError(EXIT_EVIDENCE, f"NOT_TERMINAL {job_id} unexpanded array element")
        if not index_text.isdigit():
            raise ToolError(EXIT_EVIDENCE, f"MALFORMED_JOBID {job_id!r} line={number}")
        if elapsed.strip() and not elapsed.strip().isdigit():
            raise ToolError(EXIT_EVIDENCE, f"MALFORMED_ELAPSEDRAW {elapsed!r} line={number}")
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


def _authorized_indices(bundle: Bundle, parent_label: str) -> tuple[int, ...]:
    path = bundle.authorization(parent_label)
    if not path.is_file():
        raise ToolError(EXIT_EVIDENCE, f"RETRY_AUTHORIZATION_REQUIRED {path}")
    payload = _read_json(path)
    indices: list[int] = []
    for value in _req_list(payload, "indices", "retry-authorization"):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ToolError(EXIT_EVIDENCE, f"FIELD_TYPE retry-authorization.indices {value!r}")
        indices.append(value)
    return tuple(indices)


def allowed_indices(bundle: Bundle, label: str) -> tuple[int, ...]:
    """Return the index set a stage label may legitimately account for."""
    if label.startswith("rs"):
        parent = bundle.stage(label[1:])
        indices = _authorized_indices(bundle, parent.label)
        if tuple(sorted(set(indices))) != indices or not set(indices) <= set(parent.indices):
            raise ToolError(EXIT_EVIDENCE, f"INVALID_RETRY_AUTHORIZATION {label}")
        return indices
    return bundle.stage(label).indices


def cmd_accounting(bundle: Bundle, label: str) -> int:
    allowed = allowed_indices(bundle, label)
    source = bundle.accounting_text(label)
    if not source.is_file():
        raise ToolError(EXIT_EVIDENCE, f"SACCT_TEXT_MISSING {source}")
    rows = parse_sacct(source.read_text(encoding="utf-8"))
    seen: set[int] = set()
    for row in rows:
        if row.array_index in seen:
            raise ToolError(EXIT_EVIDENCE, f"DUPLICATE_INDEX {label} {row.array_index}")
        if row.array_index not in allowed:
            raise ToolError(EXIT_EVIDENCE, f"INDEX_OUT_OF_STAGE {label} {row.array_index}")
        seen.add(row.array_index)
    ordered = sorted(rows, key=lambda row: row.array_index)
    _write_json_list(bundle.accounting_json(label), [row.as_json() for row in ordered])
    print(f"ACCOUNTING stage={label} rows={len(ordered)}")
    return 0


def _write_json_list(path: Path, payload: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    _ = tmp.write_text(
        json.dumps(list(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _ = tmp.replace(path)


def load_accounting(path: Path) -> list[AccountingRow]:
    try:
        value = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except OSError as error:
        raise ToolError(EXIT_EVIDENCE, f"UNREADABLE {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise ToolError(EXIT_EVIDENCE, f"INVALID_JSON {path}: {error}") from error
    if not isinstance(value, list):
        raise ToolError(EXIT_EVIDENCE, f"NOT_A_JSON_ARRAY {path}")
    rows: list[AccountingRow] = []
    for entry in cast(list[object], value):
        if not isinstance(entry, dict):
            raise ToolError(EXIT_EVIDENCE, f"NOT_A_JSON_OBJECT {path}[]")
        raw = cast(JsonObject, entry)
        where = f"{path.name}[]"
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


def accounting_files(bundle: Bundle) -> list[Path]:
    directory = bundle.evid / "accounting"
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.glob("*.json") if path.is_file())


def accounting_row(bundle: Bundle, label: str, index: int) -> AccountingRow | None:
    path = bundle.accounting_json(label)
    if not path.is_file():
        return None
    for row in load_accounting(path):
        if row.array_index == index:
            return row
    return None


# ------------------------------------------------------------------- validated


@dataclass(frozen=True, slots=True)
class CellState:
    index: int
    status: Status
    attempts: int
    elapsed_s: int | None
    artifact_sha256: str | None
    job_ids: tuple[str, ...]
    error: str | None


def _read_status(value: object, where: str) -> Status:
    if value not in STATUSES:
        raise ToolError(EXIT_EVIDENCE, f"INVALID_STATUS {where} {value!r}")
    return value


def cell_state(bundle: Bundle, cell: Cell) -> CellState:
    receipts = tuple(
        attempt for attempt in (1, 2) if bundle.receipt(cell.array_index, attempt).is_file()
    )
    job_ids: list[str] = []
    for attempt in receipts:
        job_id = _opt_str(_read_json(bundle.receipt(cell.array_index, attempt)), "slurm_job_id")
        if job_id is not None and job_id not in job_ids:
            job_ids.append(job_id)
    path = bundle.validated(cell.array_index)
    if not path.is_file():
        return CellState(
            index=cell.array_index,
            status="not_terminal",
            attempts=len(receipts),
            elapsed_s=None,
            artifact_sha256=None,
            job_ids=tuple(job_ids),
            error=None,
        )
    payload = _read_json(path)
    recorded = _opt_int(payload, "attempts")
    fallback = _opt_str(payload, "slurm_job_id")
    if not job_ids and fallback is not None:
        job_ids.append(fallback)
    return CellState(
        index=cell.array_index,
        status=_read_status(payload.get("status"), path.name),
        attempts=recorded if recorded is not None else len(receipts),
        elapsed_s=_opt_int(payload, "elapsed_s"),
        artifact_sha256=_opt_str(payload, "artifact_sha256"),
        job_ids=tuple(job_ids),
        error=_opt_str(payload, "error"),
    )


def cell_states(bundle: Bundle) -> list[CellState]:
    return [cell_state(bundle, cell) for cell in bundle.cells]


# -------------------------------------------------------------------- validate


def _oracle_module_hashes() -> tuple[str, str]:
    from offshore_dl.data import (
        forecasting_artifact_contract,
        forecasting_selection_identity,
    )

    contract_file = forecasting_artifact_contract.__file__
    selection_file = forecasting_selection_identity.__file__
    return sha256_file(Path(contract_file)), sha256_file(Path(selection_file))


def _oracle_reject_reason(cell: Cell, artifact: JsonObject, path: Path) -> str | None:
    from offshore_dl.data.feature_schema import FeatureSchemaContractError
    from offshore_dl.data.forecasting_artifact_contract import (
        ContractValue,
        build_forecasting_artifact_contract,
    )
    from offshore_dl.data.forecasting_selection_identity import ForecastingWellSelection

    wells = artifact.get("selected_wells")
    if not isinstance(wells, list) or not wells:
        return f"artifact_selected_wells_invalid:{wells!r}"
    try:
        selection = ForecastingWellSelection(
            cell.dataset,
            cast(Literal["multi_well", "per_well"], cell.mode),
            tuple(str(well) for well in cast(list[object], wells)),
        )
        contract = build_forecasting_artifact_contract(selection, cell.horizon)
        _ = contract.validate_existing(cast(Mapping[str, ContractValue], artifact), path)
    except (FeatureSchemaContractError, TypeError, ValueError) as error:
        return f"contract_rejected:{error}"
    flags: tuple[tuple[str, object], ...] = (
        ("screening_only", True),
        ("claim_grade", False),
        ("promotion_allowed", False),
        ("preprocessing_profile", cell.preprocessing_profile),
    )
    mismatches = {
        key: artifact.get(key)
        for key, value in flags
        if (artifact.get(key) is not value if isinstance(value, bool) else artifact.get(key) != value)
    }
    if mismatches:
        return f"flag_violation:{mismatches!r}"
    return None


def _artifact_reject_reason(
    bundle: Bundle, cell: Cell, attempt: int, receipt: JsonObject
) -> tuple[str | None, JsonObject | None, str | None]:
    """Return (reject reason, artifact payload, artifact sha256)."""
    path = bundle.artifact(cell, attempt)
    if not path.is_file():
        return f"artifact_missing:{path}", None, None
    actual = sha256_file(path)
    expected = _opt_str(receipt, "artifact_sha256")
    if expected != actual:
        return f"artifact_sha256_mismatch:expected={expected} actual={actual}", None, actual
    try:
        value = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError as error:
        return f"artifact_invalid_json:{error}", None, actual
    if not isinstance(value, dict):
        return "artifact_not_a_json_object", None, actual
    artifact = cast(JsonObject, value)
    remote_artifact = (
        f"{bundle.campaign.remote_root}/results/cell-{cell.array_index:02d}"
        + f"/attempt-{attempt}/{cell.artifact_suffix}"
    )
    receipt_path = _opt_str(receipt, "artifact_path")
    if receipt_path != remote_artifact:
        reason = f"artifact_path_mismatch:expected={remote_artifact} actual={receipt_path}"
        return reason, None, actual
    return _oracle_reject_reason(cell, artifact, Path(remote_artifact)), artifact, actual


def cmd_validate(bundle: Bundle, index: int) -> int:
    cell = bundle.cell(index)
    attempts = tuple(
        attempt for attempt in (1, 2) if bundle.receipt(index, attempt).is_file()
    )
    contract_sha, selection_sha = _oracle_module_hashes()
    validator: JsonObject = {
        "module": CONTRACT_MODULE,
        "module_sha256": contract_sha,
        "selection_identity_sha256": selection_sha,
    }
    if not attempts:
        payload = _validated_payload(
            cell,
            status="not_terminal",
            attempts=0,
            chosen=None,
            receipt=None,
            artifact=None,
            artifact_sha256=None,
            elapsed_s=None,
            validator=validator,
            error="no_receipt",
        )
        _write_json(bundle.validated(index), payload)
        print(f"VALIDATE cell={index:02d} status=not_terminal")
        return 0

    chosen = max(attempts)
    receipt = _read_json(bundle.receipt(index, chosen))
    disposition = _opt_str(receipt, "disposition") or ""
    artifact: JsonObject | None = None
    artifact_sha256: str | None = None
    error: str | None = None
    if disposition.startswith("gate_failed"):
        status: Status = "failed_execution"
        error = disposition
    elif disposition in bundle.campaign.retry_dispositions:
        status = "retry_pending" if chosen == 1 else "failed_execution"
        error = f"batch:{disposition}"
    elif disposition == "artifact_ready":
        error, artifact, artifact_sha256 = _artifact_reject_reason(bundle, cell, chosen, receipt)
        if error is None:
            status = "validated"
        else:
            status = "retry_pending" if chosen == 1 else "failed_execution"
    else:
        status = "failed_execution" if chosen == 2 else "not_terminal"
        error = f"unexpected_disposition:{disposition or 'null'}"

    stage = bundle.stage_of(index)
    label = stage.label if chosen == 1 else f"r{stage.label}"
    row = accounting_row(bundle, label, index)
    elapsed_s = row.elapsed_s if row is not None else None
    if status == "validated" and (elapsed_s is None or (row is not None and row.active)):
        status = "not_terminal"
        error = f"accounting_not_terminal_or_missing:{label}"
    payload = _validated_payload(
        cell,
        status=status,
        attempts=len(attempts),
        chosen=chosen,
        receipt=receipt,
        artifact=artifact,
        artifact_sha256=artifact_sha256,
        elapsed_s=elapsed_s,
        validator=validator,
        error=error,
    )
    local_artifact = bundle.artifact(cell, chosen)
    payload["artifact_path"] = str(local_artifact) if local_artifact.is_file() else None
    _write_json(bundle.validated(index), payload)
    print(f"VALIDATE cell={index:02d} status={status}")
    return 0


def _validated_payload(
    cell: Cell,
    *,
    status: Status,
    attempts: int,
    chosen: int | None,
    receipt: JsonObject | None,
    artifact: JsonObject | None,
    artifact_sha256: str | None,
    elapsed_s: int | None,
    validator: Mapping[str, object],
    error: str | None,
) -> JsonObject:
    source = receipt if receipt is not None else {}
    return {
        "schema": VALIDATED_SCHEMA,
        "cell_id": cell.cell_id,
        "array_index": cell.array_index,
        "status": status,
        "attempts": attempts,
        "chosen_attempt": chosen,
        "slurm_job_id": _opt_str(source, "slurm_job_id"),
        "slurm_array_job_id": _opt_str(source, "slurm_array_job_id"),
        "node": _opt_str(source, "node"),
        "elapsed_s": elapsed_s,
        "exit_code": _opt_int(source, "exit_code"),
        "command": cell.compute_command,
        "duration_s": _opt_int(source, "duration_s"),
        "artifact_path": None,
        "artifact_sha256": artifact_sha256,
        "preprocessing_profile": cell.preprocessing_profile,
        "split_fingerprint": (
            _opt_str(artifact, "split_fingerprint")
            if artifact is not None
            else _opt_str(source, "split_fingerprint")
        ),
        "epochs": (
            _opt_int(artifact, "epochs") if artifact is not None else _opt_int(source, "epochs")
        ),
        "source_commit": _opt_str(source, "compute_commit"),
        "screening_only": True,
        "claim_grade": False,
        "promotion_allowed": False,
        "nonclaim_reason": "screening_only",
        "validator": dict(validator),
        "error": error,
    }


# -------------------------------------------------------------- failed indices


def _attempt_disposition(bundle: Bundle, index: int, attempt: int) -> str | None:
    path = bundle.receipt(index, attempt)
    if not path.is_file():
        return None
    return _opt_str(_read_json(path), "disposition")


def cmd_failed_indices(bundle: Bundle, label: str, write_authorization: bool) -> int:
    expected = allowed_indices(bundle, label)
    path = bundle.accounting_json(label)
    if not path.is_file():
        raise ToolError(EXIT_EVIDENCE, f"ACCOUNTING_REQUIRED {path}")
    attempt = 2 if label.startswith("rs") else 1
    observed = load_accounting(path)
    rows = {row.array_index: row for row in observed}
    if len(rows) != len(observed) or not set(rows) <= set(expected):
        raise ToolError(EXIT_EVIDENCE, f"INVALID_ACCOUNTING_INDICES {label}")
    active = sorted(index for index, row in rows.items() if row.active)
    missing = sorted(set(expected) - set(rows))
    if active or missing:
        raise ToolError(
            EXIT_EVIDENCE,
            f"NOT_TERMINAL stage={label} active={active} missing={missing}",
        )
    for index in sorted(rows):
        if not rows[index].cancelled:
            continue
        disposition = _attempt_disposition(bundle, index, attempt)
        if disposition not in bundle.campaign.retry_dispositions:
            raise ToolError(
                EXIT_CANCELLED,
                f"CANCELLED_REQUIRES_DISPOSITION cell-{index:02d} "
                + f"state={rows[index].state} disposition={disposition or 'none'}",
            )
    failed: list[int] = []
    for index in sorted(rows):
        validated = bundle.validated(index)
        if not validated.is_file():
            raise ToolError(EXIT_EVIDENCE, f"VALIDATE_FIRST {validated}")
        if _read_status(_read_json(validated).get("status"), validated.name) == "retry_pending":
            failed.append(index)
    if write_authorization:
        if attempt != 1 and failed:
            raise ToolError(EXIT_EVIDENCE, "RETRY_EXHAUSTED")
        _write_authorization(bundle, label, attempt, failed)
    print(",".join(str(index) for index in failed))
    return 0


def _write_authorization(bundle: Bundle, label: str, attempt: int, failed: Sequence[int]) -> None:
    reasons: dict[str, str] = {}
    validated_sha256: dict[str, str] = {}
    for index in failed:
        disposition = _attempt_disposition(bundle, index, attempt)
        if disposition is None:
            raise ToolError(
                EXIT_EVIDENCE, f"RECEIPT_MISSING {bundle.receipt(index, attempt)}"
            )
        if disposition in bundle.campaign.retry_dispositions:
            reasons[str(index)] = f"batch:{disposition}"
        elif disposition == "artifact_ready":
            reasons[str(index)] = "oracle_rejected"
        else:
            raise ToolError(
                EXIT_EVIDENCE,
                f"RETRY_INELIGIBLE cell-{index:02d} disposition={disposition}",
            )
        validated_sha256[str(index)] = sha256_file(bundle.validated(index))
    payload: JsonObject = {
        "schema": RETRY_AUTHORIZATION_SCHEMA,
        "campaign": bundle.campaign.name,
        "stage": label,
        "indices": list(failed),
        "reasons": reasons,
        "validated_sha256": validated_sha256,
        "utc": _utc_now(),
    }
    _write_json(bundle.authorization(label), payload)


# --------------------------------------------------------------------- budget


@dataclass(frozen=True, slots=True)
class Budget:
    consumed_hours: float
    projected_hours: float
    total_hours: float
    t_lstm_s: int | None
    t_patchtst_s: int | None
    accounting_sha256s: Mapping[str, str]


def consumed_hours(bundle: Bundle) -> tuple[float, dict[str, str]]:
    seconds = 0
    hashes: dict[str, str] = {}
    for path in accounting_files(bundle):
        hashes[path.name] = sha256_file(path)
        for row in load_accounting(path):
            if not row.active:
                if row.elapsed_s is None or row.elapsed_s < 0:
                    raise ToolError(EXIT_EVIDENCE, f"ACCOUNTING_ELAPSED_MISSING {path} cell={row.array_index}")
                seconds += row.elapsed_s
    return seconds / 3600.0, hashes


def _canary_seconds(bundle: Bundle, states: Mapping[int, CellState], model: str) -> int | None:
    index = bundle.campaign.canary_cells.get(model)
    if index is None:
        raise ToolError(EXIT_EVIDENCE, f"CANARY_CELL_UNDEFINED {model}")
    state = states.get(index)
    if state is None or state.status != "validated":
        return None
    return state.elapsed_s


def compute_budget(bundle: Bundle, states: Sequence[CellState]) -> Budget:
    by_index = {state.index: state for state in states}
    consumed, hashes = consumed_hours(bundle)
    t_lstm = _canary_seconds(bundle, by_index, "lstm")
    t_patchtst = _canary_seconds(bundle, by_index, "patchtst")
    timings = {"lstm": t_lstm, "patchtst": t_patchtst}
    projected = 0.0
    for cell in bundle.cells:
        state = by_index[cell.array_index]
        if state.status not in NOT_TERMINAL_STATUSES:
            continue
        seconds = timings.get(cell.model)
        if seconds is None:
            projected = float("nan")
            break
        weight = bundle.campaign.scenario_weights.get(cell.scenario_id)
        if weight is None:
            raise ToolError(EXIT_EVIDENCE, f"SCENARIO_WEIGHT_MISSING {cell.scenario_id}")
        projected += seconds * weight / 3600.0
    return Budget(
        consumed_hours=consumed,
        projected_hours=projected,
        total_hours=consumed + projected,
        t_lstm_s=t_lstm,
        t_patchtst_s=t_patchtst,
        accounting_sha256s=hashes,
    )


def cmd_go(bundle: Bundle, stage_number: int) -> int:
    states = cell_states(bundle)
    budget = compute_budget(bundle, states)
    validated = [state.index for state in states if state.status == "validated"]
    failed = [state.index for state in states if state.status == "failed_execution"]
    terminal = sorted(validated + failed)
    canary_ready = budget.t_lstm_s is not None and budget.t_patchtst_s is not None
    if stage_number == 2:
        required = tuple(sorted(bundle.campaign.canary_cells.values()))
    else:
        required = tuple(index for index in range(30) if index < len(bundle.cells))
    pending = [index for index in required if index not in terminal]
    if pending:
        decision, reason = "NO_GO", "NOT_TERMINAL"
    elif not canary_ready:
        decision, reason = "NO_GO", "CANARY_NOT_VALIDATED"
    elif budget.total_hours > bundle.campaign.gate_hours:
        decision, reason = "NO_GO", "BUDGET_STOP"
    else:
        decision, reason = "GO", "BUDGET_OK"
    payload: JsonObject = {
        "schema": GO_SCHEMA,
        "stage": stage_number,
        "decided_utc": _utc_now(),
        "decision": decision,
        "reason": reason,
        "gate_hours": bundle.campaign.gate_hours,
        "consumed_hours": round(budget.consumed_hours, 3),
        "projected_hours": _round_or_none(budget.projected_hours),
        "total_hours": _round_or_none(budget.total_hours),
        "t_lstm_s": budget.t_lstm_s,
        "t_patchtst_s": budget.t_patchtst_s,
        "terminal_cells": terminal,
        "validated_cells": sorted(validated),
        "failed_cells": sorted(failed),
        "attempts": {f"{state.index:02d}": state.attempts for state in states},
        "pending_cells": pending,
        "accounting_sha256s": dict(budget.accounting_sha256s),
    }
    go_path = bundle.evid / f"GO-stage-{stage_number}.json"
    if reason == "NOT_TERMINAL":
        # A stale snapshot must never leave a stage authorization in place.
        _write_json(bundle.evid / f"NO_GO-stage-{stage_number}.json", payload)
        if go_path.exists():
            _ = go_path.replace(bundle.evid / f"superseded-GO-stage-{stage_number}.json")
    else:
        _write_json(go_path, payload)
    if decision == "GO":
        print(f"GO stage={stage_number} total={round(budget.total_hours, 3)}")
        return 0
    print(f"NO_GO stage={stage_number} reason={reason}")
    return EXIT_NO_GO


def _round_or_none(value: float) -> float | None:
    return None if math.isnan(value) else round(value, 3)


# ---------------------------------------------------------------------- close


def _journal_rows(path: Path) -> list[JsonObject]:
    if not path.is_file():
        return []
    rows: list[JsonObject] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = cast(object, json.loads(line))
        except json.JSONDecodeError as error:
            raise ToolError(EXIT_EVIDENCE, f"INVALID_JSON {path}:{number}: {error}") from error
        if not isinstance(value, dict):
            raise ToolError(EXIT_EVIDENCE, f"NOT_A_JSON_OBJECT {path}:{number}")
        rows.append(cast(JsonObject, value))
    return rows


def _argv_tokens(row: Mapping[str, object]) -> list[str]:
    argv = row.get("argv")
    if not isinstance(argv, list):
        return []
    return [token for token in cast(list[object], argv) if isinstance(token, str)]


def _noninterference(bundle: Bundle, journal: Sequence[Mapping[str, object]]) -> list[str]:
    """Return the failed non-interference checks (empty list == all passed)."""
    failures: list[str] = []
    for row in journal:
        job_id = _opt_str(row, "job_id")
        if job_id is not None and job_id.split("_")[0] in SIBLING_IDS:
            failures.append(f"journal_job_id_in_sibling_ids:{job_id}")
        for token in _argv_tokens(row):
            if token == INTERFERENCE_TOKEN or INTERFERENCE_TOKEN in token:
                failures.append(f"journal_argv_contains_{INTERFERENCE_TOKEN}")
            if any(sibling in token for sibling in SIBLING_IDS):
                failures.append(f"journal_argv_names_sibling:{token}")
    submissions = bundle.evid / "submissions"
    if submissions.is_dir():
        for path in sorted(submissions.glob("*.sbatch.std*")):
            text = path.read_text(encoding="utf-8", errors="replace")
            if INTERFERENCE_TOKEN in text:
                failures.append(f"{path.name}_contains_{INTERFERENCE_TOKEN}")
            for sibling in SIBLING_IDS:
                if sibling in text:
                    failures.append(f"{path.name}_names_sibling:{sibling}")
    for path in sorted(LAUNCH_DIR.glob("*.sh")):
        if INTERFERENCE_TOKEN in path.read_text(encoding="utf-8", errors="replace"):
            failures.append(f"{path.name}_contains_{INTERFERENCE_TOKEN}")
    return sorted(set(failures))


def classify(states: Sequence[CellState], stop_reason: str | None) -> str:
    counts = {status: 0 for status in STATUSES}
    for state in states:
        counts[state.status] += 1
    if stop_reason is not None:
        return "TASK24_NOT_CLOSED"
    if counts["validated"] == len(states):
        return "TASK24_RECOVERED"
    terminal = counts["validated"] + counts["failed_execution"] == len(states)
    shortfall_attempts = all(
        state.attempts == 2 for state in states if state.status == "failed_execution"
    )
    if terminal and counts["failed_execution"] >= 1 and shortfall_attempts:
        return "TASK24_CLOSED_WITH_SHORTFALL"
    return "TASK24_NOT_CLOSED"


MATRIX_HEADER: Final = (
    "array_index",
    "cell_id",
    "model",
    "dataset",
    "scenario_id",
    "preprocessing_profile",
    "status",
    "attempts",
    "slurm_job_ids",
    "elapsed_s",
    "artifact_sha256",
)


def _matrix_csv(bundle: Bundle, states: Sequence[CellState]) -> str:
    lines = [",".join(MATRIX_HEADER)]
    by_index = {state.index: state for state in states}
    for cell in bundle.cells:
        state = by_index[cell.array_index]
        lines.append(
            ",".join(
                (
                    f"{cell.array_index:02d}",
                    cell.cell_id,
                    cell.model,
                    cell.dataset,
                    cell.scenario_id,
                    cell.preprocessing_profile,
                    state.status,
                    str(state.attempts),
                    ";".join(state.job_ids),
                    "" if state.elapsed_s is None else str(state.elapsed_s),
                    state.artifact_sha256 or "",
                )
            )
        )
    return "\n".join(lines) + "\n"


def _stage_ledger(bundle: Bundle, journal: Sequence[Mapping[str, object]]) -> list[str]:
    submitted: dict[str, list[str]] = {}
    for row in journal:
        stage = _opt_str(row, "stage")
        kind = _opt_str(row, "kind")
        if stage is None or kind is None:
            continue
        submitted.setdefault(stage, []).append(kind)
    lines = ["| stage | journal kinds | status |", "| --- | --- | --- |"]
    labels = [stage.label for stage in bundle.campaign.stages]
    labels += [stage for stage in sorted(submitted) if stage not in labels]
    for label in labels:
        kinds = submitted.get(label, [])
        if "submitted" in kinds:
            status = "submitted"
        elif "refused" in kinds:
            status = "refused"
        elif "unknown" in kinds:
            status = "unknown"
        elif kinds:
            status = "intent_only"
        else:
            status = "not_started"
        lines.append(f"| {label} | {' '.join(kinds) or '-'} | {status} |")
    return lines


def _accounting_summary(bundle: Bundle) -> list[str]:
    lines = ["| accounting file | rows | terminal | elapsed hours |", "| --- | --- | --- | --- |"]
    for path in accounting_files(bundle):
        rows = load_accounting(path)
        terminal = [row for row in rows if not row.active]
        observed = [row.elapsed_s for row in terminal if row.elapsed_s is not None]
        hours = sum(observed) / 3600.0
        lines.append(f"| {path.name} | {len(rows)} | {len(terminal)} | {hours:.3f} |")
    if len(lines) == 2:
        lines.append("| (none) | 0 | 0 | 0.000 |")
    return lines


def _launch_hashes() -> list[str]:
    lines = ["| file | sha256 |", "| --- | --- |"]
    for path in sorted(LAUNCH_DIR.iterdir()):
        if path.is_file():
            lines.append(f"| {path.name} | {sha256_file(path)} |")
    contract_sha, selection_sha = _oracle_module_hashes()
    lines.append(f"| {CONTRACT_MODULE} | {contract_sha} |")
    lines.append(f"| {SELECTION_MODULE} | {selection_sha} |")
    return lines


def _summary_markdown(
    bundle: Bundle,
    states: Sequence[CellState],
    classification: str,
    counts: Mapping[str, int],
    consumed: float,
    stop_reason: str | None,
    stopping_todo: int | None,
    journal: Sequence[Mapping[str, object]],
    failures: Sequence[str],
) -> str:
    lines = [
        f"# Campaign summary - {bundle.campaign.name}",
        "",
        f"- written_utc: {_utc_now()}",
        f"- classification: {classification}",
        f"- stop_reason: {stop_reason or 'null'}",
        f"- stopping_todo: {stopping_todo if stopping_todo is not None else 'null'}",
        f"- remote_root: {bundle.campaign.remote_root or 'null'}",
        f"- evidence_root: {bundle.evid}",
        f"- cells: {len(bundle.cells)}",
        f"- validated: {counts['validated']} | failed_execution: {counts['failed_execution']}"
        + f" | retry_pending: {counts['retry_pending']} | not_terminal: {counts['not_terminal']}",
        f"- consumed_hours: {consumed:.3f} of gate {bundle.campaign.gate_hours:.0f} compute-hours",
        "",
        "## Job ledger (submissions.jsonl)",
        "",
    ]
    if journal:
        lines += ["| kind | stage | job_name | job_id |", "| --- | --- | --- | --- |"]
        for row in journal:
            lines.append(
                f"| {_opt_str(row, 'kind') or '-'} | {_opt_str(row, 'stage') or '-'} "
                + f"| {_opt_str(row, 'job_name') or '-'} | {_opt_str(row, 'job_id') or '-'} |"
            )
    else:
        lines.append("No submission journal rows were fetched; remote submission state is unobserved.")
    lines += ["", "## Stage status", ""]
    lines += _stage_ledger(bundle, journal)
    lines += ["", "## Accounting (sacct) per stage", ""]
    lines += _accounting_summary(bundle)
    lines += [
        "",
        "## Cells",
        "",
        "| index | cell_id | model | scenario | profile | status | attempts | elapsed_s | error |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    by_index = {state.index: state for state in states}
    for cell in bundle.cells:
        state = by_index[cell.array_index]
        lines.append(
            f"| {cell.array_index:02d} | {cell.cell_id} | {cell.model} | {cell.scenario_id} "
            + f"| {cell.preprocessing_profile} | {state.status} | {state.attempts} "
            + f"| {state.elapsed_s if state.elapsed_s is not None else '-'} "
            + f"| {state.error or '-'} |"
        )
    lines += ["", "## Launcher and oracle hashes", ""]
    lines += _launch_hashes()
    lines += [
        "",
        "## Sibling non-interference checks",
        "",
        f"- sibling_untouched: {'true' if not failures else 'false'}",
        f"- sibling_noninterference_checks: {'passed' if not failures else 'FAILED'}",
        "- checks: no sibling IDs or cancellation commands in the fetched journals, submission output, or launcher shell scripts.",
        "- scope: these checks cover journalled argv, submission output and launcher scripts, not signals sent by any process.",
    ]
    if failures:
        lines += ["", "### Failed checks", ""]
        lines += [f"- {failure}" for failure in failures]
    lines += ["", "## Non-claim posture", ""]
    lines += [
        "- screening_only: true; claim_grade: false; promotion_allowed: false; nonclaim_reason: screening_only.",
        "- No profile is selected or promoted by this campaign; the matrix is screening evidence.",
        "- LNCC scratch is subject to purge; the fetched JSON artifacts remain under this evidence root/results.",
        "",
    ]
    return "\n".join(lines)


def _write_manifest_sha256(evid: Path) -> Path:
    path = evid / "MANIFEST.sha256"
    entries: list[str] = []
    for candidate in sorted(evid.rglob("*")):
        if not candidate.is_file() or candidate == path:
            continue
        entries.append(f"{sha256_file(candidate)}  {candidate}")
    _write_text(path, "".join(f"{entry}\n" for entry in sorted(entries, key=_manifest_sort_key)))
    return path


def _manifest_sort_key(entry: str) -> str:
    _, _, path = entry.partition("  ")
    return path


def cmd_close(bundle: Bundle, stop_reason: str | None, stopping_todo: int | None) -> int:
    states = cell_states(bundle)
    counts = {status: 0 for status in STATUSES}
    for state in states:
        counts[state.status] += 1
    classification = classify(states, stop_reason)
    consumed, _ = consumed_hours(bundle)
    if stop_reason is None and (bundle.evid / "classification.json").is_file():
        previous = _read_json(bundle.evid / "classification.json")
        stop_reason = _opt_str(previous, "stop_reason")
        stopping_todo = _opt_int(previous, "stopping_todo")
        classification = classify(states, stop_reason)
    journal = _journal_rows(bundle.evid / "submissions.jsonl")
    journal += _journal_rows(bundle.evid / "journal-local.jsonl")
    failures = _noninterference(bundle, journal)
    _write_text(bundle.evid / "matrix.csv", _matrix_csv(bundle, states))
    _write_json(
        bundle.evid / "classification.json",
        {
            "classification": classification,
            "validated": counts["validated"],
            "failed": counts["failed_execution"],
            "retry_pending": counts["retry_pending"],
            "not_terminal": counts["not_terminal"],
            "consumed_hours": round(consumed, 3),
            "stop_reason": stop_reason,
            "stopping_todo": stopping_todo,
            "sibling_noninterference_checks": "passed" if not failures else "FAILED",
            "sibling_noninterference_failures": list(failures),
        },
    )
    _write_text(
        bundle.evid / "campaign-summary.md",
        _summary_markdown(
            bundle,
            states,
            classification,
            counts,
            consumed,
            stop_reason,
            stopping_todo,
            journal,
            failures,
        ),
    )
    _ = _write_manifest_sha256(bundle.evid)
    print(
        f"CLOSE classification={classification} validated={counts['validated']} "
        + f"failed={counts['failed_execution']} retry_pending={counts['retry_pending']} "
        + f"not_terminal={counts['not_terminal']} consumed_hours={round(consumed, 3)} "
        + f"stop_reason={stop_reason or 'null'}"
    )
    return 0


# ------------------------------------------------------------------------ cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fsd2_tools.py",
        description="Local accounting, validation, budget-gate and closure tooling.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def with_evid(name: str, help_text: str) -> argparse.ArgumentParser:
        sub = subparsers.add_parser(name, help=help_text, description=help_text)
        _ = sub.add_argument("--evid", required=True, type=Path, help="campaign evidence root")
        return sub

    accounting = with_evid("accounting", "parse a stage sacct dump into canonical JSON")
    _ = accounting.add_argument("--stage", required=True, help="stage label, e.g. s1 or rs1")

    failed = with_evid("failed-indices", "list the cells eligible for the single retry")
    _ = failed.add_argument("--stage", required=True, help="stage label, e.g. s2a")
    _ = failed.add_argument(
        "--write-authorization",
        action="store_true",
        help="also write retry/<stage>.retry-authorization.json",
    )

    validate = with_evid("validate", "validate one cell with the tracked scientific oracle")
    _ = validate.add_argument("--cell", required=True, help="array index, e.g. 00")

    go = with_evid("go", "decide the 65-compute-hour budget gate for a stage")
    _ = go.add_argument("--stage", required=True, choices=("2", "3"), help="gate stage number")

    close = with_evid("close", "write matrix.csv, classification.json and campaign-summary.md")
    _ = close.add_argument("--stop-reason", choices=STOP_REASONS, default=None)
    _ = close.add_argument("--stopping-todo", type=int, choices=tuple(range(7, 14)), default=None)
    return parser


def _cell_index(value: str) -> int:
    try:
        return int(value, 10)
    except ValueError as error:
        raise ToolError(EXIT_EVIDENCE, f"INVALID_CELL {value!r}") from error


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(None if argv is None else list(argv))
    command = cast(str, args.command)
    evid = cast(Path, args.evid)
    try:
        bundle = load_bundle(evid)
        if command == "accounting":
            return cmd_accounting(bundle, cast(str, args.stage))
        if command == "failed-indices":
            return cmd_failed_indices(
                bundle, cast(str, args.stage), cast(bool, args.write_authorization)
            )
        if command == "validate":
            return cmd_validate(bundle, _cell_index(cast(str, args.cell)))
        if command == "go":
            return cmd_go(bundle, int(cast(str, args.stage)))
        stop_reason = cast(str | None, args.stop_reason)
        stopping_todo = cast(int | None, args.stopping_todo)
        if (stop_reason is None) != (stopping_todo is None):
            raise ToolError(
                EXIT_EVIDENCE, "STOP_REASON_AND_TODO_TOGETHER --stop-reason needs --stopping-todo"
            )
        return cmd_close(bundle, stop_reason, stopping_todo)
    except ToolError as error:
        print(f"fsd2: {error.message}", file=sys.stderr)
        return error.code
    except (OSError, UnicodeError) as error:
        print(f"fsd2: EVIDENCE_UNREADABLE {error}", file=sys.stderr)
        return EXIT_EVIDENCE


if __name__ == "__main__":
    raise SystemExit(main())
