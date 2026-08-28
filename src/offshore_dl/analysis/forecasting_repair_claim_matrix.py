"""Build a deterministic, launch-free forecasting claim-grade priority matrix."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, TypeAlias, assert_never

from typing_extensions import override

from offshore_dl.analysis.forecasting_repair_claim_exclusions import load_excluded_wells
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_json_value,
)

DATASETS: Final = ("ganymede", "volve", "spe_berg", "inner_mongolia")
HORIZONS: Final = (7, 14, 30, 90)
TRAINED_MODELS: Final = ("lstm", "deeponet", "patchtst", "tcn")
FOUNDATION_MODELS: Final = ("chronos", "timesfm", "tirex")
FIXED_GANYMEDE_WELL: Final = "49/22-Z01Z"
FIELDNAMES: Final = ("section", "priority", "dataset", "horizon", "mode", "well", "model", "profile", "n_train", "n_test", "disposition", "reason")
CAMPAIGN_PATTERN: Final = re.compile(r"rrv1-forecasting-\d{8}T\d{6}Z\Z")
MatrixValue: TypeAlias = str | int
MatrixRow: TypeAlias = tuple[MatrixValue, ...]


class Decision(StrEnum):
    PROMOTE = "PROMOTE"
    HOLD = "HOLD"
    KEEP_F0 = "KEEP_F0"


@dataclass(frozen=True, slots=True)
class ClaimMatrixError(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class Scenario:
    dataset: str
    horizon: int
    mode: str
    well: str
    n_train: int
    n_test: int

    @property
    def covered(self) -> bool:
        return self.n_train >= max(128, 5 * self.horizon) and self.n_test >= max(32, 2 * self.horizon)


@dataclass(frozen=True, slots=True)
class DecisionInput:
    decision: Decision
    selected_profile: str | None
    hold_reasons: tuple[str, ...]
    governed_campaign_id: str | None
    environment_identity: JsonObject | None


@dataclass(frozen=True, slots=True)
class ClaimRequest:
    selected_profile: str
    decision_path: Path
    diagnostic_path: Path
    exclusions_path: Path
    out_csv: Path
    out_md: Path
    pin_path: Path
    source_commit: str
    source_tree: str


def _text(row: dict[str, str], field: str, number: int) -> str:
    value = row.get(field, "").strip()
    if not value:
        raise ClaimMatrixError(f"diagnostic row {number}: missing {field}")
    return value


def _count(row: dict[str, str], field: str, number: int) -> int:
    """Read a sample count, treating an absent value as zero coverage."""
    if not row.get(field, "").strip():
        return 0
    return _integer(row, field, number)


def _integer(row: dict[str, str], field: str, number: int) -> int:
    value = _text(row, field, number)
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ClaimMatrixError(f"diagnostic row {number}: invalid {field} {value!r}") from exc
    if parsed < 0:
        raise ClaimMatrixError(f"diagnostic row {number}: negative {field}")
    return parsed


def load_diagnostics(path: Path) -> tuple[Scenario, ...]:
    """Parse held-out coverage, collapsing duplicate model rows."""
    scenarios: dict[tuple[str, int, str, str], Scenario] = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"dataset", "horizon", "mode", "well_or_group", "n_train", "n_test"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ClaimMatrixError(f"diagnostic CSV missing columns: {sorted(missing)}")
        for number, row in enumerate(reader, start=2):
            if row.get("fold_or_split", "test").strip() != "test":
                continue
            dataset, mode = _text(row, "dataset", number), _text(row, "mode", number)
            horizon, well = _integer(row, "horizon", number), row.get("well_or_group", "").strip()
            if dataset not in DATASETS or horizon not in HORIZONS or mode not in {"multi_well", "per_well"}:
                raise ClaimMatrixError(f"diagnostic row {number}: unsupported scenario identity")
            if mode == "per_well" and not well:
                raise ClaimMatrixError(f"diagnostic row {number}: per_well row missing well_or_group")
            candidate = Scenario(dataset, horizon, mode, well, _count(row, "n_train", number), _count(row, "n_test", number))
            key, current = (dataset, horizon, mode, well), scenarios.get((dataset, horizon, mode, well))
            if current is None or (candidate.n_train, candidate.n_test) > (current.n_train, current.n_test):
                scenarios[key] = candidate
    ordered = sorted(scenarios, key=lambda key: (key[0].encode(), key[1], key[2].encode(), key[3].encode()))
    return tuple(scenarios[key] for key in ordered)


def load_decision(path: Path) -> DecisionInput:
    """Parse the selection decision that gates publication."""
    try:
        payload = parse_json_value(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ClaimMatrixError(f"invalid decision JSON: {exc}") from exc
    if not is_json_object(payload):
        raise ClaimMatrixError("decision JSON must be an object")
    raw_decision = payload.get("decision")
    try:
        decision = Decision(raw_decision) if isinstance(raw_decision, str) else None
    except ValueError as exc:
        raise ClaimMatrixError(f"unsupported decision: {raw_decision!r}") from exc
    if decision is None:
        raise ClaimMatrixError("decision JSON missing decision")
    selected, raw_reasons = payload.get("selected_profile"), payload.get("hold_reasons", [])
    if not isinstance(raw_reasons, list) or not all(isinstance(reason, str) and reason for reason in raw_reasons):
        raise ClaimMatrixError("decision hold_reasons must be a string array")
    raw_campaign = payload.get("governed_campaign_id")
    if raw_campaign is not None and (not isinstance(raw_campaign, str) or CAMPAIGN_PATTERN.fullmatch(raw_campaign) is None):
        raise ClaimMatrixError("decision governed_campaign_id must match rrv1-forecasting-<UTC>")
    raw_environment = payload.get("environment_identity", payload.get("input_identity"))
    environment = raw_environment if is_json_object(raw_environment) else None
    reasons = tuple(reason for reason in raw_reasons if isinstance(reason, str))
    profile = selected if isinstance(selected, str) and selected else None
    campaign = raw_campaign if isinstance(raw_campaign, str) else None
    return DecisionInput(decision, profile, reasons, campaign, environment)


def _representatives(scenarios: tuple[Scenario, ...]) -> dict[str, Scenario]:
    resolved: dict[str, Scenario] = {}
    for dataset in DATASETS:
        candidates = [item for item in scenarios if item.dataset == dataset and item.mode == "per_well" and item.horizon == 7 and item.covered]
        if dataset == "ganymede":
            candidates = [item for item in candidates if item.well == FIXED_GANYMEDE_WELL]
        candidates.sort(key=lambda item: (-item.n_train, item.well.encode()))
        if not candidates:
            raise ClaimMatrixError(f"no covered h7 representative candidate for {dataset}")
        resolved[dataset] = candidates[0]
    return resolved


def _exclusions(path: Path, profile: str) -> tuple[MatrixRow, ...]:
    rows: list[MatrixRow] = []
    with path.open(newline="") as stream:
        for source in csv.DictReader(stream):
            raw_horizon = source.get("horizon", "").strip()
            try:
                horizon = int(raw_horizon)
            except ValueError as exc:
                raise ClaimMatrixError(f"sparse exclusion has invalid horizon {raw_horizon!r}") from exc
            wells = sorted((item.strip() for item in source.get("missing_scenarios", "").split(",") if item.strip()), key=str.encode)
            rows.extend(("exclusions", "", source.get("dataset", "").strip(), horizon, "per_well", well, "", profile, "", "", "excluded_sparse_data_coverage", source.get("reason", "")) for well in wells)
    return tuple(rows)


def _eligible(scenarios: tuple[Scenario, ...], excluded: dict[str, frozenset[str]]) -> tuple[Scenario, ...]:
    """Drop every per-well scenario whose well is sparse- or config-excluded."""
    return tuple(
        scenario
        for scenario in scenarios
        if scenario.mode != "per_well" or scenario.well not in excluded.get(scenario.dataset, frozenset())
    )


def _rows(scenarios: tuple[Scenario, ...], profile: str) -> tuple[MatrixRow, ...]:
    representatives = _representatives(scenarios)
    rows: list[MatrixRow] = []
    for dataset, item in representatives.items():
        rule = "fixed" if dataset == "ganymede" else "highest_n_train_h7_then_well_byte_order"
        rows.append(("representatives", "", dataset, 7, "per_well", item.well, "", profile, item.n_train, item.n_test, "selected_representative", rule))
    for scenario in scenarios:
        if not scenario.covered:
            continue
        priority = "P0" if scenario.mode == "multi_well" else "P1" if representatives[scenario.dataset].well == scenario.well else "P2"
        rows.extend(("matrix", priority, scenario.dataset, scenario.horizon, scenario.mode, scenario.well, model, profile, scenario.n_train, scenario.n_test, "planned_not_launched", "coverage_pass") for model in TRAINED_MODELS)
    rows.extend(("foundation_models", "", "", "", "zero_shot", "", model, "A0_current_baseline", "", "", "separate_not_profiled", "non-A0 profiles rejected for zero-shot models") for model in FOUNDATION_MODELS)
    return tuple(rows)


def _markdown(decision: DecisionInput, request: ClaimRequest, representatives: dict[str, Scenario] | None) -> str:
    if representatives is None:
        reasons = "\n".join(f"- `{reason}`" for reason in decision.hold_reasons) or "- `decision_not_promote`"
        return f"# Forecasting claim-grade HOLD\n\nStatus: `FORECASTING_PROFILE_HOLD`\n\nNo claim-grade matrix was emitted.\n\n## Blocking reasons\n\n{reasons}\n\n## Minimum evidence needed to lift HOLD\n\n- A PROMOTE decision with complete cross-venue confirmation and integrity gates.\n"
    resolved = "\n".join(f"- `{dataset}`: `{item.well}` (`n_train={item.n_train}` at h7)" for dataset, item in representatives.items())
    if decision.governed_campaign_id is None or decision.environment_identity is None:
        raise ClaimMatrixError("PROMOTE decision requires governed_campaign_id and environment identity")
    environment = json.dumps(decision.environment_identity, sort_keys=True, separators=(",", ":"))
    return f"# Forecasting claim-grade source pin\n\nStatus: `FORECASTING_CLAIM_GRADE_RERUN_READY`\n\n- Source commit: `{request.source_commit}`\n- Source tree: `{request.source_tree}`\n- Selected profile: `{request.selected_profile}`\n- Governed campaign id: `{decision.governed_campaign_id}`\n- Environment identity: `{environment}`\n- Launch status: `NOT_LAUNCHED`\n\n## Deterministic representatives\n\n{resolved}\n\n## Foundation models (separate)\n\n`chronos`, `timesfm`, and `tirex` remain zero-shot A0-only cells. They are not pooled with trained-model claim rows; non-A0 profiles are rejected by `utils/campaign.py`.\n"


def _source_pin(decision: DecisionInput, request: ClaimRequest, representatives: dict[str, Scenario]) -> str:
    if decision.governed_campaign_id is None or decision.environment_identity is None:
        raise ClaimMatrixError("PROMOTE decision requires governed_campaign_id and environment identity")
    environment = json.dumps(decision.environment_identity, sort_keys=True, separators=(",", ":"))
    resolved = "\n".join(f"- `{dataset}`: `{item.well}` (`n_train={item.n_train}`, `n_test={item.n_test}` at h7)" for dataset, item in representatives.items())
    return f"# Forecasting claim-grade source pin\n\nStatus: `FORECASTING_CLAIM_GRADE_RERUN_READY`\nLaunch status: `NOT_LAUNCHED`\n\n| Field | Value |\n| --- | --- |\n| Frozen source commit | `{request.source_commit}` |\n| Repository tree hash | `{request.source_tree}` |\n| Profile identity | `{request.selected_profile}` |\n| Environment identity | `{environment}` |\n| Governed campaign id | `{decision.governed_campaign_id}` |\n\n## Deterministic representative wells\n\n{resolved}\n\n## Launch policy\n\nNo command in this package has been executed. Executing the claim-grade reruns requires separate owner authorization.\n"


def generate_claim_package(request: ClaimRequest) -> None:
    """Generate a PROMOTE matrix or a HOLD stub without launching work."""
    decision = load_decision(request.decision_path)
    match decision.decision:
        case Decision.HOLD | Decision.KEEP_F0:
            request.out_md.parent.mkdir(parents=True, exist_ok=True)
            _ = request.out_md.write_text(_markdown(decision, request, None))
            request.out_csv.unlink(missing_ok=True)
            request.pin_path.unlink(missing_ok=True)
            return
        case Decision.PROMOTE:
            pass
        case _:
            assert_never(decision.decision)
    if decision.selected_profile != request.selected_profile:
        raise ClaimMatrixError("selected profile does not match PROMOTE decision")
    excluded = load_excluded_wells(request.exclusions_path)
    scenarios = _eligible(load_diagnostics(request.diagnostic_path), excluded)
    representatives = _representatives(scenarios)
    rows = (*_rows(scenarios, request.selected_profile), *_exclusions(request.exclusions_path, request.selected_profile))
    pin = _source_pin(decision, request, representatives)
    request.out_csv.parent.mkdir(parents=True, exist_ok=True)
    request.pin_path.parent.mkdir(parents=True, exist_ok=True)
    csv_rows = (FIELDNAMES, *rows)
    document = "".join(",".join(json.dumps(str(value)) for value in row) + "\n" for row in csv_rows)
    _ = request.out_csv.write_text(document)
    _ = request.out_md.write_text(_markdown(decision, request, representatives))
    _ = request.pin_path.write_text(pin)
