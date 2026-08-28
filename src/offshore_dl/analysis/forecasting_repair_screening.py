from __future__ import annotations

import csv
import hashlib
import json
import shlex
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypedDict, final

from omegaconf import OmegaConf
from typing_extensions import override

from offshore_dl.data.forecasting_artifact_contract import (
    build_forecasting_artifact_contract,
)
from offshore_dl.data.forecasting_selection_identity import ForecastingWellSelection
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
)
from offshore_dl.utils.config import load_merged_config

Profile = Literal["A0_current_baseline", "A1_missing_robust", "A2_per_well_robust", "A3_log_target", "${CANDIDATE_PROFILE}"]
Tier = Literal["mandatory_local", "sd_confirmation", "optional_sd_tcn"]
Mode = Literal["multi_well", "per_well"]

PROFILES: Final[tuple[Profile, ...]] = ("A0_current_baseline", "A1_missing_robust", "A2_per_well_robust", "A3_log_target")
MODELS: Final = ("lstm", "patchtst")
LABEL: Final = "forecast-screen-f0-f3-202608"
REQUIRED_CELL_FIELDS: Final = frozenset({"cell_id", "source_commit", "repository_tree_hash", "dataset_fingerprint", "split_identity", "preprocessing_profile", "model_parameter_identity", "result_root", "log_path", "checkpoint_path", "validator_command", "expected_artifact_path", "resources", "seed"})


class Scenario(TypedDict):
    scenario_id: str
    dataset: Literal["ganymede", "volve"]
    mode: Mode
    well: str | None
    horizon: int


SCENARIOS: Final[tuple[Scenario, ...]] = (
    {"scenario_id": "S1", "dataset": "ganymede", "mode": "multi_well", "well": None, "horizon": 7},
    {"scenario_id": "S2", "dataset": "ganymede", "mode": "multi_well", "well": None, "horizon": 30},
    {"scenario_id": "S3", "dataset": "ganymede", "mode": "per_well", "well": "49/22-Z01Z", "horizon": 7},
    {"scenario_id": "S4", "dataset": "volve", "mode": "multi_well", "well": None, "horizon": 7},
    {"scenario_id": "S5", "dataset": "volve", "mode": "multi_well", "well": None, "horizon": 30},
)


class ScreeningCell(TypedDict):
    cell_id: str
    source_commit: str
    repository_tree_hash: str
    dataset_fingerprint: JsonObject
    split_identity: JsonObject
    preprocessing_profile: Profile
    model_parameter_identity: str
    result_root: str
    log_path: str
    checkpoint_path: None
    validator_command: str
    expected_artifact_path: str
    resources: JsonObject
    seed: int
    tier: Tier
    venue: Literal["local", "santos_dumont"]
    label: str
    scenario_id: str
    dataset: str
    mode: Mode
    well: str | None
    horizon: int
    model: str
    receipt_path: str
    run_command: str


class ScreeningPlan(TypedDict):
    schema: str
    source_commit: str
    repository_tree_hash: str
    campaign_id: str
    external_label: str
    checkpoint_disposition: str
    cells: list[ScreeningCell]


@dataclass(frozen=True, slots=True)
class ScreeningRequest:
    repo_root: Path
    external_root: Path
    source_commit: str
    campaign_id: str
    include_optional_tcn: bool
    include_sd_confirmation: bool


@dataclass(frozen=True, slots=True)
class _PlanContext:
    request: ScreeningRequest
    source_tree: str
    fingerprints: Mapping[str, JsonObject]


@dataclass(frozen=True, slots=True)
class _CellSpec:
    profile: Profile
    scenario: Scenario
    model: str
    tier: Tier


@final
class ScreeningPlanError(Exception):
    detail: str

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    @override
    def __str__(self) -> str:
        return self.detail


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _dataset_fingerprint(repo_root: Path, dataset: str) -> JsonObject:
    root = repo_root / "data" / "processed" / dataset
    files: list[JsonValue] = []
    for path in sorted(root.glob("*.parquet")):
        files.append({"path": path.relative_to(repo_root).as_posix(), "sha256": _sha256(path)})
    if not files:
        raise ScreeningPlanError(f"dataset fingerprint has no parquet files: {root}")
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"sha256": hashlib.sha256(canonical).hexdigest(), "files": files}


def _model_identity(repo_root: Path, model: str) -> str:
    merged = load_merged_config(repo_root / "configs/base.yaml", repo_root / f"configs/models/{model}.yaml")
    document = OmegaConf.to_yaml(merged, resolve=True, sort_keys=True)
    return hashlib.sha256(document.encode()).hexdigest()


def _source_tree(repo_root: Path, source_commit: str) -> str:
    try:
        completed = subprocess.run(["git", "-C", str(repo_root), "rev-parse", f"{source_commit}^{{tree}}"], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ScreeningPlanError(f"cannot resolve source commit {source_commit}: {exc}") from exc
    return completed.stdout.strip()


def _artifact_filename(scenario: Scenario) -> str:
    token = scenario["mode"] if scenario["well"] is None else "per_well_49%2F22-Z01Z"
    return f"{scenario['dataset']}_h{scenario['horizon']}_{token}.json"


def _cell(context: _PlanContext, spec: _CellSpec) -> ScreeningCell:
    request, profile, scenario, model, tier = context.request, spec.profile, spec.scenario, spec.model, spec.tier
    venue: Literal["local", "santos_dumont"] = "local" if tier == "mandatory_local" else "santos_dumont"
    label = "forecast-screen-sd-confirmation-202608" if tier == "sd_confirmation" else LABEL
    cell_id = f"{label}/{profile}/{scenario['scenario_id']}/{model}"
    ordinal = hashlib.sha256(f"{tier}:{cell_id}".encode()).hexdigest()[:12]
    base = request.external_root / ("screening" if venue == "local" else "santos_dumont") / label / ordinal
    result_root = base / "results"
    expected = result_root / request.campaign_id / profile / "all_period" / model / _artifact_filename(scenario)
    receipt = request.external_root / "receipts" / f"{cell_id}.receipt.json"
    arguments = ["python", f"scripts/run_production_{scenario['dataset']}.py", "--device", "cuda", "--models", model, "--horizons", str(scenario["horizon"]), "--modes", scenario["mode"], "--preprocessing-profile", profile, "--evaluation-track", "all_period", "--campaign-id", request.campaign_id, "--results-dir", str(result_root), "--no-mlflow", "--screening-only"]
    if scenario["well"] is not None:
        arguments.extend(("--wells", scenario["well"]))
    command = f"OFFSHORE_DL_SOURCE_COMMIT={request.source_commit} PYTHONPATH=src " + shlex.join(arguments)
    command = command.replace("'${CANDIDATE_PROFILE}'", '"${CANDIDATE_PROFILE}"')
    validator = f"PYTHONPATH=src python scripts/forecasting_repair_screening.py --manifest reports/forecasting_repair/forecasting_screening_manifest.json --validate-cell {shlex.quote(cell_id)}"
    resources: JsonObject = {"gpu": 1, "cpu": 8, "ram_gb": 40, "time": "04:00:00"}
    return {"cell_id": cell_id, "source_commit": request.source_commit, "repository_tree_hash": context.source_tree, "dataset_fingerprint": context.fingerprints[scenario["dataset"]], "split_identity": {"status": "recorded_post_run", "split_fingerprint": None}, "preprocessing_profile": profile, "model_parameter_identity": _model_identity(request.repo_root, model), "result_root": str(result_root), "log_path": str(base / "run.log"), "checkpoint_path": None, "validator_command": validator, "expected_artifact_path": str(expected), "resources": resources, "seed": 42, "tier": tier, "venue": venue, "label": label, "scenario_id": scenario["scenario_id"], "dataset": scenario["dataset"], "mode": scenario["mode"], "well": scenario["well"], "horizon": scenario["horizon"], "model": model, "receipt_path": str(receipt), "run_command": command}


def assert_collision_free(cells: Sequence[ScreeningCell]) -> None:
    for field in ("cell_id", "result_root", "log_path", "receipt_path"):
        values = [str(cell[field]) for cell in cells]
        if len(values) != len(set(values)):
            raise ScreeningPlanError(f"screening {field} collision")


def build_screening_plan(request: ScreeningRequest) -> ScreeningPlan:
    source_tree = _source_tree(request.repo_root, request.source_commit)
    fingerprints = {dataset: _dataset_fingerprint(request.repo_root, dataset) for dataset in ("ganymede", "volve")}
    context = _PlanContext(request, source_tree, fingerprints)
    cells = [_cell(context, _CellSpec(profile, scenario, model, "mandatory_local")) for profile in PROFILES for scenario in SCENARIOS for model in MODELS]
    if request.include_sd_confirmation:
        cells.extend(_cell(context, _CellSpec(profile, scenario, model, "sd_confirmation")) for profile in ("A0_current_baseline", "${CANDIDATE_PROFILE}") for scenario in (SCENARIOS[0], SCENARIOS[4]) for model in MODELS)
    if request.include_optional_tcn:
        cells.extend(_cell(context, _CellSpec(profile, scenario, "tcn", "optional_sd_tcn")) for profile in PROFILES for scenario in SCENARIOS)
    assert_collision_free(cells)
    if any("--screening-only" not in cell["run_command"] for cell in cells):
        raise ScreeningPlanError("screening command missing --screening-only")
    return {"schema": "forecasting-screening-v1", "source_commit": request.source_commit, "repository_tree_hash": source_tree, "campaign_id": request.campaign_id, "external_label": LABEL, "checkpoint_disposition": "none (ExperimentRunner does not pass checkpoint_dir; Trainer.save_checkpoint unreached)", "cells": cells}


def _canonical(payload: JsonValue | ScreeningPlan) -> str:
    return json.dumps(payload, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def write_receipt(cell: ScreeningCell, payload: Mapping[str, JsonValue], command: str, exit_code: int, duration_s: float) -> Path:
    expected = {"screening_only": True, "claim_grade": False, "promotion_allowed": False, "preprocessing_profile": cell["preprocessing_profile"]}
    if exit_code != 0 or any(payload.get(key) != value for key, value in expected.items()):
        raise ScreeningPlanError(f"receipt validation failed for {cell['cell_id']}")
    artifact = Path(cell["expected_artifact_path"])
    receipt: JsonObject = {"cell_id": cell["cell_id"], "command": command, "exit_code": exit_code, "duration_s": duration_s, "artifact_path": str(artifact), "artifact_sha256": _sha256(artifact), "preprocessing_profile": cell["preprocessing_profile"], "split_fingerprint": payload.get("split_fingerprint"), "source_commit": cell["source_commit"], "screening_only": True, "claim_grade": False, "promotion_allowed": False}
    path = Path(cell["receipt_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(_canonical(receipt), encoding="utf-8")
    return path


def write_screening_outputs(plan: ScreeningPlan, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "manifest": out_dir / "forecasting_screening_manifest.json",
        "matrix": out_dir / "forecasting_screening_matrix.csv",
        "slurm": out_dir / "forecasting_screening_slurm_plan.md",
        "commands": out_dir / "forecasting_screening_commands.sh",
    }
    _ = paths["manifest"].write_text(_canonical(plan), encoding="utf-8")
    fields = ("tier", "cell_id", "venue", "profile", "scenario", "dataset", "horizon", "mode", "well", "model", "seed", "result_root", "log_path", "receipt_path", "expected_artifact_path", "source_commit", "repository_tree_hash", "model_parameter_identity")
    with paths["matrix"].open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for cell in plan["cells"]:
            writer.writerow({"tier": cell["tier"], "cell_id": cell["cell_id"], "venue": cell["venue"], "profile": cell["preprocessing_profile"], "scenario": cell["scenario_id"], "dataset": cell["dataset"], "horizon": cell["horizon"], "mode": cell["mode"], "well": cell["well"] or "", "model": cell["model"], "seed": cell["seed"], "result_root": cell["result_root"], "log_path": cell["log_path"], "receipt_path": cell["receipt_path"], "expected_artifact_path": cell["expected_artifact_path"], "source_commit": cell["source_commit"], "repository_tree_hash": cell["repository_tree_hash"], "model_parameter_identity": cell["model_parameter_identity"]})
    counts = {tier: sum(cell["tier"] == tier for cell in plan["cells"]) for tier in ("mandatory_local", "sd_confirmation", "optional_sd_tcn")}
    _ = paths["slurm"].write_text("\n".join(("# Forecasting screening SLURM plan", "", "Planning artifact only; no jobs are submitted by this file.", "", f"- Source commit: `{plan['source_commit']}`", f"- Repository tree: `{plan['repository_tree_hash']}`", f"- Mandatory local cells: {counts['mandatory_local']}", f"- Santos Dumont confirmation cells: {counts['sd_confirmation']}", f"- Optional Santos Dumont TCN cells: {counts['optional_sd_tcn']}", "- Per cell: 1 GPU, 8 CPUs, 40 GiB RAM, 04:00:00", f"- Checkpoints: {plan['checkpoint_disposition']}", "- Array mapping: CSV row order, zero-based task index = data-row index.", "")), encoding="utf-8")
    shell = ["#!/usr/bin/env bash", "set -euo pipefail", "", 'if [ "${FORECASTING_SCREENING_EXECUTE:-0}" != "1" ]; then', '    echo "planning mode: not executing"', "    exit 0", "fi", "", "run_cell() {", "    local cell_id=$1 log_path=$2 command=$3", '    mkdir -p "$(dirname "${log_path}")"', "    local started=${SECONDS}", "    set +e", '    bash -c "${command}" >"${log_path}" 2>&1', "    local exit_code=$?", "    set -e", "    local duration=$((SECONDS - started))", '    PYTHONPATH=src python scripts/forecasting_repair_screening.py --manifest reports/forecasting_repair/forecasting_screening_manifest.json --validate-cell "${cell_id}" --command "${command}" --exit-code "${exit_code}" --duration-s "${duration}"', '    [ "${exit_code}" -eq 0 ]', "}", ""]
    shell.extend(f"run_cell {shlex.quote(cell['cell_id'])} {shlex.quote(cell['log_path'])} {shlex.quote(cell['run_command'])}" for cell in plan["cells"])
    _ = paths["commands"].write_text("\n".join(shell) + "\n", encoding="utf-8")
    return paths


def _text(candidate: JsonObject, field: str) -> str:
    value = candidate.get(field)
    if not isinstance(value, str) or not value:
        raise ScreeningPlanError(f"manifest cell field invalid: {field}")
    return value


def _parsed_cell(candidate: JsonObject) -> ScreeningCell:
    profile_values: tuple[Profile, ...] = (*PROFILES, "${CANDIDATE_PROFILE}")
    tier_values: tuple[Tier, ...] = ("mandatory_local", "sd_confirmation", "optional_sd_tcn")
    mode_values: tuple[Mode, ...] = ("multi_well", "per_well")
    venue_values: tuple[Literal["local", "santos_dumont"], ...] = ("local", "santos_dumont")
    profile_raw, tier_raw = _text(candidate, "preprocessing_profile"), _text(candidate, "tier")
    mode_raw, venue_raw = _text(candidate, "mode"), _text(candidate, "venue")
    if profile_raw not in profile_values or tier_raw not in tier_values or mode_raw not in mode_values or venue_raw not in venue_values:
        raise ScreeningPlanError("manifest cell has an unknown governed identity")
    profile = profile_values[profile_values.index(profile_raw)]
    tier = tier_values[tier_values.index(tier_raw)]
    mode = mode_values[mode_values.index(mode_raw)]
    venue = venue_values[venue_values.index(venue_raw)]
    fingerprint, split, resources = candidate.get("dataset_fingerprint"), candidate.get("split_identity"), candidate.get("resources")
    horizon, seed, well = candidate.get("horizon"), candidate.get("seed"), candidate.get("well")
    if not is_json_object(fingerprint) or not is_json_object(split) or not is_json_object(resources):
        raise ScreeningPlanError("manifest cell has invalid structured identity")
    if type(horizon) is not int or type(seed) is not int or (well is not None and not isinstance(well, str)) or candidate.get("checkpoint_path") is not None:
        raise ScreeningPlanError("manifest cell has invalid scalar identity")
    return ScreeningCell(cell_id=_text(candidate, "cell_id"), source_commit=_text(candidate, "source_commit"), repository_tree_hash=_text(candidate, "repository_tree_hash"), dataset_fingerprint=fingerprint, split_identity=split, preprocessing_profile=profile, model_parameter_identity=_text(candidate, "model_parameter_identity"), result_root=_text(candidate, "result_root"), log_path=_text(candidate, "log_path"), checkpoint_path=None, validator_command=_text(candidate, "validator_command"), expected_artifact_path=_text(candidate, "expected_artifact_path"), resources=resources, seed=seed, tier=tier, venue=venue, label=_text(candidate, "label"), scenario_id=_text(candidate, "scenario_id"), dataset=_text(candidate, "dataset"), mode=mode, well=well, horizon=horizon, model=_text(candidate, "model"), receipt_path=_text(candidate, "receipt_path"), run_command=_text(candidate, "run_command"))


def load_manifest_cell(manifest_path: Path, cell_id: str) -> ScreeningCell:
    value = parse_json_value(manifest_path.read_text(encoding="utf-8"))
    cells = value.get("cells") if is_json_object(value) else None
    if not isinstance(cells, list):
        raise ScreeningPlanError(f"invalid screening manifest: {manifest_path}")
    for candidate in cells:
        if is_json_object(candidate) and candidate.get("cell_id") == cell_id:
            return _parsed_cell(candidate)
    raise ScreeningPlanError(f"manifest cell not found: {cell_id}")


def validate_and_write_receipt(cell: ScreeningCell, command: str, exit_code: int, duration_s: float) -> Path:
    artifact = Path(cell["expected_artifact_path"])
    value = parse_json_value(artifact.read_text(encoding="utf-8"))
    if not is_json_object(value):
        raise ScreeningPlanError(f"artifact is not a JSON object: {artifact}")
    wells = value.get("selected_wells")
    if not isinstance(wells, list):
        raise ScreeningPlanError(f"artifact selected_wells invalid: {artifact}")
    selected_wells = tuple(well for well in wells if isinstance(well, str))
    if len(selected_wells) != len(wells):
        raise ScreeningPlanError(f"artifact selected_wells invalid: {artifact}")
    selection = ForecastingWellSelection(cell["dataset"], cell["mode"], selected_wells)
    _ = build_forecasting_artifact_contract(selection, cell["horizon"]).validate_existing(value, artifact)
    return write_receipt(cell, value, command, exit_code, duration_s)
