"""Tests for the local fsd2 campaign tooling (`scripts/forecasting_sd2_direct_launch`).

Synthetic artifacts use the tracked completion and validation seams, without mocks.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Literal, cast
from urllib.parse import quote

import pytest

from offshore_dl.data.forecasting_artifact_contract import (
    ContractValue,
    ForecastingSplitIdentity,
    build_forecasting_artifact_contract,
)
from offshore_dl.data.forecasting_selection_identity import ForecastingWellSelection

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "scripts/forecasting_sd2_direct_launch/fsd2_tools.py"
CAMPAIGN = "fsd2-20260914T000000Z"
CAMPAIGN_ID = "rrv1-forecasting-sd2-repaired-v1-20260828"
PIN = "9ae24a4b086b6fe0c5d17795d6a1a00b28010f3a"
PROFILES = (
    "A0_current_baseline",
    "A1_missing_robust",
    "A2_per_well_robust",
    "A3_log_target",
)
SCENARIOS: dict[str, tuple[str, Literal["multi_well", "per_well"], int, str | None]] = {
    "S1": ("ganymede", "multi_well", 7, None),
    "S2": ("ganymede", "multi_well", 30, None),
    "S3": ("ganymede", "per_well", 7, "49/22-Z01Z"),
    "S4": ("volve", "multi_well", 7, None),
    "S5": ("volve", "multi_well", 30, None),
}
WEIGHTS = {"S1": 1.0, "S2": 0.996693, "S3": 0.156376, "S4": 0.179936, "S5": 0.177101}
RETRY_DISPOSITIONS = ("failed_execution", "killed_walltime", "killed_external")
STAGES = (("s1", "0-1", 2, None), ("s2a", "2-15", 6, "GO-stage-2.json"),
          ("s2b", "16-29", 6, "GO-stage-2.json"), ("s3", "30-39", 6, "GO-stage-3.json"))


def _load_tools() -> ModuleType:
    spec = importlib.util.spec_from_file_location("fsd2_tools", TOOLS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


FSD2 = _load_tools()


def _run(*argv: str) -> int:
    main = cast(Callable[[list[str]], int], FSD2.__dict__["main"])
    return main(list(argv))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class Spec:
    index: int
    profile: str
    scenario: str
    model: str
    dataset: str
    mode: Literal["multi_well", "per_well"]
    horizon: int
    well: str | None

    @property
    def cell_id(self) -> str:
        return f"forecast-screen-repaired-v1/{self.profile}/{self.scenario}/{self.model}"

    @property
    def filename(self) -> str:
        token = (
            "multi_well"
            if self.mode == "multi_well"
            else f"per_well_{quote(self.well or '', safe='')}"
        )
        return f"{self.dataset}_h{self.horizon}_{token}.json"

    @property
    def artifact_path(self) -> str:
        return (
            f"results/cell-{self.index:02d}/{CAMPAIGN_ID}/{self.profile}"
            f"/all_period/{self.model}/{self.filename}"
        )

    @property
    def command(self) -> str:
        script = "run_production_volve.py" if self.dataset == "volve" else "run_production_ganymede.py"
        command = (
            f"scripts/{script} --device cuda --models {self.model} --horizons {self.horizon}"
            f" --modes {self.mode} --preprocessing-profile {self.profile}"
            f" --evaluation-track all_period --campaign-id {CAMPAIGN_ID}"
            " --results-dir ${RESULT_ROOT} --no-mlflow --screening-only --max-epochs 50"
        )
        return command if self.well is None else f"{command} --wells {self.well}"


def _specs() -> tuple[Spec, ...]:
    specs: list[Spec] = []
    for profile in PROFILES:
        for scenario, (dataset, mode, horizon, well) in SCENARIOS.items():
            for model in ("lstm", "patchtst"):
                specs.append(
                    Spec(len(specs), profile, scenario, model, dataset, mode, horizon, well)
                )
    return tuple(specs)


SPECS = _specs()


def _manifest_payload() -> dict[str, object]:
    cells = [
        {
            "array_index": spec.index,
            "cell_id": spec.cell_id,
            "venue": "santos_dumont2nd",
            "scenario_id": spec.scenario,
            "dataset": spec.dataset,
            "mode": spec.mode,
            "well": spec.well,
            "horizon": spec.horizon,
            "model": spec.model,
            "preprocessing_profile": spec.profile,
            "dataset_fingerprint": {"files": [{"path": "data/processed/x", "sha256": "a" * 64}],
                                    "sha256": "b" * 64},
            "dataset_fingerprint_sha256": "b" * 64,
            "compute_commit": PIN,
            "compute_tree": "6999521733f92071c6ee95ad87387c86b25b720c",
            "max_epochs": 50,
            "patience": 20,
            "seed": 42,
            "expected_artifact_path": spec.artifact_path,
            "compute_command": spec.command,
        }
        for spec in SPECS
    ]
    return {"schema": "offshore_dl.forecasting_screening_sd2_manifest", "schema_version": 1,
            "campaign_id": CAMPAIGN_ID, "cells": cells}


def _campaign_payload(manifest: Path) -> dict[str, object]:
    return {
        "schema": "fsd2-campaign-v1",
        "campaign": CAMPAIGN,
        "created_utc": "2026-09-14T00:00:00Z",
        "manifest": {"local_path": str(manifest), "sha256": _sha256(manifest)},
        "compute_source": {"commit": PIN, "tree": "6" * 40},
        "remote": {"ssh_alias": "sdumont", "user": "samarone.lima",
                   "root": f"/scratch/hubdigital_coppe/samarone.lima/{CAMPAIGN}"},
        "stages": [{"label": label, "array": array, "limit": limit, "gate": gate}
                   for label, array, limit, gate in STAGES],
        "budget": {"gate_hours": 65, "scenario_weights": WEIGHTS,
                   "canary_cells": {"lstm": 0, "patchtst": 1}},
        "retry": {"max_attempts": 2, "retry_dispositions": list(RETRY_DISPOSITIONS)},
        "science": {"seed": 42, "max_epochs": 50, "patience": 20, "screening_only": True,
                    "claim_grade": False},
    }


@pytest.fixture
def evid(tmp_path: Path) -> Path:
    root = tmp_path / "evid"
    for name in ("accounting", "receipts", "results", "retry", "submissions", "logs"):
        (root / name).mkdir(parents=True)
    manifest = root / "manifest.json"
    _ = manifest.write_text(json.dumps(_manifest_payload(), indent=1), encoding="utf-8")
    _ = (root / "campaign.json").write_text(
        json.dumps(_campaign_payload(manifest), indent=1), encoding="utf-8"
    )
    return root


def _sacct_line(
    array_job: int,
    index: int,
    state: str,
    *,
    exit_code: str = "0:0",
    elapsed: int = 1000,
    max_rss: str = "",
    stage: str = "s1",
) -> str:
    return "|".join(
        (
            str(array_job + index + 1),
            f"{array_job}_{index}",
            f"{CAMPAIGN}-{stage}",
            state,
            exit_code,
            str(elapsed),
            "2026-09-14T01:00:00",
            "2026-09-14T01:16:40",
            "sdumont2nd2001",
            max_rss,
            "billing=8,cpu=8,gres/gpu=1,mem=40G",
        )
    )


def _write_sacct(evid: Path, stage: str, lines: list[str]) -> None:
    _ = (evid / "accounting" / f"{stage}.sacct.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _stage_accounting(
    evid: Path,
    stage: str,
    indices: range,
    overrides: dict[int, tuple[str, str, int]] | None = None,
) -> int:
    """Write a full-stage sacct dump and parse it through the accounting subcommand."""
    table = overrides or {}
    lines: list[str] = []
    for index in indices:
        state, exit_code, elapsed = table.get(index, ("COMPLETED", "0:0", 1000))
        lines.append(
            _sacct_line(123, index, state, exit_code=exit_code, elapsed=elapsed, stage=stage)
        )
    _write_sacct(evid, stage, lines)
    return _run("accounting", "--evid", str(evid), "--stage", stage)


def _remote_artifact(spec: Spec, attempt: int) -> str:
    """The artifact's production path on the remote $ROOT (what the batch receipt records)."""
    suffix = spec.artifact_path[len(f"results/cell-{spec.index:02d}/") :]
    return (
        f"/scratch/hubdigital_coppe/samarone.lima/{CAMPAIGN}"
        f"/results/cell-{spec.index:02d}/attempt-{attempt}/{suffix}"
    )


def _receipt(
    evid: Path,
    index: int,
    attempt: int,
    disposition: str,
    *,
    artifact_sha256: str | None = None,
    exit_code: int = 0,
) -> None:
    spec = SPECS[index]
    payload = {
        "schema": "fsd2-cell-receipt-v1",
        "cell_id": spec.cell_id,
        "array_index": index,
        "attempt": attempt,
        "stage": "s1",
        "campaign": CAMPAIGN,
        "slurm_job_id": f"{123 + index + 1}",
        "slurm_array_job_id": "123",
        "slurm_array_task_id": index,
        "node": "sdumont2nd2001",
        "disposition": disposition,
        "gate_failed": disposition.partition(":")[2] or None,
        "exit_code": exit_code,
        "duration_s": 1000,
        "compute_command": spec.command,
        "compute_commit": PIN,
        "artifact_path": _remote_artifact(spec, attempt),
        "artifact_sha256": artifact_sha256,
        "epochs": 3,
        "split_fingerprint": None,
    }
    _ = (evid / "receipts" / f"cell-{index:02d}.attempt-{attempt}.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8"
    )


def _validated(
    evid: Path,
    index: int,
    status: str,
    *,
    attempts: int = 1,
    elapsed_s: int | None = 1000,
) -> None:
    spec = SPECS[index]
    payload = {
        "schema": "fsd2-validated-receipt-v1",
        "cell_id": spec.cell_id,
        "array_index": index,
        "status": status,
        "attempts": attempts,
        "chosen_attempt": attempts,
        "slurm_job_id": f"{123 + index + 1}",
        "slurm_array_job_id": "123",
        "node": "sdumont2nd2001",
        "elapsed_s": elapsed_s,
        "exit_code": 0,
        "command": spec.command,
        "duration_s": 1000,
        "artifact_path": f"/scratch/{spec.artifact_path}",
        "artifact_sha256": "c" * 64 if status == "validated" else None,
        "preprocessing_profile": spec.profile,
        "split_fingerprint": None,
        "epochs": 3,
        "source_commit": PIN,
        "screening_only": True,
        "claim_grade": False,
        "promotion_allowed": False,
        "nonclaim_reason": "screening_only",
        "error": None,
    }
    _ = (evid / "receipts" / f"cell-{index:02d}.validated.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8"
    )


def _artifact(
    evid: Path, index: int, attempt: int, *, patch: dict[str, object] | None = None
) -> str:
    spec = SPECS[index]
    suffix = spec.artifact_path[len(f"results/cell-{index:02d}/") :]
    target = evid / "results" / f"cell-{index:02d}" / f"attempt-{attempt}" / suffix
    target.parent.mkdir(parents=True, exist_ok=True)
    wells = ("49/22-Z01Z",) if spec.dataset == "ganymede" else ("NO_15_9-F-1_C",)
    selection = ForecastingWellSelection(spec.dataset, spec.mode, wells)
    contract = build_forecasting_artifact_contract(selection, spec.horizon)
    split = ForecastingSplitIdentity(
        spec.dataset, selection.selection_fingerprint, spec.mode, wells,
        "a" * 64, "f" * 64, tuple((well, "c" * 64) for well in wells),
        90, spec.horizon, 0, False,
    )
    metadata: dict[str, ContractValue] = {
        **selection.metadata(), **split.metadata(),
        "well_counts": {well: 1 for well in wells}, "length": len(wells),
    }
    prediction: list[ContractValue] = [0.0] * spec.horizon
    target_row: list[ContractValue] = [1.0] * spec.horizon
    payload = contract.complete_result_payload(
        {
            "status": "ok", "test_metrics": {"mae": 1.0}, "n_train": 3, "n_test": 1,
            "test_indices": [0], "test_predictions": [prediction],
            "test_targets": [target_row], "n_cv_folds": 1,
            "cv_fold_results": [{"fold_idx": 0, "metrics": {"mae": 1.0}, "n_train": 2, "n_val": 1}],
        }, metadata, target,
    )
    body: dict[str, object] = dict(payload)
    body.update(
        {
            "screening_only": True,
            "claim_grade": False,
            "promotion_allowed": False,
            "preprocessing_profile": spec.profile,
        }
    )
    body.update(patch or {})
    _ = target.write_text(json.dumps(body), encoding="utf-8")
    return _sha256(target)


def _json(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


def _rows(path: Path) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], json.loads(path.read_text(encoding="utf-8")))


def _authorize(evid: Path, stage: str, indices: list[int]) -> None:
    payload = {
        "schema": "fsd2-retry-authorization-v1",
        "campaign": CAMPAIGN,
        "stage": stage,
        "indices": indices,
        "reasons": {str(index): "batch:failed_execution" for index in indices},
        "validated_sha256": {str(index): "d" * 64 for index in indices},
        "utc": "2026-09-14T02:00:00Z",
    }
    _ = (evid / "retry" / f"{stage}.retry-authorization.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8"
    )


class TestTools:
    def test_01_accounting_parses_sacct_and_preflight_guards_inputs(
        self, evid: Path, tmp_path: Path
    ) -> None:
        missing = tmp_path / "missing-manifest"
        (missing / "accounting").mkdir(parents=True)
        _ = (missing / "campaign.json").write_text(
            (evid / "campaign.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        assert _run("accounting", "--evid", str(missing), "--stage", "s1") == 5
        tampered = tmp_path / "tampered-manifest"
        (tampered / "accounting").mkdir(parents=True)
        _ = (tampered / "campaign.json").write_text(
            (evid / "campaign.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        _ = (tampered / "manifest.json").write_text(
            (evid / "manifest.json").read_text(encoding="utf-8") + " ", encoding="utf-8"
        )
        assert _run("accounting", "--evid", str(tampered), "--stage", "s1") == 5

        lines = [_sacct_line(123, index, "COMPLETED", stage="s2a") for index in range(2, 7)]
        lines.append(_sacct_line(123, 7, "FAILED", exit_code="1:0", elapsed=1682, stage="s2a"))
        lines.append(_sacct_line(123, 8, "COMPLETED", max_rss="12.5M", stage="s2a"))
        lines.append(_sacct_line(123, 9, "TIMEOUT", exit_code="0:125", elapsed=43200, stage="s2a"))
        lines += [_sacct_line(123, index, "COMPLETED", stage="s2a") for index in range(10, 13)]
        _write_sacct(evid, "s2a", lines)
        assert _run("accounting", "--evid", str(evid), "--stage", "s2a") == 0
        rows = _rows(evid / "accounting" / "s2a.json")
        assert len(rows) == 11
        assert [row["array_index"] for row in rows] == list(range(2, 13))
        failed = next(row for row in rows if row["array_index"] == 7)
        assert (failed["state"], failed["exit_code"], failed["elapsed_s"]) == ("FAILED", "1:0", 1682)
        timeout = next(row for row in rows if row["array_index"] == 9)
        assert (timeout["state"], timeout["elapsed_s"]) == ("TIMEOUT", 43200)
        assert next(row for row in rows if row["array_index"] == 8)["max_rss_kib"] == 12800
        assert failed["max_rss_kib"] is None
        assert failed["array_job_id"] == "123" and failed["node"] == "sdumont2nd2001"

    def test_02_failed_indices_empty_when_every_cell_validated(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _stage_accounting(evid, "s2a", range(2, 16)) == 0
        for index in range(2, 16):
            _validated(evid, index, "validated")
        _ = capsys.readouterr()
        assert _run("failed-indices", "--evid", str(evid), "--stage", "s2a") == 0
        assert capsys.readouterr().out == "\n"

    def test_03_failed_indices_lists_failed_and_timeout(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        overrides = {7: ("FAILED", "1:0", 1682), 9: ("TIMEOUT", "0:125", 43200)}
        assert _stage_accounting(evid, "s2a", range(2, 16), overrides) == 0
        for index in range(2, 16):
            _validated(evid, index, "retry_pending" if index in overrides else "validated")
        _ = capsys.readouterr()
        assert _run("failed-indices", "--evid", str(evid), "--stage", "s2a") == 0
        assert capsys.readouterr().out.strip() == "7,9"

    def test_04_failed_indices_rejects_a_running_row(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _stage_accounting(evid, "s2a", range(2, 16), {5: ("RUNNING", "0:0", 900)}) == 0
        for index in range(2, 16):
            _validated(evid, index, "validated")
        _ = capsys.readouterr()
        assert _run("failed-indices", "--evid", str(evid), "--stage", "s2a") == 2
        assert "NOT_TERMINAL" in capsys.readouterr().err

    def test_05_failed_indices_rejects_a_missing_index(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        lines = [
            _sacct_line(123, index, "COMPLETED", stage="s2a") for index in range(2, 15)
        ]
        _write_sacct(evid, "s2a", lines)
        assert _run("accounting", "--evid", str(evid), "--stage", "s2a") == 0
        for index in range(2, 15):
            _validated(evid, index, "validated")
        _ = capsys.readouterr()
        assert _run("failed-indices", "--evid", str(evid), "--stage", "s2a") == 2
        assert "missing=[15]" in capsys.readouterr().err

    def test_06_oracle_rejection_reaches_the_retry_authorization(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        overrides = {9: ("FAILED", "1:0", 1682)}
        assert _stage_accounting(evid, "s2a", range(2, 16), overrides) == 0
        for index in range(2, 16):
            _validated(evid, index, "validated")
        _validated(evid, 7, "retry_pending")
        _validated(evid, 9, "retry_pending")
        _receipt(evid, 7, 1, "artifact_ready", artifact_sha256="a" * 64)
        _receipt(evid, 9, 1, "failed_execution", exit_code=1)
        _ = capsys.readouterr()
        assert _run(
            "failed-indices", "--evid", str(evid), "--stage", "s2a", "--write-authorization"
        ) == 0
        assert capsys.readouterr().out.strip() == "7,9"
        payload = _json(evid / "retry" / "s2a.retry-authorization.json")
        assert payload["schema"] == "fsd2-retry-authorization-v1"
        assert payload["indices"] == [7, 9]
        assert payload["reasons"] == {"7": "oracle_rejected", "9": "batch:failed_execution"}
        hashes = cast(dict[str, object], payload["validated_sha256"])
        assert hashes["7"] == _sha256(evid / "receipts" / "cell-07.validated.json")
        assert hashes["9"] == _sha256(evid / "receipts" / "cell-09.validated.json")

    def test_07_cancelled_row_with_killed_external_is_retryable(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        overrides = {9: ("CANCELLED by 12345", "0:15", 4200)}
        assert _stage_accounting(evid, "s2a", range(2, 16), overrides) == 0
        for index in range(2, 16):
            _validated(evid, index, "validated")
        _validated(evid, 9, "retry_pending")
        _receipt(evid, 9, 1, "killed_external", exit_code=143)
        _ = capsys.readouterr()
        assert _run("failed-indices", "--evid", str(evid), "--stage", "s2a") == 0
        assert capsys.readouterr().out.strip() == "9"

    def test_08_cancelled_row_without_a_receipt_exits_3(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        overrides = {9: ("CANCELLED by 12345", "0:15", 4200)}
        assert _stage_accounting(evid, "s2a", range(2, 16), overrides) == 0
        for index in range(2, 16):
            _validated(evid, index, "validated")
        _validated(evid, 9, "not_terminal", elapsed_s=None)
        _ = capsys.readouterr()
        assert _run("failed-indices", "--evid", str(evid), "--stage", "s2a") == 3
        assert "CANCELLED_REQUIRES_DISPOSITION cell-09" in capsys.readouterr().err

    def test_09_contract_violation_on_attempt_1_is_retry_pending(self, evid: Path) -> None:
        assert _stage_accounting(evid, "s1", range(2)) == 0
        sha = _artifact(evid, 0, 1, patch={"n_train": 0})
        _receipt(evid, 0, 1, "artifact_ready", artifact_sha256=sha)
        assert _run("validate", "--evid", str(evid), "--cell", "00") == 0
        payload = _json(evid / "receipts" / "cell-00.validated.json")
        assert payload["status"] == "retry_pending"
        assert payload["chosen_attempt"] == 1 and payload["attempts"] == 1
        assert "contract_rejected" in cast(str, payload["error"])
        assert payload["artifact_sha256"] == sha
        validator = cast(dict[str, object], payload["validator"])
        assert validator["module"] == "offshore_dl.data.forecasting_artifact_contract"
        assert len(cast(str, validator["module_sha256"])) == 64

    def test_10_contract_violation_on_attempt_2_is_failed_execution(self, evid: Path) -> None:
        assert _stage_accounting(evid, "s1", range(2)) == 0
        _authorize(evid, "s1", [0])
        _write_sacct(evid, "rs1", [_sacct_line(456, 0, "COMPLETED", elapsed=1900, stage="rs1")])
        assert _run("accounting", "--evid", str(evid), "--stage", "rs1") == 0
        first = _artifact(evid, 0, 1, patch={"n_train": 0})
        _receipt(evid, 0, 1, "artifact_ready", artifact_sha256=first)
        second = _artifact(evid, 0, 2, patch={"n_test": 0})
        _receipt(evid, 0, 2, "artifact_ready", artifact_sha256=second)
        assert _run("validate", "--evid", str(evid), "--cell", "00") == 0
        payload = _json(evid / "receipts" / "cell-00.validated.json")
        assert payload["status"] == "failed_execution"
        assert payload["attempts"] == 2 and payload["chosen_attempt"] == 2
        assert "contract_rejected" in cast(str, payload["error"])

    def test_11_claim_grade_artifact_is_never_validated(self, evid: Path) -> None:
        assert _stage_accounting(evid, "s1", range(2)) == 0
        sha = _artifact(evid, 0, 1, patch={"claim_grade": True})
        _receipt(evid, 0, 1, "artifact_ready", artifact_sha256=sha)
        assert _run("validate", "--evid", str(evid), "--cell", "00") == 0
        payload = _json(evid / "receipts" / "cell-00.validated.json")
        assert payload["status"] != "validated"
        error = cast(str, payload["error"])
        assert "flag_violation" in error and "claim_grade" in error

    def test_12_go_stage_2_matches_the_hand_computed_budget(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _stage_accounting(
            evid, "s1", range(2), {0: ("COMPLETED", "0:0", 1682), 1: ("COMPLETED", "0:0", 8372)}
        ) == 0
        _validated(evid, 0, "validated", elapsed_s=1682)
        _validated(evid, 1, "validated", elapsed_s=8372)
        _ = capsys.readouterr()
        assert _run("go", "--evid", str(evid), "--stage", "2") == 0
        assert capsys.readouterr().out.strip() == "GO stage=2 total=28.041"
        payload = _json(evid / "GO-stage-2.json")
        assert payload["schema"] == "fsd2-go-v1" and payload["decision"] == "GO"
        assert payload["consumed_hours"] == 2.793
        assert payload["projected_hours"] == 25.248
        assert payload["total_hours"] == 28.041
        assert payload["t_lstm_s"] == 1682 and payload["t_patchtst_s"] == 8372
        assert payload["gate_hours"] == 65
        assert payload["validated_cells"] == [0, 1] and payload["terminal_cells"] == [0, 1]
        assert cast(dict[str, object], payload["accounting_sha256s"])["s1.json"] == _sha256(
            evid / "accounting" / "s1.json"
        )

    def test_13_go_stage_2_refuses_a_projection_above_the_gate(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _stage_accounting(
            evid, "s1", range(2), {0: ("COMPLETED", "0:0", 1682), 1: ("COMPLETED", "0:0", 25000)}
        ) == 0
        _validated(evid, 0, "validated", elapsed_s=1682)
        _validated(evid, 1, "validated", elapsed_s=25000)
        _ = capsys.readouterr()
        assert _run("go", "--evid", str(evid), "--stage", "2") == 4
        assert capsys.readouterr().out.strip() == "NO_GO stage=2 reason=BUDGET_STOP"
        payload = _json(evid / "GO-stage-2.json")
        assert payload["decision"] == "NO_GO" and payload["reason"] == "BUDGET_STOP"
        assert cast(float, payload["total_hours"]) > 65

    def test_14_go_stage_3_refuses_a_non_terminal_cell(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _stage_accounting(
            evid, "s1", range(2), {0: ("COMPLETED", "0:0", 1682), 1: ("COMPLETED", "0:0", 8372)}
        ) == 0
        _validated(evid, 0, "validated", elapsed_s=1682)
        _validated(evid, 1, "validated", elapsed_s=8372)
        for index in range(2, 29):
            _validated(evid, index, "validated")
        _ = capsys.readouterr()
        assert _run("go", "--evid", str(evid), "--stage", "3") == 4
        assert capsys.readouterr().out.strip() == "NO_GO stage=3 reason=NOT_TERMINAL"
        assert not (evid / "GO-stage-3.json").exists()
        payload = _json(evid / "NO_GO-stage-3.json")
        assert payload["decision"] == "NO_GO" and payload["reason"] == "NOT_TERMINAL"
        assert payload["pending_cells"] == [29]
        assert len(cast(list[object], payload["terminal_cells"])) == 29

    def test_15_close_with_forty_validated_cells_is_recovered(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        for spec in SPECS:
            _validated(evid, spec.index, "validated")
        _ = capsys.readouterr()
        assert _run("close", "--evid", str(evid)) == 0
        assert "classification=TASK24_RECOVERED" in capsys.readouterr().out
        payload = _json(evid / "classification.json")
        assert payload["classification"] == "TASK24_RECOVERED"
        assert payload["validated"] == 40 and payload["failed"] == 0
        assert payload["stop_reason"] is None and payload["stopping_todo"] is None
        assert payload["sibling_noninterference_checks"] == "passed"
        matrix = (evid / "matrix.csv").read_text(encoding="utf-8").splitlines()
        assert len(matrix) == 41 and matrix[0].startswith("array_index,cell_id,model")
        assert matrix[1].split(",")[:3] == ["00", SPECS[0].cell_id, "lstm"]
        listing = (evid / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
        recorded = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in listing}
        assert str(evid / "matrix.csv") in recorded
        assert recorded[str(evid / "classification.json")] == _sha256(
            evid / "classification.json"
        )
        assert str(evid / "MANIFEST.sha256") not in recorded

    def test_16_close_with_one_twice_attempted_failure_is_shortfall(self, evid: Path) -> None:
        for spec in SPECS:
            _validated(evid, spec.index, "validated")
        _validated(evid, 39, "failed_execution", attempts=2, elapsed_s=4200)
        assert _run("close", "--evid", str(evid)) == 0
        payload = _json(evid / "classification.json")
        assert payload["classification"] == "TASK24_CLOSED_WITH_SHORTFALL"
        assert payload["validated"] == 39 and payload["failed"] == 1

    def test_17_close_with_a_single_attempt_failure_is_not_closed(self, evid: Path) -> None:
        for spec in SPECS:
            _validated(evid, spec.index, "validated")
        _validated(evid, 39, "failed_execution", attempts=1, elapsed_s=4200)
        assert _run("close", "--evid", str(evid)) == 0
        payload = _json(evid / "classification.json")
        assert payload["classification"] == "TASK24_NOT_CLOSED"
        assert payload["failed"] == 1 and payload["stop_reason"] is None

    def test_18_close_with_a_non_terminal_cell_is_not_closed(self, evid: Path) -> None:
        for spec in SPECS:
            _validated(evid, spec.index, "validated")
        _validated(evid, 39, "not_terminal", attempts=0, elapsed_s=None)
        assert _run("close", "--evid", str(evid)) == 0
        payload = _json(evid / "classification.json")
        assert payload["classification"] == "TASK24_NOT_CLOSED"
        assert payload["not_terminal"] == 1 and payload["validated"] == 39

    def test_19_close_with_a_stop_reason_records_the_stopping_todo(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _validated(evid, 0, "validated", elapsed_s=1682)
        _validated(evid, 1, "validated", elapsed_s=8372)
        _ = capsys.readouterr()
        assert _run(
            "close", "--evid", str(evid), "--stop-reason", "BUDGET_STOP", "--stopping-todo", "10"
        ) == 0
        assert "classification=TASK24_NOT_CLOSED" in capsys.readouterr().out
        payload = _json(evid / "classification.json")
        assert payload["classification"] == "TASK24_NOT_CLOSED"
        assert payload["stop_reason"] == "BUDGET_STOP" and payload["stopping_todo"] == 10
        assert payload["validated"] == 2 and payload["not_terminal"] == 38
        assert _run("close", "--evid", str(evid)) == 0
        assert _json(evid / "classification.json")["stop_reason"] == "BUDGET_STOP"

    def test_20_attempt_1_is_never_reselected_after_a_failed_retry(self, evid: Path) -> None:
        assert _stage_accounting(evid, "s1", range(2)) == 0
        first = _artifact(evid, 0, 1, patch={"n_train": 0})
        _receipt(evid, 0, 1, "artifact_ready", artifact_sha256=first)
        _receipt(evid, 0, 2, "failed_execution", exit_code=1)
        assert _run("validate", "--evid", str(evid), "--cell", "00") == 0
        payload = _json(evid / "receipts" / "cell-00.validated.json")
        assert payload["status"] == "failed_execution"
        assert payload["attempts"] == 2 and payload["chosen_attempt"] == 2
        assert payload["error"] == "batch:failed_execution"

    def test_21_a_passing_retry_validates_on_attempt_2(self, evid: Path) -> None:
        assert _stage_accounting(evid, "s1", range(2)) == 0
        _authorize(evid, "s1", [0])
        _write_sacct(evid, "rs1", [_sacct_line(456, 0, "COMPLETED", elapsed=1900, stage="rs1")])
        assert _run("accounting", "--evid", str(evid), "--stage", "rs1") == 0
        first = _artifact(evid, 0, 1, patch={"n_train": 0})
        _receipt(evid, 0, 1, "artifact_ready", artifact_sha256=first)
        second = _artifact(evid, 0, 2)
        _receipt(evid, 0, 2, "artifact_ready", artifact_sha256=second)
        assert _run("validate", "--evid", str(evid), "--cell", "00") == 0
        payload = _json(evid / "receipts" / "cell-00.validated.json")
        assert payload["status"] == "validated" and payload["chosen_attempt"] == 2
        assert payload["attempts"] == 2 and payload["elapsed_s"] == 1900
        assert payload["artifact_sha256"] == second and payload["error"] is None
        assert payload["screening_only"] is True and payload["claim_grade"] is False
        assert payload["source_commit"] == PIN

    def test_22_close_on_a_bootstrap_only_bundle_is_honest(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _ = capsys.readouterr()
        assert _run("close", "--evid", str(evid)) == 0
        assert "classification=TASK24_NOT_CLOSED" in capsys.readouterr().out
        payload = _json(evid / "classification.json")
        assert payload["classification"] == "TASK24_NOT_CLOSED"
        assert payload["not_terminal"] == 40 and payload["consumed_hours"] == 0.0
        assert payload["validated"] == 0 and payload["stop_reason"] is None
        matrix = (evid / "matrix.csv").read_text(encoding="utf-8").splitlines()
        assert len(matrix) == 41
        assert {line.split(",")[6] for line in matrix[1:]} == {"not_terminal"}

    def test_23_retry_accounting_feeds_consumed_hours_and_canary_timing(
        self, evid: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _stage_accounting(
            evid, "s1", range(2), {0: ("FAILED", "1:0", 1682), 1: ("COMPLETED", "0:0", 8372)}
        ) == 0
        _authorize(evid, "s1", [0])
        _write_sacct(evid, "rs1", [_sacct_line(456, 0, "COMPLETED", elapsed=1900, stage="rs1")])
        assert _run("accounting", "--evid", str(evid), "--stage", "rs1") == 0
        _receipt(evid, 0, 1, "failed_execution", exit_code=1)
        second = _artifact(evid, 0, 2)
        _receipt(evid, 0, 2, "artifact_ready", artifact_sha256=second)
        assert _run("validate", "--evid", str(evid), "--cell", "00") == 0
        validated = _json(evid / "receipts" / "cell-00.validated.json")
        assert validated["status"] == "validated" and validated["chosen_attempt"] == 2
        assert validated["elapsed_s"] == 1900
        _validated(evid, 1, "validated", elapsed_s=8372)
        _ = capsys.readouterr()
        assert _run("go", "--evid", str(evid), "--stage", "2") == 0
        payload = _json(evid / "GO-stage-2.json")
        assert payload["decision"] == "GO"
        assert payload["consumed_hours"] == round((1682 + 8372 + 1900) / 3600, 3) == 3.321
        assert payload["t_lstm_s"] == 1900 and payload["t_patchtst_s"] == 8372
        _ = capsys.readouterr()
        _write_sacct(
            evid,
            "rs1",
            [
                _sacct_line(456, 0, "COMPLETED", elapsed=1900, stage="rs1"),
                _sacct_line(456, 5, "COMPLETED", elapsed=1200, stage="rs1"),
            ],
        )
        assert _run("accounting", "--evid", str(evid), "--stage", "rs1") == 2
        assert "INDEX_OUT_OF_STAGE rs1 5" in capsys.readouterr().err

    def test_24_oracle_checks_the_remote_production_path_not_the_fetched_path(
        self, evid: Path
    ) -> None:
        # Regression: the artifact records the remote /scratch/... path it was
        # produced at; validate must hand that contract-derived path to the
        # oracle, not the local fetched copy's path.
        assert _stage_accounting(evid, "s1", range(2)) == 0
        remote = _remote_artifact(SPECS[0], 1)
        sha = _artifact(evid, 0, 1, patch={"output_path": remote})
        _receipt(evid, 0, 1, "artifact_ready", artifact_sha256=sha)
        assert _run("validate", "--evid", str(evid), "--cell", "00") == 0
        payload = _json(evid / "receipts" / "cell-00.validated.json")
        assert payload["status"] == "validated"
        assert payload["error"] is None and payload["artifact_sha256"] == sha

        wrong = _artifact(evid, 1, 1, patch={"output_path": "/scratch/elsewhere/x.json"})
        _receipt(evid, 1, 1, "artifact_ready", artifact_sha256=wrong)
        assert _run("validate", "--evid", str(evid), "--cell", "01") == 0
        rejected = _json(evid / "receipts" / "cell-01.validated.json")
        assert rejected["status"] == "retry_pending"
        assert "contract_rejected" in cast(str, rejected["error"])
        assert "output_path" in cast(str, rejected["error"])

        receipt_path = evid / "receipts" / "cell-02.attempt-1.json"
        sha2 = _artifact(evid, 2, 1, patch={"output_path": _remote_artifact(SPECS[2], 1)})
        _receipt(evid, 2, 1, "artifact_ready", artifact_sha256=sha2)
        receipt = _json(receipt_path)
        receipt["artifact_path"] = "/scratch/forged/cell-02.json"
        _ = receipt_path.write_text(json.dumps(receipt, indent=1), encoding="utf-8")
        assert _run("validate", "--evid", str(evid), "--cell", "02") == 0
        forged = _json(evid / "receipts" / "cell-02.validated.json")
        assert forged["status"] == "retry_pending"
        assert "artifact_path_mismatch" in cast(str, forged["error"])

        campaign_path = evid / "campaign.json"
        campaign = _json(campaign_path)
        cast(dict[str, object], campaign["remote"]).pop("root")
        _ = campaign_path.write_text(json.dumps(campaign, indent=1), encoding="utf-8")
        sha3 = _artifact(evid, 3, 1, patch={"output_path": _remote_artifact(SPECS[3], 1)})
        _receipt(evid, 3, 1, "artifact_ready", artifact_sha256=sha3)
        assert _run("validate", "--evid", str(evid), "--cell", "03") == 0
        missing = _json(evid / "receipts" / "cell-03.validated.json")
        assert missing["status"] == "retry_pending"
        assert "artifact_path_mismatch" in cast(str, missing["error"])
