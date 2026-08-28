"""Shared fixture builders for the forecasting claim-matrix test suites."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

from src.offshore_dl.analysis.forecasting_repair_claim_matrix import ClaimRequest

REPO_ROOT: Final = Path(__file__).parents[1]
SCRIPT: Final = REPO_ROOT / "scripts/forecasting_repair_claim_matrix.py"
ENV: Final = {
    "PYTHONPATH": str(REPO_ROOT / "src"),
    "PATH": os.environ.get("PATH", ""),
}
DATASETS: Final = ("ganymede", "volve", "spe_berg", "inner_mongolia")
HORIZONS: Final = (7, 14, 30, 90)
MODELS: Final = ("lstm", "deeponet", "patchtst", "tcn")
WELLS: Final = {
    "ganymede": ("49/22-Z01Z", "49/22-Z02Z"),
    "volve": ("NO_15_9-F-1_C", "NO_15_9-F-11_H"),
    "spe_berg": ("well_1", "well_3"),
    "inner_mongolia": ("54-16X", "54-21X"),
}
FIELDS: Final = (
    "dataset",
    "horizon",
    "mode",
    "well_or_group",
    "model",
    "fold_or_split",
    "n_train",
    "n_test",
)
SPARSE_EXCLUSIONS_CSV: Final = (
    "dataset,horizon,mode,missing_scenarios,missing_model_rows,reason\n"
    'inner_mongolia,90,per_well,"57-14X, 57-15X",14,sparse\n'
    'spe_berg,90,per_well,"well_11, well_2",14,sparse\n'
    "volve,90,per_well,NO_15_9-F-5_AH,7,sparse\n"
)


def write_diagnostics(path: Path, rows: list[dict[str, str | int]]) -> None:
    """Write a diagnostic table in the todo-7 column contract."""
    csv_rows = (FIELDS, *(tuple(row[field] for field in FIELDS) for row in rows))
    document = "".join(",".join(json.dumps(str(value)) for value in row) + "\n" for row in csv_rows)
    _ = path.write_text(document)


def diagnostic_rows() -> list[dict[str, str | int]]:
    """Build covered multi-well and per-well rows for every dataset and horizon."""
    rows: list[dict[str, str | int]] = []
    for dataset in DATASETS:
        for horizon in HORIZONS:
            rows.append(
                {
                    "dataset": dataset,
                    "horizon": horizon,
                    "mode": "multi_well",
                    "well_or_group": "",
                    "model": "lstm",
                    "fold_or_split": "test",
                    "n_train": 1000,
                    "n_test": 300,
                }
            )
            for well_index, well in enumerate(WELLS[dataset]):
                rows.append(
                    {
                        "dataset": dataset,
                        "horizon": horizon,
                        "mode": "per_well",
                        "well_or_group": well,
                        "model": "lstm",
                        "fold_or_split": "test",
                        "n_train": 800 - well_index,
                        "n_test": 200,
                    }
                )
    return rows


def dominant_row(dataset: str, well: str, horizon: int) -> dict[str, str | int]:
    """Build a per-well row whose coverage outranks every fixture well."""
    return {
        "dataset": dataset,
        "horizon": horizon,
        "mode": "per_well",
        "well_or_group": well,
        "model": "lstm",
        "fold_or_split": "test",
        "n_train": 9999,
        "n_test": 9999,
    }


def write_inputs(root: Path, decision: str = "PROMOTE") -> tuple[Path, Path, Path]:
    """Write the diagnostic, sparse-exclusion and decision inputs."""
    diagnostic = root / "diagnostic.csv"
    write_diagnostics(diagnostic, diagnostic_rows())
    exclusions = root / "exclusions.csv"
    _ = exclusions.write_text(SPARSE_EXCLUSIONS_CSV)
    decision_path = root / "decision.json"
    _ = decision_path.write_text(
        json.dumps(
            {
                "decision": decision,
                "selected_profile": "A2_per_well_robust" if decision == "PROMOTE" else None,
                "hold_reasons": [] if decision == "PROMOTE" else ["cross_venue_confirmation_unavailable"],
                "governed_campaign_id": "rrv1-forecasting-20260827T120000Z",
                "environment_identity": {"python": "3.11.14", "lock_sha256": "abc"},
            }
        )
    )
    return diagnostic, exclusions, decision_path


def request(root: Path, decision_path: Path, diagnostic: Path, exclusions: Path) -> ClaimRequest:
    """Build a claim request whose outputs live under the given root."""
    return ClaimRequest(
        selected_profile="A2_per_well_robust",
        decision_path=decision_path,
        diagnostic_path=diagnostic,
        exclusions_path=exclusions,
        out_csv=root / "matrix.csv",
        out_md=root / "source-pin.md",
        pin_path=root / "forecasting_claim_grade_source_pin.md",
        source_commit="a" * 40,
        source_tree="b" * 40,
    )


def run_cli(
    decision: Path,
    outputs: tuple[Path, Path, Path],
    diagnostic: Path,
    exclusions: Path,
) -> subprocess.CompletedProcess[str]:
    """Invoke the CLI with explicit inputs and outputs."""
    out_csv, out_md, pin = outputs
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--selected-profile",
            "A2_per_well_robust",
            "--decision-json",
            str(decision),
            "--diagnostic-csv",
            str(diagnostic),
            "--sparse-exclusions",
            str(exclusions),
            "--out-csv",
            str(out_csv),
            "--out-md",
            str(out_md),
            "--out-pin",
            str(pin),
            "--source-commit",
            "a" * 40,
            "--source-tree",
            "b" * 40,
        ],
        check=False,
        capture_output=True,
        text=True,
        env=ENV,
    )
