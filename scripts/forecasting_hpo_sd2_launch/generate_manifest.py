"""Generate the eight-cell HPO manifest without touching compute/config inputs.

Run from any directory. Relative paths in campaign.json are repository-relative.
Use --update-campaign to record the generated manifest path/hash in campaign.json.
The null campaign ID is a planning state only; todo 17 binds it before staging.
All eight cells are always emitted; excluded cells carry stage "excluded".
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import TypedDict, cast

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CAMPAIGN = Path(__file__).with_name("campaign.json")
PROFILE = "A1_missing_robust"
TRACK = "all_period"
# Order is deliberately cost-ascending, not lexical/model registry order.
# The fourth element is the science stage label, or "excluded" for cells the
# campaign keeps on the record but never schedules: the cell runner refuses
# them with CELL_STAGE_MISMATCH even if an array ever named them. The ganymede
# cells are excluded at this allocation (D8: no intra-trial checkpointing);
# campaign.json scope.excluded_cells carries the reasons.
CELL_MATRIX = (
    ("volve", "S4", "lstm", "s1"),
    ("volve", "S4", "deeponet", "s1"),
    ("volve", "S4", "tcn", "s1"),
    ("volve", "S4", "patchtst", "s1"),
    ("ganymede", "S1", "lstm", "excluded"),
    ("ganymede", "S1", "deeponet", "excluded"),
    ("ganymede", "S1", "tcn", "excluded"),
    ("ganymede", "S1", "patchtst", "excluded"),
)


class FileIdentity(TypedDict):
    path: str
    sha256: str


class DataIdentity(TypedDict):
    files: list[FileIdentity]
    fingerprints: dict[str, str]


class Science(TypedDict):
    trial_folds: int
    seed: int


class ManifestReference(TypedDict):
    local_path: str
    sha256: str


class Campaign(TypedDict):
    schema: str
    campaign: object
    data: DataIdentity
    science: Science
    manifest: ManifestReference


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def generate_manifest(campaign: Campaign) -> dict[str, object]:
    """Freeze identities and path templates; never select a measured chunk budget."""
    if campaign["schema"] != "fhpo-campaign-v1":
        raise ValueError("expected fhpo-campaign-v1")
    campaign_id: object = campaign["campaign"]
    if campaign_id is not None and (
        not isinstance(campaign_id, str)
        or re.fullmatch(r"fhpo-\d{8}T\d{6}Z", campaign_id) is None
    ):
        raise ValueError("campaign must be null or fhpo-<UTC>")
    identity = campaign_id or "<campaign-id>"
    cells: list[dict[str, object]] = []
    for index, (dataset, scenario, model, stage) in enumerate(CELL_MATRIX):
        cell = f"cell-{index:02d}"
        study = f"{dataset}_{model}_h7_{identity}_{PROFILE}_{TRACK}"
        chunk_output = f"${{ROOT}}/results/{cell}/chunk-CC/"
        artifact_suffix = f"{dataset}/{identity}/{PROFILE}/{TRACK}/{model}_h7.json"
        files = [entry for entry in campaign["data"]["files"]
                 if entry["path"].startswith(f"data/processed/{dataset}/")]
        fingerprint = campaign["data"]["fingerprints"][dataset]
        # One positive trial is a legal first-chunk argv exemplar, NOT the total
        # budget or a cost prediction. The launcher derives K from measured cost.
        command = (
            f"scripts/run_optuna_hpo.py --dataset {dataset} --models {model}"
            f" --horizon h7 --preprocessing-profile {PROFILE}"
            f" --evaluation-track {TRACK} --device cuda --campaign-id {identity}"
            " --no-summary --no-convergence-stop"
            " --storage-dir ${ROOT}/optuna --output-dir ${RESULT_ROOT}"
            f" --n-trials 1 --trial-folds {campaign['science']['trial_folds']}"
            " --no-final-eval"
        )
        cells.append({
            "array_index": index,
            "cell_id": f"fhpo-v1/{PROFILE}/{scenario}/{model}",
            "dataset": dataset,
            "scenario": scenario,
            "model": model,
            "horizon": "h7",
            "stage": stage,
            "preprocessing_profile": PROFILE,
            "evaluation_track": TRACK,
            "seed": campaign["science"]["seed"],
            "well_mode": "multi_well",
            "well_mode_configurable": False,
            "well_mode_note": (
                "Observed GanymedeDataset/VolveDataset constructor default "
                "mode=multi_well in src/offshore_dl/data/datasets.py; "
                "the forecasting HPO flows do not override it."
            ),
            "study_name": study,
            "expected_study_db_path": f"${{ROOT}}/optuna/{study}.db",
            "preflight_study_db_path": f"${{ROOT}}/preflight/optuna/{study}.db",
            "chunk_output_template": chunk_output,
            "chunk_artifact_template": chunk_output + artifact_suffix,
            "canonical_artifact_path": f"${{ROOT}}/results/{cell}/final/{model}_h7.json",
            "preflight_output_path": f"${{ROOT}}/preflight/{cell}",
            "preflight_artifact_path": f"${{ROOT}}/preflight/{cell}/{artifact_suffix}",
            "receipt_template": f"receipts/{cell}.chunk-CC.attempt-A.json",
            "preflight_receipt_template": f"receipts/preflight/{cell}.chunk-CC.attempt-A.json",
            "study_backup_template": f"${{ROOT}}/optuna/backups/{cell}.chunk-CC.db",
            "preflight_study_backup_template": f"${{ROOT}}/preflight/optuna/backups/{cell}.chunk-CC.db",
            "dataset_fingerprint": {"files": files, "sha256": fingerprint},
            "dataset_fingerprint_sha256": fingerprint,
            "compute_command_class": "first chunk",
            "compute_command": command,
        })
    return {"schema": "fhpo-manifest-v1", "campaign": campaign_id, "cells": cells}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    _ = parser.add_argument("--output", type=Path, help="default: campaign manifest.local_path")
    _ = parser.add_argument("--update-campaign", action="store_true",
                            help="record only manifest.local_path and manifest.sha256")
    args = parser.parse_args()
    campaign_path = cast(Path, args.campaign)
    campaign = cast(Campaign, json.loads(campaign_path.read_text(encoding="utf-8")))
    output = cast("Path | None", args.output) or REPO_ROOT / campaign["manifest"]["local_path"]
    content = json_bytes(generate_manifest(campaign))
    output.parent.mkdir(parents=True, exist_ok=True)
    _ = output.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    if cast(bool, args.update_campaign):
        resolved = output.resolve()
        try:
            recorded_path = str(resolved.relative_to(REPO_ROOT))
        except ValueError:
            recorded_path = str(resolved)
        campaign["manifest"] = {"local_path": recorded_path, "sha256": digest}
        _ = campaign_path.write_bytes(json_bytes(campaign))
    print(f"MANIFEST cells=8 sha256={digest} path={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
