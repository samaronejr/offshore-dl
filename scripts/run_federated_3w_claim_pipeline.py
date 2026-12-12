#!/usr/bin/env python3
# --- How to run ---
# python scripts/run_federated_3w_claim_pipeline.py --campaign-manifest /absolute/manifest.json --ensemble-manifest configs/ensembles/3w_stacking.yaml --output /absolute/derived/ensemble.json
"""Run the canonical 3W claim pipeline from immutable federated references."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.campaigns.stage1_federated_claim import load_federated_claim
from offshore_dl.campaigns.stage1_hpo_authority import (
    Stage1AuthorityError,
    load_federated_campaign,
)
from offshore_dl.evaluation.three_w_claim_pipeline import run_loaded_claim_pipeline
from offshore_dl.evaluation.three_w_prediction_contract import PredictionContractError
from offshore_dl.training.hpo_result_schema import ResultContractError


class Arguments(argparse.Namespace):
    campaign_manifest: Path = Path()
    ensemble_manifest: Path = Path()
    output: Path = Path()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--campaign-manifest", type=Path, required=True)
    _ = parser.add_argument("--ensemble-manifest", type=Path, required=True)
    _ = parser.add_argument("--output", type=Path, required=True)
    arguments = Arguments()
    _ = parser.parse_args(namespace=arguments)
    try:
        campaign = load_federated_campaign(arguments.campaign_manifest)
        output_parent = arguments.output.parent.resolve(strict=True)
        output = output_parent / arguments.output.name
        if (
            not arguments.output.is_absolute()
            or output != arguments.output
            or not output.is_relative_to(campaign.campaign_root)
            or output.is_symlink()
        ):
            raise Stage1AuthorityError("output_path", "output", str(arguments.output))
        loaded = load_federated_claim(campaign, arguments.ensemble_manifest)
        _ = run_loaded_claim_pipeline(loaded, arguments.ensemble_manifest, output)
    except (
        Stage1AuthorityError,
        PredictionContractError,
        ResultContractError,
        OSError,
    ) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"output={output} sha256={hashlib.sha256(output.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
