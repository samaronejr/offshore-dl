#!/usr/bin/env python3
# --- How to run ---
# python scripts/validate_hpo_3w_campaign.py --manifest /absolute/path/manifest.json
"""Validate and publish a hash-bound seven-model Stage-1 federation receipt."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.campaigns.stage1_hpo_authority import (
    Stage1AuthorityError,
    load_federated_campaign,
)
from offshore_dl.campaigns.stage1_hpo_publication import publish_campaign_validation
from offshore_dl.evaluation.three_w_prediction_contract import PredictionContractError


class Arguments(argparse.Namespace):
    manifest: Path = Path()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--manifest", type=Path, required=True)
    arguments = Arguments()
    _ = parser.parse_args(namespace=arguments)
    try:
        campaign = load_federated_campaign(arguments.manifest)
        receipt = publish_campaign_validation(campaign)
    except (Stage1AuthorityError, PredictionContractError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(
        f"receipt={receipt} sha256={hashlib.sha256(receipt.read_bytes()).hexdigest()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
