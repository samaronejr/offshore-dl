from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.evaluation.three_w_claim_pipeline import run_claim_pipeline
from offshore_dl.evaluation.three_w_prediction_contract import (
    PredictionContractError,
)


class EnsembleArguments(argparse.Namespace):
    def __init__(self) -> None:
        super().__init__()
        self.manifest: Path = Path()
        self.result_root: Path = Path()
        self.witness: Path = Path()
        self.output: Path = Path()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the exact 3W OOF-stacking campaign"
    )
    _ = parser.add_argument("--manifest", type=Path, required=True)
    _ = parser.add_argument("--result-root", type=Path, required=True)
    _ = parser.add_argument("--witness", type=Path, required=True)
    _ = parser.add_argument("--output", type=Path, required=True)
    arguments = EnsembleArguments()
    _ = parser.parse_args(namespace=arguments)
    try:
        _ = run_claim_pipeline(
            arguments.manifest,
            arguments.result_root,
            arguments.witness,
            arguments.output,
        )
    except PredictionContractError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
