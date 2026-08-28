"""Check exact split identity between LightGBM and neural artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from offshore_dl.analysis.forecasting_repair_lightgbm_identity import (
    check_split_identity,
    write_split_identity_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lightgbm-artifact",
        type=Path,
        required=True,
        help="LightGBM diagnostic artifact JSON.",
    )
    parser.add_argument(
        "--neural-artifact",
        type=Path,
        required=True,
        help="Neural screening artifact JSON.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        required=True,
        help="Destination for the pass/fail report.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = check_split_identity(args.lightgbm_artifact, args.neural_artifact)
    write_split_identity_report(report, args.out_json)
    print(
        f"split identity {report['status']}: "
        f"mismatched_fields={report['mismatched_fields']}"
    )
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
