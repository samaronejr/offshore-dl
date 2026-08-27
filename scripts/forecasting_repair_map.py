#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

# ─── How to run ───
# 1. Install uv (if not installed):
#      curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run with the repository package on PYTHONPATH:
#      PYTHONPATH=src uv run scripts/forecasting_repair_map.py --help
# 3. Or use the bound project interpreter:
#      PYTHONPATH=src .venv/bin/python scripts/forecasting_repair_map.py --help
# ──────────────────

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

DATASETS: Final = ("ganymede", "volve", "spe_berg", "inner_mongolia")

if TYPE_CHECKING:
    def write_preprocessing_map(
        _repo_root: Path,
        _a1_receipt: Path,
        _out_json: Path,
        _out_md: Path,
    ) -> None: ...
else:
    from offshore_dl.analysis.forecasting_repair_map import write_preprocessing_map


class Arguments(argparse.Namespace):
    def __init__(self) -> None:
        super().__init__()
        self.repo_root: Path = Path()
        self.a1_receipt: Path = Path()
        self.out_json: Path = Path()
        self.out_md: Path = Path()
        self.datasets: list[str] = list(DATASETS)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Map current forecasting preprocessing with source evidence"
    )
    _ = parser.add_argument("--repo-root", required=True, type=Path)
    _ = parser.add_argument("--a1-receipt", required=True, type=Path)
    _ = parser.add_argument("--out-json", required=True, type=Path)
    _ = parser.add_argument("--out-md", required=True, type=Path)
    _ = parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    args = parser.parse_args(namespace=Arguments())
    if tuple(args.datasets) != DATASETS:
        parser.error(
            f"invalid_dataset_selection: expected exact ordered set {list(DATASETS)}, got {args.datasets}"
        )
    try:
        _ = write_preprocessing_map(
            args.repo_root.resolve(),
            args.a1_receipt.resolve(),
            args.out_json,
            args.out_md,
        )
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
