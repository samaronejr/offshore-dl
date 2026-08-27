#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

# ─── How to run ───
# 1. Install uv (if not installed):
#      curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run directly (with the repository package on PYTHONPATH):
#      PYTHONPATH=src uv run scripts/forecasting_repair_inventory.py --help
# 3. Or make executable and run:
#      chmod +x scripts/forecasting_repair_inventory.py
#      PYTHONPATH=src ./scripts/forecasting_repair_inventory.py --help
# ──────────────────

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.offshore_dl.analysis.forecasting_repair_inventory import (
        InventoryError,
        write_inventory,
    )
else:
    from offshore_dl.analysis.forecasting_repair_inventory import (
        InventoryError,
        write_inventory,
    )


class Arguments(argparse.Namespace):
    def __init__(self) -> None:
        super().__init__()
        self.historical_root: Path = Path()
        self.repo_root: Path = Path()
        self.out_json: Path = Path()
        self.out_md: Path = Path()


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the forecasting evidence inventory")
    _ = parser.add_argument("--historical-root", required=True, type=Path)
    _ = parser.add_argument("--repo-root", required=True, type=Path)
    _ = parser.add_argument("--out-json", required=True, type=Path)
    _ = parser.add_argument("--out-md", required=True, type=Path)
    args = parser.parse_args(namespace=Arguments())
    try:
        _ = write_inventory(args.historical_root, args.repo_root, args.out_json, args.out_md)
    except (InventoryError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
