"""Explicit availability gates for external zero-shot acceptance evidence."""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "results/fhpo-20260917T201045Z"


def require_external_file(path: Path) -> Path:
    if not path.is_file():
        pytest.skip(f"External zero-shot acceptance input absent: {path}")
    return path


def require_processed_dataset(name: str) -> None:
    config = yaml.safe_load((ROOT / f"configs/data/{name}.yaml").read_text())
    wells = config["data"]["preprocessing_contract"]["well_policy"]["selected_wells"]
    for well in wells:
        require_external_file(ROOT / "data/processed" / name / f"{well.replace('/', '_')}.parquet")


def completed_dl_artifact() -> Path:
    matches = sorted((CAMPAIGN / "preflight/cell-01").glob("**/*hpo-v2.json"))
    if not matches:
        pytest.skip(f"External completed DL final-evaluation artifact absent: {CAMPAIGN / 'preflight/cell-01'}")
    return require_external_file(matches[0])
