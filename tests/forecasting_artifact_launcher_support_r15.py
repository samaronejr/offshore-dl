from __future__ import annotations

import importlib
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Final, cast

from omegaconf import DictConfig

from offshore_dl.data.forecasting_split_identity import (
    ForecastingSplitIdentity,
)
from offshore_dl.data.forecasting_well_selection import (
    WellMode,
    resolve_forecasting_well_selection,
)


_DATASET_CLASS: Final = {
    "run_production_ganymede": "GanymedeDataset",
    "run_production_spe_berg": "SPEBergDataset",
    "run_production_volve": "VolveDataset",
    "run_production_inner_mongolia": "InnerMongoliaDataset",
}


def run_skip_with_synthetic_current_split(
    script: str,
    results_dir: str,
    mode: str,
    selected_well: str,
) -> None:
    module_name = Path(script).stem
    module: ModuleType = importlib.import_module(f"scripts.{module_name}")
    config = cast(
        DictConfig, cast(object, getattr(module, "DATASET_CONFIG"))
    )
    selection = resolve_forecasting_well_selection(
        config, mode, selected_well if mode == "per_well" else None
    )
    identity = ForecastingSplitIdentity(
        selection.dataset_name,
        selection.selection_fingerprint,
        selection.well_mode,
        selection.selected_wells,
        "a" * 64,
        "b" * 64,
        tuple((well, "c" * 64) for well in selection.selected_wells),
        90,
        7,
        0,
        False,
    )

    class CurrentDataset:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.split_identity: ForecastingSplitIdentity = identity

    setattr(module, _DATASET_CLASS[module_name], CurrentDataset)
    sys.argv = [
        script,
        "--models",
        "lstm",
        "--horizons",
        "7",
        "--modes",
        mode,
        "--results-dir",
        results_dir,
        "--skip-existing",
    ]
    if mode == "per_well":
        sys.argv.extend(("--wells", selected_well))
    main = cast(Callable[[], None], cast(object, getattr(module, "main")))
    main()


def run_skip_existing(
    script: str,
    results_dir: Path,
    mode: WellMode,
    selected_well: str,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "-c",
        (
            "from tests.forecasting_artifact_launcher_support_r15 import "
            "run_skip_with_synthetic_current_split as run;"
            "import sys;run(*sys.argv[1:])"
        ),
        script,
        str(results_dir),
        mode,
        selected_well,
    ]
    return subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=False,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=30,
    )


def file_snapshot(root: Path) -> dict[Path, bytes]:
    return {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def increment_first_parquet_value(path: Path) -> None:
    script = (
        "import pandas as pd,sys;"
        "p=sys.argv[1];f=pd.read_parquet(p);"
        "f.iloc[0,0]=float(f.iloc[0,0])+1.0;f.to_parquet(p)"
    )
    _ = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        check=True,
        timeout=30,
    )
