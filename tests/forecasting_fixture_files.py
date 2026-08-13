from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Final, Literal, NamedTuple, TypeAlias

DatasetName: TypeAlias = Literal["ganymede", "spe_berg", "volve", "inner_mongolia"]
_XLSX_BYTES: dict[DatasetName, bytes] = {}
_SUBPROCESS_TIMEOUT_SECONDS: Final = 20
_NATIVE_THREAD_VARIABLES: Final = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_XLSX_GENERATOR = r"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

dataset = sys.argv[1]
path = Path(sys.argv[2])
if dataset == "spe_berg":
    production = pd.DataFrame({
        "Time (Days)": ["days", 0, 1, 2],
        "Gas Volume": ["MMscf", 1.0, np.nan, 0.0],
        "Oil Volume": ["stb", 2.0, 3.0, 4.0],
    })
    static = pd.DataFrame({"Value": [5.0]}, index=["# Stages"])
    with pd.ExcelWriter(path) as writer:
        production.to_excel(writer, sheet_name="Production Data", index=False)
        static.to_excel(writer, sheet_name="Well Data")
elif dataset == "volve":
    production = pd.DataFrame({
        "DATEPRD": pd.date_range("2020-01-01", periods=3),
        "FLOW_KIND": ["production"] * 3,
        "WELL_BORE_CODE": ["NO 15/9-F-1 C"] * 3,
        "BORE_OIL_VOL": [1.0, np.nan, 0.0],
        "ON_STREAM_HRS": [24.0, 20.0, 0.0],
    })
    with pd.ExcelWriter(path) as writer:
        production.to_excel(writer, sheet_name="Daily Production Data", index=False)
elif dataset == "inner_mongolia":
    rows = [[np.nan] * 24 for _ in range(3)]
    for index, row in enumerate(rows):
        row[0] = pd.Timestamp("2020-01-01") + pd.Timedelta(days=index)
        row[7] = 2.0 + index * 0.5
        row[13] = (1.0, np.nan, 0.0)[index]
    production = pd.DataFrame(rows)
    liquid = pd.DataFrame({0: pd.date_range("2020-01-01", periods=3), 1: ["携液生产"] * 3})
    with pd.ExcelWriter(path) as writer:
        production.to_excel(writer, sheet_name="production", index=False, header=False, startrow=2)
        liquid.to_excel(writer, sheet_name="liquid", index=False, header=False, startrow=1)
else:
    raise ValueError(dataset)
"""

_PARQUET_INSPECTOR = r"""
import sys
import pandas as pd

frame = pd.read_parquet(sys.argv[1])
print(len(frame))
print("\n".join(str(column) for column in frame.columns))
"""

_MANIFEST_INSPECTOR = r"""
import json
import sys

def reject_constant(value):
    raise ValueError(value)

raw = sys.stdin.buffer.read()
manifest = json.loads(raw, parse_constant=reject_constant)
canonical = json.dumps(manifest, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
if raw != canonical:
    raise ValueError("manifest is not canonical JSON")
input_record = manifest["inputs"][0]
output = manifest["output_schema"][0]
transforms = manifest["transform_parameters"]
values = [
    manifest["manifest_schema"],
    manifest["manifest_schema_version"],
    manifest["dataset_name"],
    manifest["preprocessing_schema_version"],
    manifest["preprocessing_profile"],
    manifest["preprocessing_profile_version"],
    manifest["target_identity"],
    manifest["target_column"],
    manifest["target_unit"],
    manifest["source_commit"],
    manifest["config_hash"],
    manifest["config_contract_hash"],
    manifest["mode"],
    "\x1f".join(manifest["selected_wells"]),
    manifest["row_count"],
    manifest["target_observation_count"],
    manifest["target_unobserved_count"],
    len(manifest["inputs"]),
    input_record["logical_identity"],
    input_record["sha256"],
    input_record["byte_count"],
    len(manifest["output_schema"]),
    output["logical_identity"],
    "\x1f".join(output["ordered_columns"]),
    output["feature_schema_hash"],
    output["row_count"],
    output["target_observation_count"],
    output["target_unobserved_count"],
    manifest["ordered_feature_schema_hash"],
    int(transforms["causal_features"]["ema"]["adjust"]),
    int(transforms["bounded_causal_fill"]["causal"]),
    int(transforms["separate_log1p_feature"]["enabled"]),
    "\x1f".join(sorted(transforms)),
]
sys.stdout.write("\n".join(str(value) for value in values))
"""


class ManifestInspection(NamedTuple):
    manifest_schema: str
    manifest_schema_version: int
    dataset_name: str
    preprocessing_schema_version: int
    preprocessing_profile: str
    preprocessing_profile_version: int
    target_identity: str
    target_column: str
    target_unit: str
    source_commit: str
    config_hash: str
    config_contract_hash: str
    mode: str
    selected_wells: tuple[str, ...]
    row_count: int
    target_observation_count: int
    target_unobserved_count: int
    input_count: int
    input_identity: str
    input_sha256: str
    input_byte_count: int
    output_count: int
    output_identity: str
    output_columns: tuple[str, ...]
    output_feature_schema_hash: str
    output_row_count: int
    output_target_observation_count: int
    output_target_unobserved_count: int
    ordered_feature_schema_hash: str
    ema_adjust: bool
    fill_causal: bool
    separate_log_enabled: bool
    transform_fields: tuple[str, ...]


def _bounded_environment() -> dict[str, str]:
    environment = dict(os.environ)
    environment.update(dict.fromkeys(_NATIVE_THREAD_VARIABLES, "1"))
    return environment


def write_synthetic_input(
    dataset: DatasetName,
    input_path: Path,
    suffix: bytes,
) -> bytes:
    input_path.parent.mkdir(parents=True, exist_ok=True)
    if dataset == "ganymede":
        body = (
            b"DAYTIME,WELLNAME,ALLOC_GAS_VOL_MMSCF,ALLOC_GAS_VOL_SM3,BHP_BARG,WHP_BARG\n"
            b"2020-01-01,49/22-Z01Z,1.0,2.0,10.0,5.0\n"
            b"2020-01-02,49/22-Z01Z,,3.0,11.0,5.0\n"
            b"2020-01-03,49/22-Z01Z,0.0,4.0,12.0,6.0\n"
        )
        _ = input_path.write_bytes(body)
    else:
        body = _XLSX_BYTES.get(dataset)
        if body is None:
            _ = subprocess.run(
                [sys.executable, "-c", _XLSX_GENERATOR, dataset, str(input_path)],
                check=True,
                env=_bounded_environment(),
                timeout=_SUBPROCESS_TIMEOUT_SECONDS,
            )
            body = input_path.read_bytes()
            _XLSX_BYTES[dataset] = body
        else:
            _ = input_path.write_bytes(body)
    if suffix:
        with input_path.open("ab") as stream:
            _ = stream.write(suffix)
    return input_path.read_bytes()


def inspect_parquet(path: Path) -> tuple[int, tuple[str, ...]]:
    completed = subprocess.run(
        [sys.executable, "-c", _PARQUET_INSPECTOR, str(path)],
        check=True,
        capture_output=True,
        env=_bounded_environment(),
        text=True,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
    )
    lines = completed.stdout.splitlines()
    if not lines:
        raise ValueError("parquet inspector returned no row count")
    return int(lines[0]), tuple(lines[1:])


def _flag(value: str) -> bool:
    if value not in {"0", "1"}:
        raise ValueError(f"invalid boolean flag {value!r}")
    return value == "1"


def inspect_manifest(data: bytes) -> ManifestInspection:
    completed = subprocess.run(
        [sys.executable, "-c", _MANIFEST_INSPECTOR],
        check=True,
        input=data,
        capture_output=True,
        env=_bounded_environment(),
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
    )
    lines = completed.stdout.decode().splitlines()
    if len(lines) != 33:
        raise ValueError(f"expected 33 manifest fields, got {len(lines)}")
    return ManifestInspection(
        lines[0], int(lines[1]), lines[2], int(lines[3]), lines[4], int(lines[5]),
        lines[6], lines[7], lines[8], lines[9], lines[10], lines[11], lines[12],
        tuple(lines[13].split("\x1f")), int(lines[14]), int(lines[15]), int(lines[16]),
        int(lines[17]), lines[18], lines[19], int(lines[20]), int(lines[21]), lines[22],
        tuple(lines[23].split("\x1f")), lines[24], int(lines[25]), int(lines[26]),
        int(lines[27]), lines[28], _flag(lines[29]), _flag(lines[30]), _flag(lines[31]),
        tuple(lines[32].split("\x1f")),
    )
