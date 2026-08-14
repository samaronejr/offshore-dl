#!/usr/bin/env python3
"""Finalize one staged rrv1 processed dataset and publish it atomically.

This evidence-side tool does not attest historical outputs.  It validates a fresh
core preprocessing run, derives every provenance field from bytes, and publishes
only after the complete bundle is internally consistent.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import re
import stat
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from omegaconf import OmegaConf

from offshore_dl.data.preprocessing_schema import validate_preprocessing_config
from offshore_dl.utils.config import load_merged_config


SCHEMA = "offshore_dl.rrv1_processed_dataset"
VERSION = 1
CAMPAIGN_BASE_SHA = "c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86"
MISSING_SUFFIX = "__was_missing"
ABSENT_SUFFIX = "__was_absent"
MANDATORY = {
    "raw_input_checksums.sha256",
    "source_module_checksums.sha256",
    "source.json",
    "configuration.json",
    "preprocessing_manifest.json",
    "output_checksums.sha256",
    "counts.json",
    "feature_schema.json",
    "target.json",
    "missingness.json",
    "unobserved_targets.json",
    "processed_dataset_fingerprint.txt",
    "preprocess_stats.json",
    "historical_comparison.json",
    "raw_input_exclusions.json",
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def digest_value(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def digest_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def run_text(*command: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def manifest_text(entries: list[dict[str, Any]]) -> str:
    return "".join(
        f"{entry['sha256']}  {entry['byte_count']}  {entry['logical_path']}\n"
        for entry in sorted(entries, key=lambda item: item["logical_path"])
    )


def file_entry(path: Path, logical_path: str) -> dict[str, Any]:
    return {
        "logical_path": logical_path,
        "sha256": digest_path(path),
        "byte_count": path.stat().st_size,
    }


def module_path(source_root: Path, module: str) -> Path | None:
    relative = Path(*module.split("."))
    file_path = source_root / f"{relative}.py"
    if file_path.is_file():
        return file_path
    init_path = source_root / relative / "__init__.py"
    return init_path if init_path.is_file() else None


def preprocessing_source_closure(repo: Path, dataset: str) -> list[Path]:
    source_root = repo / "src"
    initial = [
        repo / "src" / "offshore_dl" / "data" / f"preprocess_{dataset}.py",
        repo / "src" / "offshore_dl" / "utils" / "config.py",
    ]
    pending = list(initial)
    seen: set[Path] = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        if not path.is_file():
            raise RuntimeError(f"missing preprocessing source module: {path}")
        seen.add(path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
                if node.module in {"offshore_dl.data", "offshore_dl.utils"}:
                    names.extend(f"{node.module}.{alias.name}" for alias in node.names)
            for name in names:
                if not name.startswith(("offshore_dl.data", "offshore_dl.utils.config")):
                    continue
                resolved = module_path(source_root, name)
                if resolved is not None and resolved not in seen:
                    pending.append(resolved)
    return sorted(seen, key=lambda item: item.relative_to(repo).as_posix())


def source_provenance(
    repo: Path,
    dataset: str,
    source_sha: str,
    base_config: Path,
    data_config: Path,
    stage: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    actual_head = run_text("git", "rev-parse", "HEAD", cwd=repo)
    if actual_head != source_sha:
        raise RuntimeError(f"source SHA mismatch: expected={source_sha} actual={actual_head}")
    tree = run_text("git", "rev-parse", "HEAD^{tree}", cwd=repo)
    status_lines = run_text(
        "git", "status", "--porcelain=v1", "--untracked-files=all", cwd=repo
    ).splitlines()
    modules = preprocessing_source_closure(repo, dataset)
    source_entries: list[dict[str, Any]] = []
    mismatch: list[str] = []
    for path in modules:
        relative = path.relative_to(repo).as_posix()
        actual_sha = digest_path(path)
        head_bytes = subprocess.run(
            ["git", "show", f"HEAD:{relative}"], cwd=repo, check=True, capture_output=True
        ).stdout
        head_sha = hashlib.sha256(head_bytes).hexdigest()
        if actual_sha != head_sha:
            mismatch.append(relative)
        source_entries.append(
            {
                "logical_path": relative,
                "sha256": actual_sha,
                "byte_count": path.stat().st_size,
                "head_sha256": head_sha,
                "matches_recorded_commit": actual_sha == head_sha,
            }
        )
    for path in (base_config, data_config):
        relative = path.relative_to(repo).as_posix()
        actual_sha = digest_path(path)
        head_bytes = subprocess.run(
            ["git", "show", f"HEAD:{relative}"], cwd=repo, check=True, capture_output=True
        ).stdout
        if actual_sha != hashlib.sha256(head_bytes).hexdigest():
            mismatch.append(relative)
    if mismatch:
        raise RuntimeError(f"preprocessing inputs differ from recorded commit: {mismatch}")

    module_manifest = manifest_text(source_entries)
    (stage / "source_module_checksums.sha256").write_text(module_manifest, encoding="utf-8")
    closure_paths = [entry["logical_path"] for entry in source_entries]
    base_changes = run_text(
        "git",
        "diff",
        "--name-only",
        f"{CAMPAIGN_BASE_SHA}..{source_sha}",
        "--",
        *closure_paths,
        base_config.relative_to(repo).as_posix(),
        data_config.relative_to(repo).as_posix(),
        cwd=repo,
    ).splitlines()
    pip_freeze = run_text(sys.executable, "-m", "pip", "freeze")
    lock = repo / "requirements" / "cpu.lock.txt"
    payload = {
        "schema": f"{SCHEMA}.source",
        "schema_version": VERSION,
        "source_commit": source_sha,
        "source_tree": tree,
        "campaign_base_commit": CAMPAIGN_BASE_SHA,
        "clean_worktree_assertion": not status_lines,
        "worktree_dirty_entry_count": len(status_lines),
        "worktree_dirty_entries": status_lines,
        "preprocessing_inputs_match_recorded_commit": True,
        "preprocessing_source_module_count": len(source_entries),
        "preprocessing_source_module_manifest": "source_module_checksums.sha256",
        "preprocessing_source_module_manifest_sha256": hashlib.sha256(
            module_manifest.encode("utf-8")
        ).hexdigest(),
        "campaign_base_to_current_preprocessing_dependency_changes": base_changes,
        "environment": {
            "python_version": sys.version.split()[0],
            "python_executable": sys.executable,
            "pip_freeze_sha256": hashlib.sha256((pip_freeze + "\n").encode()).hexdigest(),
            "pip_freeze_entry_count": len(pip_freeze.splitlines()),
            "pyproject_sha256": digest_path(repo / "pyproject.toml"),
            "cpu_lockfile_sha256": digest_path(lock) if lock.is_file() else None,
            "cpu_lockfile_reason": None if lock.is_file() else "lockfile_absent",
        },
        "future_frozen_sha_validity_rule": (
            "Phase 8's final reviewed SHA does not yet exist. This regeneration records the "
            "current commit and remains valid at a later frozen SHA only when every byte hash in "
            "source_module_checksums.sha256 and the base/data config hashes in configuration.json "
            "matches that frozen checkout exactly. Commit ancestry alone is insufficient."
        ),
    }
    write_json(stage / "source.json", payload)
    return payload, source_entries


def installed_versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for distribution in ("numpy", "pandas", "pyarrow", "omegaconf", "openpyxl"):
        try:
            result[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            result[distribution] = None
    return result


def configuration_provenance(
    repo: Path,
    dataset: str,
    base_config: Path,
    data_config: Path,
    raw_argument: Path,
    raw_origin: Path,
    stage: Path,
) -> tuple[dict[str, Any], Any, str | None, str | None]:
    cfg = load_merged_config(str(base_config), str(data_config))
    cfg.data.paths.raw = str(raw_argument)
    cfg.data.paths.processed = str(stage)
    contract_hash: str | None
    contract_reason: str | None
    try:
        contract_hash = validate_preprocessing_config(cfg).contract_hash
        contract_reason = None
    except Exception as error:
        if dataset != "cdf":
            raise
        contract_hash = None
        contract_reason = f"CDF has no reviewed preprocessing_contract: {type(error).__name__}: {error}"
    resolved = OmegaConf.to_container(cfg, resolve=True)
    payload = {
        "schema": f"{SCHEMA}.configuration",
        "schema_version": VERSION,
        "dataset": dataset,
        "resolved_configuration": resolved,
        "runtime_bindings": {
            "raw_input_argument": str(raw_argument),
            "raw_origin": str(raw_origin),
            "staging_output": str(stage),
        },
        "base_config": {
            "logical_path": base_config.relative_to(repo).as_posix(),
            "sha256": digest_path(base_config),
        },
        "data_config": {
            "logical_path": data_config.relative_to(repo).as_posix(),
            "sha256": digest_path(data_config),
        },
        "config_contract_hash": contract_hash,
        "config_contract_hash_reason": contract_reason,
        "declared_dependency_source": "pyproject.toml",
        "installed_preprocessing_dependency_versions": installed_versions(),
    }
    result = {**payload, "configuration_hash": digest_value(payload)}
    write_json(stage / "configuration.json", result)
    return result, cfg, contract_hash, contract_reason


def raw_inputs(dataset: str, raw_root: Path) -> tuple[list[Path], list[dict[str, Any]], Path]:
    exclusions: list[dict[str, Any]] = []
    if dataset == "3w":
        origin = raw_root / "3w"
        candidates = sorted(origin.glob("[0-9]/*.parquet"))
        consumed: list[Path] = []
        for path in candidates:
            if path.stat().st_size == 0:
                exclusions.append(
                    {
                        "logical_path": path.relative_to(raw_root).as_posix(),
                        "sha256": digest_path(path),
                        "byte_count": 0,
                        "consumed": False,
                        "reason": "zero-byte file rejected by PyArrow; first exact-root core attempt failed closed",
                    }
                )
            else:
                consumed.append(path)
        return consumed, exclusions, origin
    if dataset == "ganymede":
        path = raw_root / "NSTA_datasets" / "cleaned" / "DC_COP_SNS Field GANYMEDE.csv"
    elif dataset == "volve":
        path = raw_root / "volve" / "Volve production data.xlsx" / "Volve production data.xlsx"
    elif dataset == "cdf":
        path = raw_root / "CogniteDataFusion" / "23-KA-9101_2019-09-01_2020-03-01_1h.csv"
    else:
        raise RuntimeError(f"unsupported dataset: {dataset}")
    return [path], exclusions, path


def build_raw_manifest(
    dataset: str, raw_root: Path, stage: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Path]:
    paths, exclusions, origin = raw_inputs(dataset, raw_root)
    entries = [file_entry(path, path.relative_to(raw_root).as_posix()) for path in paths]
    text = manifest_text(entries)
    (stage / "raw_input_checksums.sha256").write_text(text, encoding="utf-8")
    write_json(
        stage / "raw_input_exclusions.json",
        {
            "schema": f"{SCHEMA}.raw_input_exclusions",
            "schema_version": VERSION,
            "dataset": dataset,
            "exclusion_count": len(exclusions),
            "exclusions": exclusions,
        },
    )
    return entries, exclusions, origin


def index_identity(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "name": frame.index.name,
        "dtype": str(frame.index.dtype),
        "class": type(frame.index).__name__,
        "unique": bool(frame.index.is_unique),
        "monotonic_increasing": bool(frame.index.is_monotonic_increasing),
    }


def schema_identity(frame: pd.DataFrame) -> tuple[str, dict[str, Any]]:
    columns = [str(column) for column in frame.columns]
    dtypes = [str(frame.dtypes.iloc[index]) for index in range(len(columns))]
    identity = {
        "ordered_columns": columns,
        "ordered_dtypes": dtypes,
        "index_identity": index_identity(frame),
    }
    return digest_value(identity), identity


def numeric_nonfinite(frame: pd.DataFrame, columns: list[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for column in columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series.dtype):
            values = series.to_numpy(dtype=np.float64, na_value=np.nan)
            count = int(np.count_nonzero(~np.isfinite(values)))
            if count:
                result[column] = count
    return result


def scan_outputs(
    dataset: str, stage: Path, cfg: Any, raw_root: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    parquet_paths = sorted(stage.rglob("*.parquet"))
    if not parquet_paths:
        raise RuntimeError("no staged parquet outputs")
    variants: dict[str, dict[str, Any]] = {}
    output_schemas: dict[str, str] = {}
    per_output_rows: dict[str, int] = {}
    per_output_missing: dict[str, Any] = {}
    per_output_targets: dict[str, Any] = {}
    missing_aggregate: defaultdict[str, int] = defaultdict(int)
    absent_aggregate: defaultdict[str, int] = defaultdict(int)
    remaining_aggregate: defaultdict[str, int] = defaultdict(int)
    observed_total = 0
    unobserved_total = 0
    measured_zero_total = 0

    if dataset == "3w":
        target_column: str | None = str(cfg.data.label_column)
    elif dataset in {"ganymede", "volve"}:
        target_column = str(cfg.data.target_column)
    else:
        target_column = None

    for path in parquet_paths:
        relative = path.relative_to(stage).as_posix()
        frame = pd.read_parquet(path)
        row_count = len(frame)
        metadata_rows = pq.ParquetFile(path).metadata.num_rows
        if metadata_rows != row_count:
            raise RuntimeError(f"Parquet row-count disagreement: {relative}")
        per_output_rows[relative] = row_count
        schema_hash, identity = schema_identity(frame)
        output_schemas[relative] = schema_hash
        variant = variants.setdefault(
            schema_hash,
            {**identity, "output_count": 0, "row_count": 0},
        )
        if any(variant[key] != identity[key] for key in identity):
            raise RuntimeError(f"schema hash collision: {relative}")
        variant["output_count"] += 1
        variant["row_count"] += row_count

        columns = [str(column) for column in frame.columns]
        missing_columns = [column for column in columns if column.endswith(MISSING_SUFFIX)]
        absent_columns = [column for column in columns if column.endswith(ABSENT_SUFFIX)]
        missing_counts: dict[str, int] = {}
        absent_counts: dict[str, int] = {}
        absent_sources: list[str] = []
        for column in missing_columns:
            values = frame[column].to_numpy()
            if not np.isin(values, (0, 1, False, True)).all():
                raise RuntimeError(f"non-binary missing indicator: {relative}:{column}")
            count = int(np.count_nonzero(values))
            missing_counts[column] = count
            missing_aggregate[column] += count
        for column in absent_columns:
            values = frame[column].to_numpy()
            if not np.isin(values, (0, 1, False, True)).all():
                raise RuntimeError(f"non-binary absent indicator: {relative}:{column}")
            count = int(np.count_nonzero(values))
            absent_counts[column] = count
            absent_aggregate[column] += count
            if count == row_count:
                absent_sources.append(column.removesuffix(ABSENT_SUFFIX))
        profiled_bases = [column.removesuffix(MISSING_SUFFIX) for column in missing_columns]
        data_columns = [
            column
            for column in columns
            if not column.endswith((MISSING_SUFFIX, ABSENT_SUFFIX))
        ]
        remaining = numeric_nonfinite(frame, data_columns)
        for column, count in remaining.items():
            remaining_aggregate[column] += count
        for base in profiled_bases:
            if base not in frame.columns:
                continue
            values = frame[base].to_numpy(dtype=np.float64, na_value=np.nan)
            marked = (
                frame[f"{base}{MISSING_SUFFIX}"].to_numpy(dtype=bool)
                | frame[f"{base}{ABSENT_SUFFIX}"].to_numpy(dtype=bool)
            )
            measured_zero_total += int(np.count_nonzero(np.isfinite(values) & (values == 0) & ~marked))
        per_output_missing[relative] = {
            "row_count": row_count,
            "missing_indicator_counts": missing_counts,
            "absent_indicator_counts": absent_counts,
            "absent_source_columns": absent_sources,
            "remaining_nonfinite_counts": remaining,
        }
        if target_column is not None:
            if target_column not in frame.columns:
                raise RuntimeError(f"target missing from output: {relative}:{target_column}")
            target_values = pd.to_numeric(frame[target_column], errors="coerce").to_numpy(
                dtype=np.float64, na_value=np.nan
            )
            observed = int(np.count_nonzero(np.isfinite(target_values)))
            unobserved = row_count - observed
            observed_total += observed
            unobserved_total += unobserved
            per_output_targets[relative] = {"observed": observed, "unobserved": unobserved}

    if dataset == "cdf":
        raw_path = raw_root / "CogniteDataFusion" / "23-KA-9101_2019-09-01_2020-03-01_1h.csv"
        raw = pd.read_csv(raw_path)
        well_column = str(cfg.data.get("well_column", "well_id"))
        if well_column in raw.columns:
            raw = raw.drop(columns=[well_column])
        all_nan = [column for column in raw.columns if raw[column].isna().all()]
        raw = raw.drop(columns=all_nan)
        sensors = [str(column) for column in cfg.data.sensor_columns]
        absent_configured = [column for column in sensors if column not in raw.columns]
        selected = raw[[column for column in sensors if column in raw.columns]].copy()
        selected = selected.rename(columns=dict(cfg.data.get("column_renames", {})))
        prefill_counts = {column: int(selected[column].isna().sum()) for column in selected.columns}
        missing_aggregate.update(prefill_counts)
        measured_zero_total = sum(
            int(np.count_nonzero(pd.to_numeric(selected[column], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan) == 0))
            for column in selected.columns
        )
        only_output = next(iter(per_output_missing))
        per_output_missing[only_output]["pre_fill_missing_counts_from_raw"] = prefill_counts
        per_output_missing[only_output]["configured_absent_columns"] = absent_configured

    ordered_variant_hash = digest_value(
        [{"schema_hash": key, **variants[key]} for key in sorted(variants)]
    )
    feature_schema = {
        "schema": f"{SCHEMA}.feature_schema",
        "schema_version": VERSION,
        "dataset": dataset,
        "ordered_feature_schema_hash": ordered_variant_hash,
        "variant_count": len(variants),
        "variants": variants,
        "outputs": output_schemas,
        "indicator_ordering": "base_then_missing_then_absent",
        "indicator_ordering_validated": all(
            _valid_indicator_order(variant["ordered_columns"]) for variant in variants.values()
        ),
    }
    total_rows = sum(per_output_rows.values())
    counts = dataset_counts(dataset, per_output_rows, stage)
    counts.update(
        {
            "schema": f"{SCHEMA}.counts",
            "schema_version": VERSION,
            "dataset": dataset,
            "total_rows": total_rows,
            "processed_file_count": len(parquet_paths),
            "per_output_rows": per_output_rows,
        }
    )
    target = target_contract(dataset, cfg)
    missingness = {
        "schema": f"{SCHEMA}.missingness",
        "schema_version": VERSION,
        "dataset": dataset,
        "missing_indicator_suffix": MISSING_SUFFIX,
        "absent_indicator_suffix": ABSENT_SUFFIX,
        "indicator_columns_emitted": dataset != "cdf",
        "indicator_absence_reason": (
            None
            if dataset != "cdf"
            else "CDF source preprocessor emits no missing/absent indicators; raw pre-fill missingness is measured separately"
        ),
        "fill_policy": fill_policy(dataset, cfg),
        "per_output": per_output_missing,
        "aggregate": {
            "missing_or_prefill_counts": dict(sorted(missing_aggregate.items())),
            "missing_or_prefill_total": sum(missing_aggregate.values()),
            "absent_indicator_counts": dict(sorted(absent_aggregate.items())),
            "absent_indicator_total": sum(absent_aggregate.values()),
            "remaining_nonfinite_counts": dict(sorted(remaining_aggregate.items())),
            "remaining_nonfinite_total": sum(remaining_aggregate.values()),
            "measured_zero_count": measured_zero_total,
        },
        "measured_zero_preservation_statement": (
            "Measured finite zeros are counted independently of missing/absent states and are not reclassified as missing."
        ),
    }
    if target_column is None:
        unobserved_targets = {
            "schema": f"{SCHEMA}.unobserved_targets",
            "schema_version": VERSION,
            "dataset": dataset,
            "target_identity": None,
            "observed": None,
            "unobserved": None,
            "per_output": None,
            "reason": "CDF is unsupervised reconstruction and has no reviewed target contract at the recorded source SHA",
        }
    else:
        unobserved_targets = {
            "schema": f"{SCHEMA}.unobserved_targets",
            "schema_version": VERSION,
            "dataset": dataset,
            "target_identity": target["target_identity"],
            "observed": observed_total,
            "unobserved": unobserved_total,
            "per_output": per_output_targets,
            "reason": None,
        }
    return counts, feature_schema, target, missingness, unobserved_targets


def _valid_indicator_order(columns: list[str]) -> bool:
    missing_sources = [column.removesuffix(MISSING_SUFFIX) for column in columns if column.endswith(MISSING_SUFFIX)]
    absent_sources = [column.removesuffix(ABSENT_SUFFIX) for column in columns if column.endswith(ABSENT_SUFFIX)]
    if not missing_sources and not absent_sources:
        return True
    if missing_sources != absent_sources:
        return False
    profiled = set(missing_sources) | {
        f"{column}{MISSING_SUFFIX}" for column in missing_sources
    } | {f"{column}{ABSENT_SUFFIX}" for column in missing_sources}
    actual = [column for column in columns if column in profiled]
    expected = missing_sources + [
        f"{column}{MISSING_SUFFIX}" for column in missing_sources
    ] + [f"{column}{ABSENT_SUFFIX}" for column in missing_sources]
    return actual == expected


def dataset_counts(dataset: str, rows: dict[str, int], stage: Path) -> dict[str, Any]:
    if dataset == "3w":
        per_class: dict[str, dict[str, int]] = {}
        well_ids: set[str] = set()
        generated = 0
        for relative, row_count in rows.items():
            class_id = relative.split("/", 1)[0]
            item = per_class.setdefault(class_id, {"instance_count": 0, "row_count": 0})
            item["instance_count"] += 1
            item["row_count"] += row_count
            match = re.match(r"(WELL-\d+)_", Path(relative).name)
            if match:
                well_ids.add(match.group(1))
            else:
                generated += 1
        return {
            "class_count": len(per_class),
            "instance_count": len(rows),
            "per_class": dict(sorted(per_class.items(), key=lambda item: int(item[0]))),
            "unique_physical_well_count": len(well_ids),
            "unique_physical_well_ids": sorted(well_ids),
            "generated_or_drawn_instance_count_without_physical_well_id": generated,
            "well_identity_method": "WELL-<digits> filename prefix; simulated/drawn instances have no physical-well identity",
        }
    if dataset in {"ganymede", "volve"}:
        return {
            "well_count": len(rows),
            "per_well_rows": {Path(path).stem: count for path, count in rows.items()},
        }
    stats = json.loads((stage / "preprocess_stats.json").read_text(encoding="utf-8"))
    return {"asset_count": 1, "asset_identity": stats.get("well_id")}


def target_contract(dataset: str, cfg: Any) -> dict[str, Any]:
    if dataset == "cdf":
        return {
            "schema": f"{SCHEMA}.target",
            "schema_version": VERSION,
            "dataset": dataset,
            "target_identity": None,
            "target_column": None,
            "target_units": None,
            "raw_vs_derived_scale": None,
            "target_semantics": None,
            "reason": "CDF config declares anomaly reconstruction mode but no reviewed target/preprocessing contract; values are intentionally null",
        }
    contract = validate_preprocessing_config(cfg)
    derived = None
    if dataset == "volve":
        derived = {
            "column": "BORE_OIL_VOL__log1p",
            "scale": "log1p(max(raw,0))",
            "role": "separate derived input feature, not target",
        }
    return {
        "schema": f"{SCHEMA}.target",
        "schema_version": VERSION,
        "dataset": dataset,
        "target_identity": contract.target.identity,
        "target_column": contract.target.column,
        "target_units": contract.target.unit,
        "raw_vs_derived_scale": "raw categorical label" if dataset == "3w" else "raw physical scale preserved",
        "derived_target_feature": derived,
        "target_semantics": contract.target.semantics,
        "reason": None,
    }


def fill_policy(dataset: str, cfg: Any) -> dict[str, Any]:
    if dataset == "cdf":
        return {
            "method": "unbounded forward fill then fill remaining leading gaps with 0.0",
            "source": "preprocess_cdf.py",
            "pre_fill_profile_source": "raw configured sensor columns after all-NaN drop and rename",
        }
    if dataset == "3w":
        return {
            "method": "bounded causal forward fill",
            "limit": int(cfg.data.preprocessing.forward_fill_limit),
            "unit": "samples",
            "target_imputed": False,
        }
    node = OmegaConf.to_container(cfg.data.preprocessing_contract.bounded_causal_fill, resolve=True)
    return {**node, "target_imputed": False}


def historical_comparison(
    dataset: str, historical_root: Path, counts: dict[str, Any], stage: Path
) -> dict[str, Any]:
    historical_files = sorted(historical_root.rglob("*.parquet"))
    historical_rows = sum(pq.ParquetFile(path).metadata.num_rows for path in historical_files)
    historical_bytes = sum(path.stat().st_size for path in historical_files)
    new_files = sorted(stage.rglob("*.parquet"))
    result = {
        "schema": f"{SCHEMA}.historical_comparison",
        "schema_version": VERSION,
        "dataset": dataset,
        "historical_classification": [
            "historical_processed_input",
            "exploratory_only",
            "not claim-grade",
        ],
        "historical": {
            "path": str(historical_root),
            "processed_file_count": len(historical_files),
            "processed_bytes": historical_bytes,
            "total_rows": historical_rows,
        },
        "regenerated": {
            "processed_file_count": len(new_files),
            "processed_bytes": sum(path.stat().st_size for path in new_files),
            "total_rows": counts["total_rows"],
        },
        "difference": {
            "processed_file_count": len(new_files) - len(historical_files),
            "processed_bytes": sum(path.stat().st_size for path in new_files) - historical_bytes,
            "total_rows": counts["total_rows"] - historical_rows,
        },
        "interpretation": "Differences are findings; historical files may have been produced by a different preprocessing implementation.",
    }
    return result


def validate_core_manifest(
    dataset: str,
    stage: Path,
    counts: dict[str, Any],
    unobserved: dict[str, Any],
    source_sha: str,
    contract_hash: str | None,
    raw_entries: list[dict[str, Any]],
) -> str | None:
    path = stage / "preprocessing_manifest.json"
    if dataset not in {"ganymede", "volve"}:
        if path.exists():
            raise RuntimeError(f"unexpected core manifest for {dataset}")
        return None
    core = json.loads(path.read_text(encoding="utf-8"))
    claimed = core.pop("manifest_hash", None)
    actual = digest_value(core)
    if claimed != actual:
        raise RuntimeError(f"invalid built-in core manifest hash: {claimed} != {actual}")
    if core.get("source_commit") != source_sha:
        raise RuntimeError("core manifest source commit mismatch")
    if core.get("config_contract_hash") != contract_hash:
        raise RuntimeError("core manifest config-contract hash mismatch")
    expected_core_config_hash = digest_value(
        {"dataset_name": dataset, "preprocessing_contract_hash": contract_hash}
    )
    if core.get("config_hash") != expected_core_config_hash:
        raise RuntimeError("core manifest configuration hash mismatch")
    expected_inputs = sorted(
        (entry["sha256"], entry["byte_count"]) for entry in raw_entries
    )
    actual_inputs = sorted(
        (entry["sha256"], entry["byte_count"]) for entry in core.get("inputs", [])
    )
    if actual_inputs != expected_inputs:
        raise RuntimeError("core manifest raw-input digest mismatch")
    if core.get("row_count") != counts["total_rows"]:
        raise RuntimeError("core manifest row count mismatch")
    target_rows = sum(
        item["target_observation_count"] + item["target_unobserved_count"]
        for item in core["output_schema"]
    )
    if target_rows != counts["total_rows"]:
        raise RuntimeError("core manifest target counts do not cover output rows")
    for output in core["output_schema"]:
        logical_identity = str(output["logical_identity"])
        stem = logical_identity.replace("/", "_") if dataset == "ganymede" else logical_identity
        relative = f"{stem}.parquet"
        path = stage / relative
        if not path.is_file():
            raise RuntimeError(f"core manifest output is absent: {relative}")
        frame = pd.read_parquet(path)
        if list(frame.columns) != output["ordered_columns"]:
            raise RuntimeError(f"core manifest ordered columns mismatch: {relative}")
        if len(frame) != output["row_count"] or counts["per_output_rows"].get(relative) != len(frame):
            raise RuntimeError(f"core manifest per-output row mismatch: {relative}")
        target_counts = unobserved["per_output"][relative]
        if (
            output["target_observation_count"] != target_counts["observed"]
            or output["target_unobserved_count"] != target_counts["unobserved"]
        ):
            raise RuntimeError(f"core manifest target-count mismatch: {relative}")
    stats = json.loads((stage / "preprocess_stats.json").read_text(encoding="utf-8"))
    if stats.get("manifest_hash") != claimed:
        raise RuntimeError("preprocess_stats core manifest hash mismatch")
    core["manifest_hash"] = claimed
    core_path = stage / "core_preprocessing_manifest.json"
    os.replace(path, core_path)
    return str(claimed)


def sidecar_sha(stage: Path, name: str) -> str:
    return digest_path(stage / name)


def build_final_manifest(
    dataset: str,
    source: dict[str, Any],
    configuration: dict[str, Any],
    raw_entries: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
    counts: dict[str, Any],
    feature_schema: dict[str, Any],
    target: dict[str, Any],
    missingness: dict[str, Any],
    unobserved: dict[str, Any],
    core_manifest_hash: str | None,
    stage: Path,
) -> dict[str, Any]:
    sidecars = [
        "raw_input_checksums.sha256",
        "source_module_checksums.sha256",
        "source.json",
        "configuration.json",
        "counts.json",
        "feature_schema.json",
        "target.json",
        "missingness.json",
        "unobserved_targets.json",
        "preprocess_stats.json",
        "historical_comparison.json",
        "raw_input_exclusions.json",
    ]
    if (stage / "core_preprocessing_manifest.json").is_file():
        sidecars.append("core_preprocessing_manifest.json")
    resolved_data = configuration["resolved_configuration"].get("data", {})
    transform_parameters = {
        "preprocessing_contract": resolved_data.get("preprocessing_contract"),
        "preprocessing": resolved_data.get("preprocessing"),
    }
    payload = {
        "manifest_schema": SCHEMA,
        "manifest_schema_version": VERSION,
        "dataset": dataset,
        "source_commit": source["source_commit"],
        "source_tree": source["source_tree"],
        "source_module_manifest_sha256": source[
            "preprocessing_source_module_manifest_sha256"
        ],
        "configuration_hash": configuration["configuration_hash"],
        "config_contract_hash": configuration["config_contract_hash"],
        "raw_inputs": raw_entries,
        "raw_input_exclusions": exclusions,
        "raw_input_checksum_manifest": {
            "path": "raw_input_checksums.sha256",
            "sha256": sidecar_sha(stage, "raw_input_checksums.sha256"),
        },
        "core_preprocessing_manifest_hash": core_manifest_hash,
        "transform_parameters": transform_parameters,
        "selected_wells_or_classes": (
            sorted(counts.get("per_class", {}), key=int)
            if dataset == "3w"
            else sorted(counts.get("per_well_rows", {}))
        ),
        "ordered_feature_schema_hash": feature_schema["ordered_feature_schema_hash"],
        "target": target,
        "missingness_aggregate": missingness["aggregate"],
        "counts": {key: value for key, value in counts.items() if key != "per_output_rows"},
        "unobserved_targets": {
            "observed": unobserved["observed"],
            "unobserved": unobserved["unobserved"],
            "reason": unobserved["reason"],
        },
        "sidecar_sha256": {name: sidecar_sha(stage, name) for name in sorted(sidecars)},
        "output_checksum_manifest": {
            "path": "output_checksums.sha256",
            "definition": "sorted SHA256 and byte count over every processed parquet and immutable sidecar present before output-manifest/fingerprint creation",
            "excluded_self_referential_paths": [
                "output_checksums.sha256",
                "processed_dataset_fingerprint.txt",
            ],
        },
        "future_frozen_sha_validity_rule": source["future_frozen_sha_validity_rule"],
        "campaign_posture": {
            "m4_status": "paused",
            "promotion_allowed": False,
            "performance_status": "unknown",
            "performance_claimed": False,
        },
    }
    return {**payload, "manifest_hash": digest_value(payload)}


def output_manifest(stage: Path) -> tuple[list[dict[str, Any]], str]:
    excluded = {"output_checksums.sha256", "processed_dataset_fingerprint.txt"}
    entries = [
        file_entry(path, path.relative_to(stage).as_posix())
        for path in sorted(stage.rglob("*"))
        if path.is_file() and path.relative_to(stage).as_posix() not in excluded
    ]
    text = manifest_text(entries)
    path = stage / "output_checksums.sha256"
    path.write_text(text, encoding="utf-8")
    return entries, digest_path(path)


def build_fingerprint(
    manifest: dict[str, Any],
    raw_entries: list[dict[str, Any]],
    output_entries: list[dict[str, Any]],
    feature_schema: dict[str, Any],
    target: dict[str, Any],
    missingness: dict[str, Any],
    counts: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    payload = {
        "fingerprint_schema": f"{SCHEMA}.fingerprint",
        "fingerprint_schema_version": VERSION,
        "source_commit": manifest["source_commit"],
        "source_module_manifest_sha256": manifest["source_module_manifest_sha256"],
        "configuration_hash": manifest["configuration_hash"],
        "preprocessing_manifest_hash": manifest["manifest_hash"],
        "raw_inputs": raw_entries,
        "outputs": output_entries,
        "ordered_feature_schema_hash": feature_schema["ordered_feature_schema_hash"],
        "target": target,
        "missingness_aggregate": missingness["aggregate"],
        "counts": counts,
    }
    return digest_value(payload), payload


def verify_bundle(stage: Path, manifest_hash: str, output_entries: list[dict[str, Any]], fingerprint: str) -> None:
    missing = sorted(name for name in MANDATORY if not (stage / name).is_file())
    if missing:
        raise RuntimeError(f"mandatory artifacts absent: {missing}")
    manifest = json.loads((stage / "preprocessing_manifest.json").read_text(encoding="utf-8"))
    claimed = manifest.pop("manifest_hash")
    if claimed != manifest_hash or digest_value(manifest) != manifest_hash:
        raise RuntimeError("final preprocessing manifest hash mismatch")
    for entry in output_entries:
        path = stage / entry["logical_path"]
        if path.stat().st_size != entry["byte_count"] or digest_path(path) != entry["sha256"]:
            raise RuntimeError(f"output checksum mismatch: {entry['logical_path']}")
    if (stage / "processed_dataset_fingerprint.txt").read_text(encoding="utf-8").strip() != fingerprint:
        raise RuntimeError("processed dataset fingerprint file mismatch")


def validate_output_coverage(
    dataset: str,
    stage: Path,
    raw_entries: list[dict[str, Any]],
    counts: dict[str, Any],
    stats: dict[str, Any],
) -> None:
    actual = {
        path.relative_to(stage).as_posix()
        for path in stage.rglob("*.parquet")
    }
    if dataset == "3w":
        expected = {
            entry["logical_path"].removeprefix("3w/") for entry in raw_entries
        }
        if actual != expected:
            raise RuntimeError(
                f"3W consumed-input/output coverage mismatch: missing={sorted(expected - actual)} extra={sorted(actual - expected)}"
            )
        if stats.get("total_instances") != len(actual):
            raise RuntimeError("3W preprocess_stats instance count mismatch")
        class_counts = {str(key): int(value) for key, value in stats.get("class_counts", {}).items()}
        actual_class_counts = {
            key: value["instance_count"] for key, value in counts["per_class"].items()
        }
        if class_counts != actual_class_counts:
            raise RuntimeError("3W preprocess_stats class counts mismatch")
    elif dataset == "cdf":
        if actual != {"cdf_processed.parquet"} or stats.get("rows") != counts["total_rows"]:
            raise RuntimeError("CDF output coverage/count mismatch")
    else:
        expected = {f"{well}.parquet" for well in counts["per_well_rows"]}
        if actual != expected or len(stats.get("wells", {})) != len(actual):
            raise RuntimeError(f"{dataset} output coverage/count mismatch")


def make_read_only(root: Path) -> None:
    for path in sorted(root.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    root.chmod(0o555)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("3w", "ganymede", "volve", "cdf"), required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--core-raw-argument", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--historical-root", type=Path, required=True)
    args = parser.parse_args()

    repo = args.source_root.resolve()
    stage = args.staging_root.resolve()
    raw_root = args.raw_root.resolve()
    base_config = (repo / args.base_config).resolve() if not args.base_config.is_absolute() else args.base_config.resolve()
    data_config = (repo / args.data_config).resolve() if not args.data_config.is_absolute() else args.data_config.resolve()
    if not stage.is_dir() or not args.storage_root.resolve().is_dir():
        raise RuntimeError("staging or storage root is absent")

    raw_entries, exclusions, raw_origin = build_raw_manifest(args.dataset, raw_root, stage)
    source, _source_entries = source_provenance(
        repo, args.dataset, args.source_sha, base_config, data_config, stage
    )
    configuration, cfg, _contract_hash, _contract_reason = configuration_provenance(
        repo,
        args.dataset,
        base_config,
        data_config,
        args.core_raw_argument.resolve(),
        raw_origin,
        stage,
    )
    stats = json.loads((stage / "preprocess_stats.json").read_text(encoding="utf-8"))
    if args.dataset == "3w" and stats.get("errors") != []:
        raise RuntimeError(f"3W core preprocessing errors are not empty: {stats.get('errors')!r}")
    counts, feature_schema, target, missingness, unobserved = scan_outputs(
        args.dataset, stage, cfg, raw_root
    )
    validate_output_coverage(args.dataset, stage, raw_entries, counts, stats)
    write_json(stage / "counts.json", counts)
    write_json(stage / "feature_schema.json", feature_schema)
    write_json(stage / "target.json", target)
    write_json(stage / "missingness.json", missingness)
    write_json(stage / "unobserved_targets.json", unobserved)
    comparison = historical_comparison(args.dataset, args.historical_root.resolve(), counts, stage)
    write_json(stage / "historical_comparison.json", comparison)
    core_manifest_hash = validate_core_manifest(
        args.dataset,
        stage,
        counts,
        unobserved,
        args.source_sha,
        _contract_hash,
        raw_entries,
    )
    final_manifest = build_final_manifest(
        args.dataset,
        source,
        configuration,
        raw_entries,
        exclusions,
        counts,
        feature_schema,
        target,
        missingness,
        unobserved,
        core_manifest_hash,
        stage,
    )
    write_json(stage / "preprocessing_manifest.json", final_manifest)
    output_entries, output_manifest_sha = output_manifest(stage)
    fingerprint, _fingerprint_payload = build_fingerprint(
        final_manifest,
        raw_entries,
        output_entries,
        feature_schema,
        target,
        missingness,
        counts,
    )
    (stage / "processed_dataset_fingerprint.txt").write_text(fingerprint + "\n", encoding="utf-8")
    verify_bundle(stage, final_manifest["manifest_hash"], output_entries, fingerprint)

    destination_parent = args.storage_root.resolve() / args.dataset
    destination_parent.mkdir(parents=True, exist_ok=True)
    destination = destination_parent / final_manifest["manifest_hash"]
    if destination.exists():
        raise RuntimeError(f"destination already exists: {destination}")
    os.replace(stage, destination)
    make_read_only(destination)
    files = [path for path in destination.rglob("*") if path.is_file()]
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "destination": str(destination),
                "file_count": len(files),
                "total_bytes": sum(path.stat().st_size for path in files),
                "output_manifest_sha256": output_manifest_sha,
                "dataset_fingerprint": fingerprint,
                "rows": counts["total_rows"],
                "well_count": counts.get("well_count", counts.get("unique_physical_well_count", counts.get("asset_count"))),
                "historical_rows": comparison["historical"]["total_rows"],
                "historical_row_difference": comparison["difference"]["total_rows"],
            },
            allow_nan=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
