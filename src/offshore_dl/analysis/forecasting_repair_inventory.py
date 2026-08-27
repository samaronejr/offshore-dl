from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Final, Protocol

from typing_extensions import override

from ..evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
)

EXPECTED_RESULT_FILES: Final = 2784
EXPECTED_SUMMARY_ROWS: Final = 2737
SUMMARY_COLUMNS: Final = {"model", "dataset", "horizon", "mode", "well", "status"}
MANIFEST_PATH: Final = Path("reports/forecasting_performance_audit/forecasting_post_fix_sha256_manifest.txt")
HISTORICAL_SUMMARIES: Final = ("forecasting_summary.csv", "forecasting_summary_wide_mae.csv", "forecasting_summary_wide_r2_prod.csv")
REPO_FILES: Final = (
    "reports/forecasting_borda.json", "reports/dissertation_claim_ledger_2026-05.md",
    "reports/dissertation_result_manifest_2026-05.md", "reports/dissertation_external_archive_manifest_2026-05.md",
    "reports/dissertation_evidence_bundle_manifest_2026-05.md", "reports/dissertation_sparse_exclusions_2026-05.csv",
    "src/offshore_dl/data/forecasting_artifact_validation.py", "src/offshore_dl/data/forecasting_artifact_contract.py",
    "src/offshore_dl/data/forecasting_artifact_consumer.py", "src/offshore_dl/data/forecasting_result_evidence.py",
    "scripts/aggregate_forecasting_results.py", "scripts/build_forecasting_mase_manifest.py",
    "scripts/run_statistical_tests.py", "src/offshore_dl/analysis/forecasting_audit.py",
)
CLAIM_PATTERN: Final = re.compile(r"^\|\s*`(?P<claim>C-FC-[^`]+)`\s*\|\s*`(?P<status>[^`]+)`", re.MULTILINE)
DATE_PATTERN: Final = re.compile(r"\b20\d{2}-\d{2}-\d{2}(?:T[^\s`|]+)?")


class _InventoryJsonLoader(Protocol):
    def __call__(self, document: str, /, *, parse_constant: Callable[[str], None], object_pairs_hook: Callable[[list[tuple[str, JsonValue]]], JsonObject]) -> JsonValue: ...


_inventory_json_loader: _InventoryJsonLoader = json.loads


class Host(StrEnum):
    LOCAL_ARCHIVE = "local-archive"
    GIT_WORKTREE = "git-worktree"
    LPS = "LPS"
    UNKNOWN = "unknown"


class ProtocolStatus(StrEnum):
    PRE_MASE_REPAIR = "pre_mase_repair"
    POST_MASE_REPAIR = "post_mase_repair"
    UNKNOWN = "unknown"


class ClaimStatus(StrEnum):
    CLAIM_GRADE = "claim_grade"
    PENDING_RERUN = "pending_rerun"
    PROVENANCE_ONLY = "provenance_only"
    HISTORICAL = "historical"
    DIAGNOSTIC = "diagnostic"
    UNKNOWN = "unknown"


class Bucket(StrEnum):
    HISTORICAL = "historical"
    DIAGNOSTIC = "diagnostic"
    SCREENING = "screening"
    CLAIM_GRADE = "claim_grade"
    UNKNOWN = "unknown"


class InventoryError(Exception):
    detail: str

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)

    @override
    def __str__(self) -> str:
        return self.detail


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_cdf_path(path: Path) -> bool:
    return path.name == "cdf.json" or path.name.endswith("_cdf.json") or any(part.startswith("_partial_cdf_") for part in path.parts)


def _enum_value(raw: JsonValue | None, allowed: type[StrEnum], default: StrEnum) -> str:
    if not isinstance(raw, str):
        return default.value
    try:
        return allowed(raw).value
    except ValueError:
        return "unknown"


def parse_inventory_json_metadata(path: Path) -> JsonObject:
    def reject_duplicates(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
        result: JsonObject = dict(pairs)
        if len(result) != len(pairs):
            raise json.JSONDecodeError("duplicate JSON object member", "", 0)
        return result

    try:
        value = _inventory_json_loader(path.read_text(), parse_constant=lambda _constant: None, object_pairs_hook=reject_duplicates)
    except (OSError, json.JSONDecodeError) as exc:
        raise InventoryError(f"invalid result artifact {path}: {exc}") from exc
    if is_json_object(value):
        return value
    if isinstance(value, list):
        return {}
    raise InventoryError(f"invalid result artifact {path}: expected JSON object or array")


def _generated(path: Path, metadata: JsonObject) -> JsonObject:
    stated: JsonValue = None
    for key in ("generated", "generated_at", "generation_date", "timestamp", "date"):
        candidate = metadata.get(key)
        if isinstance(candidate, str):
            stated = candidate
            break
    if stated is None and path.suffix != ".json" and path.is_file():
        match = DATE_PATTERN.search(path.read_text(errors="replace"))
        stated = match.group(0) if match else None
    return {"mtime": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(), "stated": stated}


def _source(path: Path, metadata: JsonObject, *, archive: bool) -> JsonObject:
    historical = archive or "pre_fix" in path.parts
    protocol = ProtocolStatus.POST_MASE_REPAIR if archive else ProtocolStatus.PRE_MASE_REPAIR if historical else ProtocolStatus.UNKNOWN
    claim = ClaimStatus.HISTORICAL if "pre_fix" in path.parts else ClaimStatus.UNKNOWN
    source_commit = metadata.get("source_commit")
    return {
        "path": str(path.absolute()),
        "host": _enum_value(metadata.get("source_host"), Host, Host.LOCAL_ARCHIVE if archive else Host.GIT_WORKTREE),
        "bytes": path.stat().st_size, "sha256": sha256_file(path) if path.is_file() else "", "generated": _generated(path, metadata),
        "source_commit": source_commit if isinstance(source_commit, str) else None,
        "protocol_status": _enum_value(metadata.get("protocol_status"), ProtocolStatus, protocol),
        "claim_status": _enum_value(metadata.get("claim_status"), ClaimStatus, claim),
        "predates_repairs": historical,
        "bucket": _enum_value(metadata.get("bucket"), Bucket, Bucket.HISTORICAL if historical else Bucket.DIAGNOSTIC),
    }


def _manifest(repo_root: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for number, line in enumerate((repo_root / MANIFEST_PATH).read_text().splitlines(), start=1):
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None or match.group(2) in entries:
            raise InventoryError(f"invalid manifest entry at line {number}")
        entries[match.group(2)] = match.group(1)
    return entries


def _summary_rows(path: Path) -> int:
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        if not SUMMARY_COLUMNS <= fields:
            raise InventoryError(f"invalid forecasting summary schema: missing {sorted(SUMMARY_COLUMNS - fields)}")
        return sum(1 for _row in reader)


def _repo_paths(repo_root: Path) -> list[Path]:
    paths = {repo_root / relative for relative in REPO_FILES}
    for relative in ("reports/forecasting_performance_audit", "reports/forecast_mase_repair_smoke_20260610T144402Z", "results/pre_fix"):
        root = repo_root / relative
        if root.exists():
            paths.update(path for path in root.rglob("*") if path.is_file())
    return sorted((path for path in paths if path.is_file()), key=lambda path: str(path.absolute()))


def _control(stated: int | None, measured: int) -> JsonObject:
    status = "unknown" if stated is None else "match" if stated == measured else "mismatch"
    return {"stated": stated, "measured": measured, "stated_vs_measured": status}


def build_inventory(historical_root: Path, repo_root: Path) -> JsonObject:
    results_root = historical_root / "results/post_fix"
    result_paths = sorted((path for path in results_root.rglob("*") if path.is_file()), key=lambda path: str(path.absolute()))
    if len(result_paths) != EXPECTED_RESULT_FILES:
        raise InventoryError(f"expected {EXPECTED_RESULT_FILES} result files, measured {len(result_paths)}")
    excluded = [path for path in result_paths if is_cdf_path(path)]
    classified = [path for path in result_paths if path not in excluded]
    for path in classified:
        if path.suffix == ".json":
            _ = parse_inventory_json_metadata(path)
    declared = _manifest(repo_root)
    measured = {path.relative_to(historical_root).as_posix(): sha256_file(path) for path in result_paths}
    if declared != measured:
        raise InventoryError("historical result manifest does not match measured files")
    sync_path = repo_root / "reports/forecasting_performance_audit/forecasting_hpc_sync_summary.md"
    sync_text = sync_path.read_text()
    stated_date = DATE_PATTERN.search(sync_text)
    tree_source = _source(results_root, {"generated": stated_date.group(0) if stated_date else None}, archive=True)
    tree_source["bytes"] = sum(path.stat().st_size for path in classified)
    tree_entries = {path.relative_to(historical_root).as_posix(): measured[path.relative_to(historical_root).as_posix()] for path in classified}
    tree_source["sha256"] = hashlib.sha256("".join(f"{digest}  {path}\n" for path, digest in sorted(tree_entries.items())).encode()).hexdigest()
    sources = [tree_source]
    sources.extend(_source(results_root / name, {}, archive=True) for name in HISTORICAL_SUMMARIES)
    repo_paths = _repo_paths(repo_root)
    repo_excluded = [path for path in repo_paths if is_cdf_path(path)]
    repo_classified = [path for path in repo_paths if path not in repo_excluded]
    sources.extend(_source(path, parse_inventory_json_metadata(path) if path.suffix == ".json" else {}, archive=False) for path in repo_classified)
    sources.sort(key=lambda source: str(source["path"]))
    hashes: defaultdict[str, list[str]] = defaultdict(list)
    for source in sources:
        hashes[str(source["sha256"])].append(str(source["path"]))
    duplicates: list[JsonValue] = []
    for digest, paths in sorted(hashes.items()):
        if len(paths) > 1:
            duplicate_paths: list[JsonValue] = list(paths)
            duplicates.append({"sha256": digest, "paths": duplicate_paths})
    exclusion_paths = sorted([*excluded, *repo_excluded], key=lambda path: str(path.absolute()))
    excluded_values: list[JsonValue] = [{"path": str(path.absolute()), "bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in exclusion_paths]
    claims: list[JsonValue] = [{"claim_id": match.group("claim"), "status": match.group("status")} for match in CLAIM_PATTERN.finditer((repo_root / "reports/dissertation_claim_ledger_2026-05.md").read_text())]
    model_counts = Counter(path.relative_to(results_root).parts[0] for path in classified if len(path.relative_to(results_root).parts) > 1)
    size_match = re.search(r"Result tree size:\s*([\d,]+) bytes", sync_text)
    stated_bytes = int(size_match.group(1).replace(",", "")) if size_match else None
    source_values: list[JsonValue] = list(sources)
    payload: JsonObject = {
        "schema": "forecasting-evidence-inventory-v1", "sources": source_values,
        "excluded_cdf_artifacts": excluded_values, "duplicates": duplicates, "forecasting_claims": claims,
        "post_fix": {"classified_file_count": len(classified), "per_model_counts": dict(sorted(model_counts.items()))},
        "controls": {"result_files": _control(EXPECTED_RESULT_FILES, len(result_paths)),
                     "summary_rows": _control(EXPECTED_SUMMARY_ROWS, _summary_rows(results_root / "forecasting_summary.csv")),
                     "result_tree_bytes": _control(stated_bytes, sum(path.stat().st_size for path in result_paths))},
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["inventory_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


def _markdown(inventory: JsonObject) -> str:
    controls, excluded, sources = inventory["controls"], inventory["excluded_cdf_artifacts"], inventory["sources"]
    return ("# Forecasting Evidence Inventory\n\n" f"Inventory SHA256: `{inventory['inventory_sha256']}`\n\n"
            "## Reconciliation controls\n\n" f"```json\n{json.dumps(controls, indent=2, sort_keys=True)}\n```\n\n"
            f"## Sources\n\n{len(sources) if isinstance(sources, list) else 0} classified sources.\n\n"
            f"## CDF exclusions\n\n{len(excluded) if isinstance(excluded, list) else 0} artifacts excluded from all classification.\n")


def _cleanup(paths: tuple[Path, ...]) -> None:
    for path in paths:
        try:
            if path.is_symlink() or not path.is_dir():
                path.unlink(missing_ok=True)
            else:
                shutil.rmtree(path)
        except OSError:
            continue


def write_inventory(historical_root: Path, repo_root: Path, out_json: Path, out_md: Path) -> JsonObject:
    inventory = build_inventory(historical_root.absolute(), repo_root.absolute())
    json_text = json.dumps(inventory, sort_keys=True, separators=(",", ":")) + "\n"
    markdown = _markdown(inventory)
    _ = out_json.parent.mkdir(parents=True, exist_ok=True)
    _ = out_md.parent.mkdir(parents=True, exist_ok=True)
    json_tmp, md_tmp = out_json.with_name(f".{out_json.name}.tmp"), out_md.with_name(f".{out_md.name}.tmp")
    json_backup, md_backup = out_json.with_name(f".{out_json.name}.bak"), out_md.with_name(f".{out_md.name}.bak")
    staging = (json_tmp, md_tmp, json_backup, md_backup)
    existed = (out_json.exists(), out_md.exists())
    _cleanup(staging)
    try:
        _ = json_tmp.write_text(json_text)
        _ = md_tmp.write_text(markdown)
        if existed[0]:
            _ = out_json.replace(json_backup)
        if existed[1]:
            _ = out_md.replace(md_backup)
        _ = json_tmp.replace(out_json)
        _ = md_tmp.replace(out_md)
    except OSError:
        if json_backup.exists():
            out_json.unlink(missing_ok=True)
            _ = json_backup.replace(out_json)
        elif not existed[0]:
            out_json.unlink(missing_ok=True)
        if md_backup.exists():
            out_md.unlink(missing_ok=True)
            _ = md_backup.replace(out_md)
        elif not existed[1]:
            out_md.unlink(missing_ok=True)
        raise
    finally:
        _cleanup(staging)
    return inventory
