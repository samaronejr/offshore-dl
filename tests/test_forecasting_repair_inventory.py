from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.offshore_dl.analysis import forecasting_repair_inventory as inventory
from src.offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
)

EvidenceTree = tuple[Path, Path]
InventoryOutput = tuple[JsonObject, Path]
FIELDS = {"path", "host", "bytes", "sha256", "generated", "source_commit", "protocol_status", "claim_status", "predates_repairs", "bucket"}
HOSTS, PROTOCOLS = {"local-archive", "git-worktree", "LPS", "unknown"}, {"pre_mase_repair", "post_mase_repair", "unknown"}
CLAIMS, BUCKETS = {"claim_grade", "pending_rerun", "provenance_only", "historical", "diagnostic", "unknown"}, {"historical", "diagnostic", "screening", "claim_grade", "unknown"}
SCRIPT, SPEC = Path(__file__).parents[1] / "scripts/forecasting_repair_inventory.py", Path(__file__).parents[1] / "reports/forecasting_repair/forecasting_audit_spec.json"
LABELS = frozenset({"NONFINITE_PREDICTION", "MASE_DENOMINATOR_INSTABILITY", "MODEL_FAILURE", "HORIZON_DATA_INSUFFICIENT", "SPARSE_WELL", "SHUTDOWN_REGIME_FAILURE",
                    "TARGET_SCALE_SHIFT", "MISSINGNESS_HEAVY", "MULTIWELL_HETEROGENEITY", "TARGET_RANGE_DOMINATION", "BASELINE_BEATS_MODEL"})
SELECTION = {"median_mase_improvement_min": 0.10, "p90_mase_improvement_min": 0.10, "dataset_median_mae_regression_max": 0.05,
             "quantile_method": "linear", "finite_epsilon": 1e-12}
TOP_LEVEL = ("schema", "schema_version", "pre_registered_utc", "scenario_identity_key", "diagnostic_table_columns", "labels", "auxiliary_verdicts", "effective_mase", "selection_rule", "hold_conditions", "cross_venue_rule", "evidence_buckets")


class SpecSchemaError(ValueError):
    pass


def _object(value: JsonValue, message: str = "expected JSON object") -> JsonObject:
    if not is_json_object(value):
        raise SpecSchemaError(message)
    return value


def _objects(value: JsonValue) -> list[JsonObject]:
    if not isinstance(value, list) or not all(is_json_object(item) for item in value):
        raise SpecSchemaError("expected JSON object array")
    return [item for item in value if is_json_object(item)]


def _load_spec(path: Path) -> JsonObject:
    if not path.is_file():
        raise SpecSchemaError(f"audit spec not found: {path}")
    try:
        spec = _object(parse_json_value(path.read_text()), "audit spec must be a JSON object")
    except json.JSONDecodeError as exc:
        raise SpecSchemaError(f"audit spec is not valid JSON: {exc}") from exc
    if missing := [key for key in TOP_LEVEL if key not in spec]:
        raise SpecSchemaError(f"audit spec missing required key(s): {', '.join(missing)}")
    labels = _object(spec["labels"], "audit spec labels must be a JSON object")
    if set(labels) != set(LABELS) or len(labels) != 11:
        raise SpecSchemaError(f"audit spec label mismatch: {sorted(LABELS - set(labels))}")
    for name, value in labels.items():
        entry = _object(value, f"label {name}: entry must be a JSON object")
        rule = entry.get("rule")
        if not isinstance(rule, str) or not rule.strip():
            raise SpecSchemaError(f"label {name}: missing rule")
        _ = _object(entry.get("thresholds"), f"label {name}: missing thresholds")
    selection = _object(spec["selection_rule"], "selection_rule must be a JSON object")
    for key, expected in SELECTION.items():
        if selection.get(key) != expected:
            raise SpecSchemaError(f"selection_rule {key}: expected {expected!r}")
    return spec


def _write(path: Path, text: str) -> Path:
    _ = (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(text))
    return path


def _write_many(root: Path, paths: Iterator[str] | tuple[str, ...], text: str) -> None:
    for relative in paths:
        _ = _write(root / relative, text)


def _repo_fixture(repo: Path, stated_size: bool) -> None:
    audit = repo / "reports/forecasting_performance_audit"
    _ = _write(audit / "forecasting_hpc_sync_summary.md", "Result files: 2,784\n" + ("Result tree size: 123 bytes\n" if stated_size else "") + "Aggregate row count: 2,737 rows\n")
    _write_many(audit, ("forecasting_audit_manifest.json", "coverage.csv"), "{}\n")
    reports = ("forecasting_borda.json", "dissertation_claim_ledger_2026-05.md", "dissertation_result_manifest_2026-05.md",
               "dissertation_external_archive_manifest_2026-05.md", "dissertation_evidence_bundle_manifest_2026-05.md", "dissertation_sparse_exclusions_2026-05.csv")
    for name in reports:
        text = '{"bucket":"unsupported"}\n' if name == "forecasting_borda.json" else "| `C-FC-X-001` | `pending_rerun` | false |\n" if "claim_ledger" in name else "source\n"
        _ = _write(repo / "reports" / name, text)
    _ = _write(repo / "reports/forecast_mase_repair_smoke_20260610T144402Z/decision.md", "provenance only\n")
    sources = (*(f"src/offshore_dl/data/{name}" for name in ("forecasting_artifact_contract.py", "forecasting_artifact_consumer.py", "forecasting_result_evidence.py")),
               *(f"scripts/{name}" for name in ("aggregate_forecasting_results.py", "build_forecasting_mase_manifest.py", "run_statistical_tests.py")), "src/offshore_dl/analysis/forecasting_audit.py", "results/pre_fix/lstm/ganymede.json")
    for relative in sources:
        _ = _write(repo / relative, "{}\n" if relative.endswith(".json") else "historical source\n")
    target, link = repo / "shared/validator.py", repo / "src/offshore_dl/data/forecasting_artifact_validation.py"
    _ = _write(target, "validator source\n")
    _ = (link.parent.mkdir(parents=True, exist_ok=True), link.symlink_to(target))
    array = '[{"run_marker":"ARRAY_RUN_MARKER","protocol_status":"post_mase_repair","claim_status":"claim_grade","bucket":"screening","source_commit":"ELEMENT_COMMIT","generated_at":"2099-01-01","metric":NaN}]'
    models, datasets = ("chronos", "deeponet", "lstm", "patchtst", "tcn", "timesfm", "tirex"), ("ganymede", "inner_mongolia", "spe_berg")
    _write_many(repo, (f"results/pre_fix/{model}/summary_production_{dataset}.json" for model in models for dataset in datasets), array)
    _write_many(audit, (f"repo_dict_{index:03}.json" for index in range(665)), "{}")
    hostile = '{"generated_at":"REPO_CDF_DATE","source_commit":"REPO_CDF_COMMIT"'
    _write_many(repo, (f"results/pre_fix/{model}/cdf.json" for model in ("chronos", "deeponet", "lstm", "patchtst", "timesfm", "tirex")), hostile)
    _write_many(repo, ("results/pre_fix/summary_production_cdf.json", "results/pre_fix/_partial_cdf_99/hostile.json"), hostile)


def _tree_fixture(base: Path, stated_size: bool = True) -> EvidenceTree:
    storage, results = base / "storage", base / "storage/results/post_fix"
    (results / "lstm").mkdir(parents=True)
    with (results / "forecasting_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows((["model", "dataset", "horizon", "mode", "well", "status"], *( ("lstm", "ganymede", 7, "multi_well", "", "ok") for _ in range(2737))))
    _write_many(results, ("forecasting_summary_wide_mae.csv", "forecasting_summary_wide_r2_prod.csv"), "scenario,lstm\na,1\n")
    _write_many(results, ("chronos/cdf.json", "chronos/lstm_cdf.json", "_partial_cdf_7/anything.json"), '{"generated_at":"2999-12-31"}')
    _write_many(results, (f"inventory_aux_{index}.txt" for index in range(6)), "opaque")
    array = '[{"run_marker":"ARRAY_RUN_MARKER","metric":NaN},{"prediction":Infinity},{"prediction":-Infinity}]'
    _write_many(results, ("chronos/summary_production_ganymede.json", *(f"lstm/run_array_{index:02}.json" for index in range(26))), array)
    _ = (_write(results / "lstm/empty_run_array.json", "[]"),
         _write(results / "lstm/nonfinite_historical.json", '{"test_metrics":{"mase_flat":NaN},"test_predictions":[-Infinity]}'))
    payload = '{"generated_at":"2026-05-27","source_host":"mystery","protocol_status":"invented","claim_status":"invented","bucket":"invented","test_predictions":[1]}'
    for index in range(2784 - sum(path.is_file() for path in results.rglob("*"))):
        _ = _write(results / f"lstm/result_{index:04}.json", payload)
    historical, repo = base / "home/samarone/forecasting_2026/historical_audit", base / "home/samarone/Documents/final_msc_prh-forecasting-preprocessing"
    _ = (historical.parent.mkdir(parents=True), historical.symlink_to(storage))
    _repo_fixture(repo, stated_size)
    manifest = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(storage).as_posix()}\n" for path in sorted(results.rglob("*")) if path.is_file())
    _ = _write(repo / inventory.MANIFEST_PATH, manifest)
    for path in (path for root in (storage, repo) for path in root.rglob("*")):
        os.utime(path, (1_777_766_400, 1_777_766_400), follow_symlinks=False)
    return historical, repo


def _snapshot(tree: EvidenceTree) -> dict[Path, tuple[int, str]]:
    return {path: (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()) for root in tree for path in root.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def evidence_tree(tmp_path_factory: pytest.TempPathFactory) -> Iterator[EvidenceTree]:
    tree = _tree_fixture(tmp_path_factory.mktemp("inventory"))
    before = _snapshot(tree)
    yield tree
    assert _snapshot(tree) == before


def _run_cli(tree: EvidenceTree, output: Path) -> subprocess.CompletedProcess[str]:
    historical, repo = tree
    args = [str(SCRIPT), "--historical-root", str(historical), "--repo-root", str(repo), "--out-json", str(output / "inventory.json"), "--out-md", str(output / "inventory.md")]
    return subprocess.run([sys.executable, *args], check=False, capture_output=True, text=True)


@pytest.fixture(scope="module")
def valid_inventory(evidence_tree: EvidenceTree, tmp_path_factory: pytest.TempPathFactory) -> InventoryOutput:
    output = tmp_path_factory.mktemp("valid")
    assert (result := _run_cli(evidence_tree, output)).returncode == 0, result.stderr
    return _object(parse_json_value((output / "inventory.json").read_text())), output


def test_valid_cli_has_exact_fields_order_controls_and_no_arrays(evidence_tree: EvidenceTree, valid_inventory: InventoryOutput, tmp_path: Path) -> None:
    data, output = valid_inventory
    sources, controls = _objects(data["sources"]), _object(data["controls"])
    assert all(set(source) == FIELDS for source in sources)
    assert [str(source["path"]) for source in sources] == sorted(str(source["path"]) for source in sources)
    assert _object(controls["result_files"])["measured"] == 2784
    assert _object(controls["summary_rows"])["measured"] == 2737
    assert all(token not in (output / "inventory.json").read_text() for token in ("NaN", "Infinity", "test_predictions", "mase_flat"))
    canonical, repeated = dict(data), tmp_path / "repeated"
    digest = canonical.pop("inventory_sha256")
    assert digest == hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    repeated.mkdir()
    assert _run_cli(evidence_tree, repeated).returncode == 0
    assert (output / "inventory.json").read_bytes() == (repeated / "inventory.json").read_bytes()


def test_cdf_appears_only_in_exclusion_accounting(evidence_tree: EvidenceTree, valid_inventory: InventoryOutput) -> None:
    data, _ = valid_inventory
    files = sorted((path for root in evidence_tree for path in root.rglob("*") if path.is_file() and inventory.is_cdf_path(path)), key=lambda path: str(path.absolute()))
    excluded = _objects(data["excluded_cdf_artifacts"])
    assert [str(row["path"]) for row in excluded] == [str(path.absolute()) for path in files]
    assert len({str(row["path"]) for row in excluded}) == len(excluded) == 11
    for row, path in zip(excluded, files, strict=True):
        assert set(row) == {"path", "bytes", "sha256"}
        assert (row["bytes"], row["sha256"]) == (path.stat().st_size, inventory.sha256_file(path))
    remainder = {key: value for key, value in data.items() if key != "excluded_cdf_artifacts"}
    assert not any(inventory.is_cdf_path(Path(str(row["path"]))) for row in _objects(data["sources"]))
    assert "REPO_CDF" not in str(remainder) and "2999-12-31" not in str(remainder)


@pytest.mark.parametrize("contract", ["enums", "symlink", "size"])
def test_inventory_metadata_contracts(contract: str, evidence_tree: EvidenceTree, valid_inventory: InventoryOutput) -> None:
    data, output = valid_inventory
    paths = [str(row["path"]) for row in _objects(data["sources"])]
    enums = tuple({item.value for item in enum} for enum in (inventory.Host, inventory.ProtocolStatus, inventory.ClaimStatus, inventory.Bucket))
    checks = {"enums": enums == (HOSTS, PROTOCOLS, CLAIMS, BUCKETS),
              "symlink": len(set(paths)) == len(paths) and any(str(evidence_tree[0].absolute()) in path for path in paths),
              "size": (output / "inventory.json").stat().st_size < 1_000_000}
    assert checks[contract]


def test_missing_stated_tree_size_is_unknown(tmp_path: Path) -> None:
    size = _object(_object(inventory.build_inventory(*_tree_fixture(tmp_path / "fixture", False))["controls"])["result_tree_bytes"])
    assert size["stated"] is None and size["stated_vs_measured"] == "unknown"


@pytest.mark.parametrize("operation", ["success", "write", "replace"])
def test_output_publication_is_atomic(operation: str, evidence_tree: EvidenceTree, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_json, out_md = tmp_path / "inventory.json", tmp_path / "inventory.md"
    _ = (out_json.write_text("old-json"), out_md.write_text("old-md"))
    if operation == "success":
        _ = _write(tmp_path / ".inventory.json.bak/nested/residue", "hostile")
        _ = inventory.write_inventory(*evidence_tree, out_json, out_md)
        assert _object(parse_json_value(out_json.read_text()))["schema"] == "forecasting-evidence-inventory-v1"
    else:
        original_write, original_replace = Path.write_text, Path.replace
        def fail_write(path: Path, data: str, encoding: str | None = None, errors: str | None = None, newline: str | None = None) -> int:
            if operation == "write" and path.name.endswith("inventory.md.tmp"):
                raise OSError("injected write failure")
            return original_write(path, data, encoding=encoding, errors=errors, newline=newline)
        def fail_replace(path: Path, target: Path) -> Path:
            if operation == "replace" and path.name.endswith("inventory.md.tmp"):
                raise OSError("injected replace failure")
            return original_replace(path, target)
        _ = (monkeypatch.setattr(Path, "write_text", fail_write), monkeypatch.setattr(Path, "replace", fail_replace))
        with pytest.raises(OSError, match="injected"):
            _ = inventory.write_inventory(*evidence_tree, out_json, out_md)
        assert (out_json.read_text(), out_md.read_text()) == ("old-json", "old-md")
    assert not any(path.name.endswith((".tmp", ".bak")) for path in tmp_path.iterdir())


@pytest.mark.parametrize("document", ['[{"metric":NaN},{"prediction":Infinity},{"prediction":-Infinity}]', "[]"])
def test_inventory_parser_accepts_array_roots_as_metadata_empty(tmp_path: Path, document: str) -> None:
    assert inventory.parse_inventory_json_metadata(_write(tmp_path / "array.json", document)) == {}


def test_repo_array_elements_never_become_source_metadata(valid_inventory: InventoryOutput) -> None:
    data, output = valid_inventory
    source = next(row for row in _objects(data["sources"]) if str(row["path"]).endswith("results/pre_fix/chronos/summary_production_ganymede.json"))
    assert (source["protocol_status"], source["claim_status"], source["bucket"], source["predates_repairs"], source["source_commit"]) == ("pre_mase_repair", "historical", "historical", True, None)
    assert all(token not in (output / "inventory.json").read_text() for token in ("ARRAY_RUN_MARKER", "ELEMENT_COMMIT", "run_marker", "prediction"))


def test_inventory_parser_sanitizes_standard_nonfinite_constants(tmp_path: Path) -> None:
    metadata = inventory.parse_inventory_json_metadata(_write(tmp_path / "historical.json", '{"metric":NaN,"predictions":[Infinity,-Infinity]}'))
    assert all(token not in json.dumps(metadata, allow_nan=False) for token in ("NaN", "Infinity"))


@pytest.mark.parametrize("document", ["{", "[", '[{"metric":1,"metric":2}]', '{"metric":1,"metric":2}', "null", "true", "1", '"text"'])
def test_inventory_parser_rejects_structurally_invalid_json(tmp_path: Path, document: str) -> None:
    with pytest.raises(inventory.InventoryError, match="invalid result artifact"):
        _ = inventory.parse_inventory_json_metadata(_write(tmp_path / "invalid.json", document))


@pytest.mark.parametrize("document", ["{", "null"])
def test_cli_rejects_malformed_or_wrong_schema_without_outputs(evidence_tree: EvidenceTree, tmp_path: Path, document: str) -> None:
    bad = tmp_path / "historical"
    (bad / "results/post_fix").mkdir(parents=True)
    for path in (evidence_tree[0] / "results/post_fix").rglob("*"):
        target = bad / "results/post_fix" / path.relative_to(evidence_tree[0] / "results/post_fix")
        target.mkdir(exist_ok=True) if path.is_dir() else os.link(path, target)
    broken = next((bad / "results/post_fix/lstm").glob("*.json"))
    _ = (broken.unlink(), broken.write_text(document))
    output = tmp_path / "out"
    output.mkdir()
    result = _run_cli((bad, evidence_tree[1]), output)
    assert result.returncode != 0 and "invalid result artifact" in result.stderr and list(output.iterdir()) == []


def test_cli_empty_root_has_exact_error_and_no_outputs(tmp_path: Path) -> None:
    tree, output = (tmp_path / "empty", tmp_path / "repo"), tmp_path / "out"
    _ = (tree[0].mkdir(), tree[1].mkdir(), output.mkdir())
    result = _run_cli(tree, output)
    assert result.returncode != 0 and "expected 2784 result files, measured 0" in result.stderr and list(output.iterdir()) == []


def test_shipped_spec_satisfies_machine_schema() -> None:
    assert len(_object((spec := _load_spec(SPEC))["labels"])) == 11
    assert _object(spec["selection_rule"])["median_mase_improvement_min"] == 0.10


@pytest.mark.parametrize("dropped", sorted(LABELS))
def test_loader_rejects_spec_missing_any_single_label(dropped: str, tmp_path: Path) -> None:
    _ = _object((spec := _load_spec(SPEC))["labels"]).pop(dropped)
    broken = _write(tmp_path / "spec.json", json.dumps(spec))
    with pytest.raises(SpecSchemaError) as excinfo:
        _ = _load_spec(broken)
    assert dropped in str(excinfo.value)


def test_loader_rejects_absent_spec(tmp_path: Path) -> None:
    with pytest.raises(SpecSchemaError, match="not found"):
        _ = _load_spec(tmp_path / "missing.json")


def test_loader_rejects_label_without_thresholds(tmp_path: Path) -> None:
    _ = _object(_object((spec := _load_spec(SPEC))["labels"])["SPARSE_WELL"]).pop("thresholds")
    broken = _write(tmp_path / "spec.json", json.dumps(spec))
    with pytest.raises(SpecSchemaError, match="SPARSE_WELL"):
        _ = _load_spec(broken)


def test_loader_rejects_altered_selection_threshold(tmp_path: Path) -> None:
    _object((spec := _load_spec(SPEC))["selection_rule"])["dataset_median_mae_regression_max"] = 0.5
    broken = _write(tmp_path / "spec.json", json.dumps(spec))
    with pytest.raises(SpecSchemaError, match="dataset_median_mae_regression_max"):
        _ = _load_spec(broken)
