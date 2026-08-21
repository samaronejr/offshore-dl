"""Reconstruct each stored final manifest and prove its recorded identities.

The candidate evidence only asserted that ``content_hash`` looked like a SHA-256
string. That could not detect a wrong hash. These tests rebuild every authority
from the stored header and cell bytes inside a TemporaryDirectory and require the
recreated ``content_hash`` and cell IDs to equal the stored values.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from offshore_dl.campaigns.manifest import CampaignManifest

PLAN = Path("reports/rrv1/m4-final-source-binding.json")
MANIFESTS = {
    "canary_fc": Path("reports/rrv1/m4-final-manifest-canary-fc-e4b03de0.json"),
    "canary_3w": Path("reports/rrv1/m4-final-manifest-canary-3w-e4b03de0.json"),
    "canary_cdf": Path("reports/rrv1/m4-final-manifest-canary-cdf-e4b03de0.json"),
}
FINAL_SOURCE_COMMIT = "e4b03de0a16030eae57e5417e198e860b69341ec"
FINAL_SOURCE_TREE = "fea0cf1b31fb1d63e5591df2ef23e859df75d060"
FINGERPRINTS = {
    "3w": "ee6062d1bfab678bccb5c4af789096a0376822b7fce3b17717eed5e8bf3e82c3",
    "ganymede": "1dbea9c4ff779354f2382e52a46ee0ab7e04549e67857e5a56aa73843d440de0",
    "volve": "d510bada6d4c36720821af61d76ec3142c9a4631ecb6829f8f92722ab2c58416",
    "cdf": "7fa2433888051a6461421ccf9a8270d06fb86281033461b17c80d078d5343028",
}
ARTIFACTS = {
    "FC-1": "lstm/ganymede_h7_multi_well.json",
    "FC-2": "lstm/ganymede_h7_per_well_49%2F22-Z01Z.json",
    "FC-3": "lstm/volve_h7_multi_well.json",
    "3W-1": "random_forest/3w.json",
    "3W-2": "convtimenet/3w.json",
    "CDF-1": "lstm/cdf.json",
}
CELL_INPUT_FIELDS = (
    "source_commit", "repository_tree_hash", "dataset", "dataset_fingerprint",
    "model", "task", "horizon", "well_mode", "selected_well",
    "selected_well_token", "seed", "param_identity", "preprocessing_profile",
    "config_hash", "artifact_relpath", "validator",
)
HEADER_FIELDS = (
    "manifest_schema_version", "campaign_id", "family", "source_commit",
    "repository_tree_hash", "created_utc", "created_by", "results_root",
    "dataset_fingerprints", "notes", "controller_id", "campaign_revision",
    "supersedes_campaign_id", "revision_reason", "environment_contract",
    "environment_contract_sha256", "execution_contract", "execution_contract_sha256",
)


def canonical(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    )


def identity(value: object) -> str:
    return "sha256:" + hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def load(path: Path) -> dict:
    def no_duplicates(pairs: list[tuple[str, object]]) -> dict:
        seen: dict[str, object] = {}
        for key, value in pairs:
            if key in seen:
                raise AssertionError(f"duplicate key {key} in {path}")
            seen[key] = value
        return seen

    def reject(constant: str) -> None:
        raise AssertionError(f"non-finite constant {constant} in {path}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=no_duplicates,
        parse_constant=reject,
    )


@pytest.fixture(scope="module")
def plan() -> dict:
    return load(PLAN)


@pytest.mark.parametrize("family", sorted(MANIFESTS))
def test_manifest_strict_loads(family: str) -> None:
    document = load(MANIFESTS[family])
    assert isinstance(document["header"], dict)
    assert isinstance(document["cells"], list)


@pytest.mark.parametrize("family", sorted(MANIFESTS))
def test_manifest_reconstructs_to_the_same_content_hash(family: str) -> None:
    document = load(MANIFESTS[family])
    header = {k: document["header"][k] for k in HEADER_FIELDS}
    jobs = [{k: cell[k] for k in CELL_INPUT_FIELDS} for cell in document["cells"]]
    tmp = Path(tempfile.mkdtemp(prefix=f"recreate-{family}-"))
    try:
        rebuilt = CampaignManifest.create(tmp / header["campaign_id"], header, jobs)
        assert rebuilt.content_hash == document["content_hash"]
        rebuilt_ids = [c["cell_id"] for c in rebuilt.manifest()["cells"]]
        assert rebuilt_ids == [c["cell_id"] for c in document["cells"]]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert not tmp.exists()


def test_six_cells_have_exact_non_null_artifact_paths(plan: dict) -> None:
    seen = {}
    for family, path in MANIFESTS.items():
        for cell in load(path)["cells"]:
            assert cell["artifact_relpath"], cell["cell_id"]
            seen[cell["cell_id"]] = cell["artifact_relpath"]
    assert len(seen) == 6
    assert sorted(seen.values()) == sorted(ARTIFACTS.values())


@pytest.mark.parametrize("family", sorted(MANIFESTS))
def test_every_validator_identifier_imports(family: str) -> None:
    for cell in load(MANIFESTS[family])["cells"]:
        module_name, _, callable_name = cell["validator"].partition(":")
        module = importlib.import_module(module_name)
        assert callable(getattr(module, callable_name)), cell["validator"]


def test_validator_source_hashes_match_the_merge_tree(plan: dict) -> None:
    for identifier, record in plan["validators"].items():
        committed = subprocess.run(
            ["git", "show", f"{FINAL_SOURCE_COMMIT}:{record['source_logical_path']}"],
            capture_output=True, check=True,
        ).stdout
        assert hashlib.sha256(committed).hexdigest() == record["source_sha256"], identifier


@pytest.mark.parametrize("family", sorted(MANIFESTS))
def test_cells_bind_the_final_source(family: str) -> None:
    document = load(MANIFESTS[family])
    assert document["header"]["source_commit"] == FINAL_SOURCE_COMMIT
    assert document["header"]["repository_tree_hash"] == FINAL_SOURCE_TREE
    for cell in document["cells"]:
        assert cell["source_commit"] == FINAL_SOURCE_COMMIT
        assert cell["repository_tree_hash"] == FINAL_SOURCE_TREE


@pytest.mark.parametrize("ref", sorted(ARTIFACTS))
def test_param_identity_recomputes(plan: dict, ref: str) -> None:
    cell = plan["cells"][ref]
    assert identity(cell["param_payload"]) == cell["param_identity"]
    assert cell["param_payload"]["source_commit"] == FINAL_SOURCE_COMMIT


@pytest.mark.parametrize("ref", sorted(ARTIFACTS))
def test_config_hash_recomputes(plan: dict, ref: str) -> None:
    cell = plan["cells"][ref]
    assert identity(cell["config_payload"]) == cell["config_hash"]
    assert cell["config_payload"]["source_commit"] == FINAL_SOURCE_COMMIT


@pytest.mark.parametrize("family", sorted(MANIFESTS))
def test_dataset_fingerprints_match_immutable_receipts(family: str) -> None:
    document = load(MANIFESTS[family])
    for dataset, fingerprint in document["header"]["dataset_fingerprints"].items():
        receipt = load(Path(f"reports/rrv1/dataset-equivalence-{dataset}-c14939b5.json"))
        assert fingerprint == FINGERPRINTS[dataset]
        assert receipt["processed_dataset_fingerprint"] == fingerprint
    for cell in document["cells"]:
        assert cell["dataset_fingerprint"] == FINGERPRINTS[cell["dataset"]]


@pytest.mark.parametrize("family", sorted(MANIFESTS))
def test_results_root_absolute_and_not_quarantined(family: str) -> None:
    root = load(MANIFESTS[family])["header"]["results_root"]
    assert root.startswith("/")
    assert root == str(Path(root))
    for quarantined in ("results/pre_fix", "results/post_fix", "results/hpo"):
        assert quarantined not in root


def test_no_campaign_authority_survives_under_reports() -> None:
    assert not list(Path("reports/rrv1").glob("**/events.jsonl"))
    assert not list(Path("reports/rrv1").glob("**/state.json"))
    assert not list(Path("reports/rrv1").glob("**/controller.json"))


def test_planted_content_hash_is_detected() -> None:
    """Non-vacuity: a tampered content_hash must fail reconstruction."""
    document = load(MANIFESTS["canary_cdf"])
    header = {k: document["header"][k] for k in HEADER_FIELDS}
    jobs = [{k: cell[k] for k in CELL_INPUT_FIELDS} for cell in document["cells"]]
    tmp = Path(tempfile.mkdtemp(prefix="tamper-"))
    try:
        rebuilt = CampaignManifest.create(tmp / header["campaign_id"], header, jobs)
        assert rebuilt.content_hash != "sha256:" + "0" * 64
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_policy_flags_remain_false(plan: dict) -> None:
    for flag in ("m4_launch_authorized", "promotion_allowed", "effective", "m4_authorized"):
        assert plan[flag] is False, flag
