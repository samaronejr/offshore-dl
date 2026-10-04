"""Local integration tests using the todo-7 bundle, symlinked data and fake SIFs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / "scripts/forecasting_hpo_sd2_launch"
BUNDLE = REPO / "reports/forecasting_repair/sd2/forecasting-hpo-v1.bundle"
PIN = "a4b8cb87e31f959c5d612ca31d0917f3dbd1bb97"
TREE = "6708f73410ff65c95ca055d4fe29eb021802f8c7"
BUNDLE_SHA = "4fbc073ba38d8dc158b720de820a9e511a37e978283e1b7d016da5d07c9d157e"
BUNDLE_V2 = REPO / "reports/forecasting_repair/sd2/forecasting-hpo-v2.bundle"
PIN_V2 = "e34dd06ff609bf883f0095c8f5964adeb356b8c3"
TREE_V2 = "ecfb8a2199fcd0e3f2acfab9df589b31882d4139"
BUNDLE_SHA_V2 = "9d11e70dc51082e388be40f71f571d839c33693e6967ac8775abd43ae9b8c1c8"


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _campaign_root(pin, tree, bundle_sha, bundle_ref, bundle_path):
    # Cleanup is part of the test, including the deliberately sealed checkout.
    with tempfile.TemporaryDirectory(prefix="fhpo-stage-test-") as temporary:
        base = Path(temporary)
        root = base / "fhpo-fixture"
        root.mkdir()
        source = base / "sibling/data/processed"
        source.mkdir(parents=True)
        link = base / "local/data/processed"
        link.parent.mkdir(parents=True)
        link.symlink_to(source, target_is_directory=True)
        files = []
        for dataset, count in (("ganymede", 7), ("volve", 6)):
            (source / dataset).mkdir()
            for index in range(count):
                relative = f"{dataset}/{index}.parquet"
                payload = relative.encode()
                (source / relative).write_bytes(payload)
                files.append({"path": f"data/processed/{relative}", "sha256": sha(payload)})
        # An individual file symlink must also become ordinary staged bytes.
        actual = source / "ganymede/0.parquet"
        external = base / "external.parquet"
        actual.rename(external)
        actual.symlink_to(external)
        sif = base / "candidate.sif"
        sif.write_bytes(b"deterministic fake SIF")
        manifest = b'{"cells": []}\n'
        (root / "manifest.json").write_bytes(manifest)
        config = {
            "schema": "fhpo-campaign-v1", "campaign": "fhpo-fixture",
            "compute_source": {
                "commit": pin, "tree": tree, "bundle_sha256": bundle_sha,
                "bundle_ref": bundle_ref,
                "bundle_local_path": str(bundle_path),
            },
            "manifest": {"sha256": sha(manifest)},
            "data": {"files": files, "local_root": str(link)},
            "sif": {"sha256": sha(sif.read_bytes()), "candidate_remote_paths": [str(sif)]},
        }
        (root / "campaign.json").write_text(json.dumps(config))
        try:
            yield root, config, sif
        finally:
            for path in root.rglob("*"):
                if not path.is_symlink():
                    path.chmod(path.stat().st_mode | 0o700)


@pytest.fixture
def campaign():
    yield from _campaign_root(
        PIN, TREE, BUNDLE_SHA, "refs/omo-compute/forecasting-hpo-v1", BUNDLE)


@pytest.fixture
def campaign_v2():
    yield from _campaign_root(
        PIN_V2, TREE_V2, BUNDLE_SHA_V2,
        "refs/omo-compute/forecasting-hpo-v2", BUNDLE_V2)


def run_stage(root):
    return subprocess.run(
        ["bash", str(LAUNCHER / "stage_campaign_root.sh"), str(root)],
        cwd=root.parent, capture_output=True, text=True, timeout=120,
    check=False,
    )


def save(root, config):
    (root / "campaign.json").write_text(json.dumps(config))


def test_staging_happy_and_completed_root_is_not_overwritten(campaign):
    root, config, _ = campaign
    result = run_stage(root)
    assert result.returncode == 0, result.stderr
    for name in ("logs", "results", "receipts", "accounting", "submissions", "sif", "optuna"):
        assert (root / name).is_dir()
    assert os.access(root / "optuna", os.W_OK)
    assert not subprocess.check_output(["find", str(root / "data"), "-type", "l"], text=True)
    receipt_path = root / "staging-receipt.json"
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    assert receipt["commit"] == PIN and receipt["tree"] == TREE
    assert receipt["bundle_sha256"] == BUNDLE_SHA
    assert receipt["sif_sha256"] == config["sif"]["sha256"]
    assert receipt["optuna_dir_writable"] is True
    assert receipt["data_hashes"] == {item["path"]: item["sha256"] for item in config["data"]["files"]}
    for relative, expected in receipt["data_hashes"].items():
        assert sha((root / relative).read_bytes()) == expected
    assert not list(root.glob(".staging-receipt-*"))
    checkout = root / "checkout"
    assert subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip() == "HEAD"
    for expected_tree, code in ((TREE, 0), ("0" * 40, 67)):
        gate = subprocess.run(
            [sys.executable, str(LAUNCHER / "source_gate.py"), PIN, expected_tree],
            cwd=checkout, capture_output=True, text=True, timeout=30,
        check=False,
        )
        assert gate.returncode == code, gate.stderr
    repeated = run_stage(root)
    assert repeated.returncode == 11
    assert receipt_path.read_bytes() == receipt_bytes


def test_staging_resolves_compute_source_from_campaign(campaign_v2):
    """The stager deploys the campaign's declared pin, not a hardcoded one."""
    root, _config, _ = campaign_v2
    result = run_stage(root)
    assert result.returncode == 0, result.stderr
    receipt = json.loads((root / "staging-receipt.json").read_bytes())
    assert receipt["commit"] == PIN_V2 and receipt["tree"] == TREE_V2
    assert receipt["bundle_sha256"] == BUNDLE_SHA_V2
    assert receipt["bundle_path"].endswith("source/forecasting-hpo-v2.bundle")
    checkout = root / "checkout"
    head = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    assert head == PIN_V2
    gate = subprocess.run(
        [sys.executable, str(LAUNCHER / "source_gate.py"), PIN_V2, TREE_V2],
        cwd=checkout, capture_output=True, text=True, timeout=30,
    check=False,
    )
    assert gate.returncode == 0, gate.stderr
    assert not (root / "source/forecasting-hpo-v1.bundle").exists()


def test_stager_has_no_hardcoded_pin():
    """The stager must not carry a baked-in pin that overrides campaign.json."""
    text = (LAUNCHER / "stage_campaign_root.sh").read_text()
    for stale in (PIN, TREE, BUNDLE_SHA, "forecasting-hpo-v1"):
        assert stale not in text


def test_sif_hash_mismatch_refuses_copy(campaign):
    root, _, sif = campaign
    sif.write_bytes(b"wrong hash")
    result = run_stage(root)
    assert result.returncode == 66, result.stderr
    assert not (root / "sif/offshore-dl_train.sif").exists()
    assert not (root / "staging-receipt.json").exists()


@pytest.mark.parametrize("field", ["commit", "tree", "bundle_sha256", "bundle_ref"])
def test_pin_mismatch_refuses_before_checkout(campaign, field):
    root, config, _ = campaign
    config["compute_source"][field] = "wrong"
    save(root, config)
    assert run_stage(root).returncode == 65
    assert not (root / "checkout").exists()


def test_corrupt_transferred_bundle_is_not_replaced(campaign):
    root, _, _ = campaign
    (root / "source").mkdir()
    bundle = root / "source/forecasting-hpo-v1.bundle"
    bundle.write_bytes(b"corrupt")
    assert run_stage(root).returncode == 65
    assert bundle.read_bytes() == b"corrupt"


def test_data_hash_mismatch_prevents_receipt(campaign):
    root, config, _ = campaign
    config["data"]["files"][0]["sha256"] = "0" * 64
    save(root, config)
    assert run_stage(root).returncode != 0
    assert not (root / "staging-receipt.json").exists()


def test_destination_symlink_is_not_followed(campaign):
    root, config, _ = campaign
    (root / "data").mkdir()
    (root / "data/processed").symlink_to(config["data"]["local_root"])
    result = run_stage(root)
    assert result.returncode != 0
    assert not (root / "staging-receipt.json").exists()


def test_reference_namespace_is_refused(campaign):
    root, _, _ = campaign
    protected = root.parent / "fsd2-protected"
    root.rename(protected)
    assert run_stage(protected).returncode == 64
    assert not (protected / "source").exists()


@pytest.mark.parametrize("available,count,device,raises,expected", [
    (True, 1, "cuda", False, 0),
    (False, 1, "cuda", False, 70),
    (True, 2, "cuda", False, 70),
    (True, 1, "cpu", False, 70),
    (True, 1, "cuda", True, 70),
])
def test_gpu_gate_contract(monkeypatch, available, count, device, raises, expected):
    spec = importlib.util.spec_from_file_location("fhpo_gpu_gate", LAUNCHER / "gpu_gate.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    events = []

    def ones(size, *, device):
        assert size == 1 and device == "cuda:0"
        events.append("allocation")
        return SimpleNamespace(device=SimpleNamespace(type=tensor_device))

    def synchronize():
        events.append("synchronize")
        if raises:
            raise RuntimeError("fixture CUDA failure")

    tensor_device = device
    torch = SimpleNamespace(
        ones=ones,
        cuda=SimpleNamespace(is_available=lambda: available, device_count=lambda: count,
                             synchronize=synchronize, get_device_name=lambda index: "fixture GPU"),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert module.main() == expected
    assert events == (["allocation", "synchronize"] if available and count == 1 else [])
