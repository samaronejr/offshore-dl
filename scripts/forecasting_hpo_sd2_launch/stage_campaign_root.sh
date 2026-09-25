#!/usr/bin/env bash
# Usage: stage_campaign_root.sh <ROOT> (login node or local fixture).
# Transfer campaign.json and manifest.json to ROOT first. Inputs may already be
# at ROOT/source/<bundle-ref-name>.bundle and ROOT/data/processed; otherwise
# bundle_local_path and data.local_root in campaign.json supply local files.
# Remote paths must be transferred before invoking this script on the login node.
set -euo pipefail
umask 077
export GIT_OPTIONAL_LOCKS=0
if [ "$#" -ne 1 ]; then
  printf 'fhpo: usage: stage_campaign_root.sh <ROOT>\n' >&2
  exit 64
fi
python3 - "$1" <<'PY'
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

class StagingError(Exception):
    def __init__(self, message, code=65):
        super().__init__(message)
        self.code = code


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify(path, expected, label):
    actual = digest(path)
    if actual != expected:
        raise StagingError("%s_MISMATCH=%s" % (label, path))
    return actual


def _hex_field(source, key, length):
    value = source.get(key)
    if not isinstance(value, str) or not re.fullmatch(
        "[0-9a-f]{%d}" % length, value
    ):
        raise StagingError("COMPUTE_SOURCE_INVALID=%s" % key)
    return value


def destination(root, relative):
    """Never write through an existing destination symlink, even a parent."""
    path = root
    for part in Path(relative).parts:
        path = path / part
        if path.is_symlink():
            raise StagingError("DESTINATION_SYMLINK=%s" % path)
    return path


def copy_verified(source, target, expected, label):
    # Check before copying (especially SIFs), then check the staged bytes too.
    verify(source, expected, label)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as output, source.open("rb") as input_stream:
        shutil.copyfileobj(input_stream, output, 1024 * 1024)
    return verify(target, expected, label)


def git(checkout, *args):
    return subprocess.run(
        ["git", "-C", str(checkout), *args], check=True,
        capture_output=True, text=True,
    ).stdout.strip()


def main():
    requested = Path(sys.argv[1]).absolute()
    root = requested.resolve()
    if requested.is_symlink() or root == Path("/") or any(
        part.startswith("fsd2-") for part in root.parts
    ):
        raise StagingError("ROOT_INVALID", 64)
    campaign_path = root / "campaign.json"
    campaign_bytes = campaign_path.read_bytes()
    campaign = json.loads(campaign_bytes)
    if campaign["schema"] != "fhpo-campaign-v1":
        raise StagingError("CAMPAIGN_SCHEMA_INVALID", 64)
    receipt_path = destination(root, "staging-receipt.json")
    if receipt_path.exists():
        raise StagingError("ALREADY_STAGED", 11)
    source = campaign["compute_source"]
    # The bound campaign.json is the pin authority: bundle bytes, the bundle's
    # ref tip, and the checkout are all verified against its declared values.
    pin = _hex_field(source, "commit", 40)
    tree_expected = _hex_field(source, "tree", 40)
    bundle_sha_expected = _hex_field(source, "bundle_sha256", 64)
    bundle_ref = source.get("bundle_ref")
    if not isinstance(bundle_ref, str) or not re.fullmatch(
        r"refs/[A-Za-z0-9][A-Za-z0-9/_-]*", bundle_ref
    ) or ".." in bundle_ref or bundle_ref.endswith(("/", ".lock")):
        raise StagingError("COMPUTE_SOURCE_INVALID=bundle_ref")
    bundle_name = bundle_ref.rsplit("/", 1)[-1] + ".bundle"
    manifest_sha = verify(root / "manifest.json", campaign["manifest"]["sha256"], "MANIFEST")
    for name in (
        "logs", "results", "receipts", "accounting", "submissions", "sif",
        "optuna", "source", "data/processed", "preflight/optuna", "receipts/preflight",
    ):
        destination(root, name).mkdir(parents=True, exist_ok=True)
    journal = destination(root, "submissions.jsonl")
    if not journal.exists():
        journal.touch(exist_ok=False)
    optuna = root / "optuna"
    optuna.chmod(optuna.stat().st_mode | 0o700)
    if not os.access(str(optuna), os.W_OK):
        raise StagingError("OPTUNA_NOT_WRITABLE", 73)
    # Prove actual create/write/remove access, not only permission bits.
    with tempfile.TemporaryFile(dir=str(optuna)) as probe:
        probe.write(b"writable\n")
        probe.flush()
        os.fsync(probe.fileno())

    bundle = destination(root, "source/" + bundle_name)
    if not bundle.exists():
        copy_verified(Path(source["bundle_local_path"]), bundle, bundle_sha_expected, "BUNDLE")
    bundle_sha = verify(bundle, bundle_sha_expected, "BUNDLE")
    checkout = destination(root, "checkout")
    if not checkout.exists():
        git(root, "init", "--quiet", str(checkout))
        git(checkout, "bundle", "verify", str(bundle))
        refs = git(checkout, "bundle", "list-heads", str(bundle), bundle_ref)
        if refs != "%s %s" % (pin, bundle_ref):
            raise StagingError("BUNDLE_REF_MISMATCH")
        git(checkout, "fetch", "--quiet", str(bundle), bundle_ref)
        git(checkout, "checkout", "--detach", "--quiet", pin)
    # Existing checkouts are verified, never removed or reset.
    head = git(checkout, "rev-parse", "HEAD")
    tree = git(checkout, "rev-parse", "HEAD^{tree}")
    status = git(checkout, "status", "--porcelain=v1", "--untracked-files=all")
    if head != pin or tree != tree_expected or status or git(checkout, "rev-parse", "--abbrev-ref", "HEAD") != "HEAD":
        raise StagingError("CHECKOUT_MISMATCH", 67)
    destination(checkout, "data/processed").mkdir(parents=True, exist_ok=True)
    if git(checkout, "status", "--porcelain=v1", "--untracked-files=all"):
        raise StagingError("CHECKOUT_DIRTY", 67)

    if "batch" in campaign:
        contract = campaign["batch"]
        if contract.get("schema") != "fhpo-batch-v1" or contract.get("fresh_studies") is not True:
            raise StagingError("BATCH_CONTRACT_INVALID")
        if contract.get("qualification") is True and not root.name.startswith("fhpo-qualify-"):
            raise StagingError("QUALIFICATION_ROOT_REQUIRED")
        for relative in ("src/offshore_dl/training/optuna_sampler.py",
                         "src/offshore_dl/training/hpo_batch_admission.py"):
            if not (checkout / relative).is_file():
                raise StagingError("BATCH_COMPUTE_NOT_DEPLOYED=" + relative)
        if any((root / "optuna").iterdir()) or any((root / "receipts").glob("cell-*.json")):
            raise StagingError("FRESH_BATCH_ROOT_REQUIRED")
        for name in ("slurm_hpo_batch.sh", "hpo_batch.py", "hpo_batch_worker.sh", "hpo_batch_worker.py"):
            if not (root / "bin" / name).is_file():
                raise StagingError("BATCH_BIN_MISSING=" + name)

    hashes = {}
    for item in campaign["data"]["files"]:
        relative = PurePosixPath(item["path"])
        if (relative.parts[:2] != ("data", "processed") or ".." in relative.parts
                or relative.suffix != ".parquet" or str(relative) in hashes):
            raise StagingError("DATA_PATH_INVALID", 69)
        target = destination(root, str(relative))
        if not target.exists():
            # Opening the source file follows both directory and file symlinks.
            local = Path(campaign["data"]["local_root"]) / relative.relative_to("data/processed")
            copy_verified(local, target, item["sha256"], "DATA")
        hashes[str(relative)] = verify(target, item["sha256"], "DATA")
    if len(hashes) != 13:
        raise StagingError("DATA_COUNT=%s" % len(hashes), 69)
    for path in (root / "data").rglob("*"):
        if path.is_symlink():
            raise StagingError("DATA_SYMLINK=%s" % path, 69)
        if path.suffix == ".parquet" and str(path.relative_to(root)) not in hashes:
            raise StagingError("DATA_UNDECLARED=%s" % path, 69)

    sif = destination(root, "sif/offshore-dl_train.sif")
    sif_sha = campaign["sif"]["sha256"]
    sif_source = "pre-staged"
    if not sif.exists():
        for candidate in campaign["sif"]["candidate_remote_paths"]:
            path = Path(candidate)
            if not path.is_file():
                continue
            if digest(path) != sif_sha:
                print("fhpo: SIF_CANDIDATE_MISMATCH=%s" % path, file=sys.stderr)
                continue
            copy_verified(path, sif, sif_sha, "SIF")
            sif_source = str(path)
            break
        else:
            raise StagingError("SIF_NO_HASH_MATCH", 66)
    verify(sif, sif_sha, "SIF")
    sif.chmod(0o444)
    # Only the compute checkout is sealed; Optuna storage stays writable.
    for path in sorted(checkout.rglob("*"), reverse=True):
        if not path.is_symlink():
            path.chmod(path.stat().st_mode & ~0o222)
    checkout.chmod(checkout.stat().st_mode & ~0o222)
    bins = {}
    if (root / "bin").is_dir():
        bins = {path.name: digest(path) for path in sorted((root / "bin").iterdir()) if path.is_file()}
    if campaign_path.read_bytes() != campaign_bytes:
        raise StagingError("CAMPAIGN_CHANGED")
    receipt = {
        "schema": "fhpo-staging-v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": socket.getfqdn(), "root": str(root),
        "commit": head, "tree": tree, "checkout_head": head, "checkout_tree": tree,
        "porcelain_empty": True, "detached": True,
        "bundle_sha256": bundle_sha, "bundle_path": str(bundle),
        "sif_sha256": sif_sha, "sif_path": str(sif), "sif_source": sif_source,
        "data_files_verified": len(hashes), "data_hashes": hashes,
        "optuna_dir_writable": True, "manifest_sha256": manifest_sha,
        "campaign_sha256": hashlib.sha256(campaign_bytes).hexdigest(), "bin": bins,
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=str(root), prefix=".staging-receipt-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(receipt, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Atomic publication without replacing an existing completed receipt.
        os.link(str(temporary), str(receipt_path))
    finally:
        if temporary is not None:
            temporary.unlink()
    print("STAGING=passed", flush=True)


try:
    main()
except StagingError as exc:
    print("fhpo: %s" % exc, file=sys.stderr)
    sys.exit(exc.code)
except subprocess.CalledProcessError as exc:
    print("fhpo: GIT_FAILED %s" % exc.stderr, file=sys.stderr)
    sys.exit(65)
except (OSError, ValueError, KeyError, TypeError) as exc:
    print("fhpo: STAGING_FAILED %s" % exc, file=sys.stderr)
    sys.exit(65)
PY
