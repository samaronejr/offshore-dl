"""Verify an fsd2-campaign-v1 campaign.json against its named sources.

Recomputes every sha256 in the campaign file from the source it names:
the manifest file, the git bundle file, the immutable-identities entries
against the local data root, the five configs via `git show <pin>:<file>`,
and the pinned commit's tree. Also checks the four stage arrays cover
exactly 0..39 without overlap, that stage limits respect the slot caps,
and that all 40 manifest cells carry a dataset_fingerprint_sha256 equal
to the canonical-JSON recipe over the original path strings.

Usage: python3 campaign_check.py --campaign <path-to-campaign.json>
Prints CAMPAIGN_CHECK=passed and exits 0, or prints
MISMATCH <field> <expected> <actual> and exits 3.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from typing import Any

CONFIG_PATHS = (
    "configs/base.yaml",
    "configs/data/ganymede.yaml",
    "configs/data/volve.yaml",
    "configs/models/lstm.yaml",
    "configs/models/patchtst.yaml",
)
DATA_PREFIX = "data/processed/"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(obj: Any) -> str:
    return sha256_bytes(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    )


class Mismatch(Exception):
    def __init__(self, field: str, expected: Any, actual: Any) -> None:
        super().__init__(field)
        self.field = field
        self.expected = expected
        self.actual = actual


def check(condition: bool, field: str, expected: Any, actual: Any) -> None:
    if not condition:
        raise Mismatch(field, expected, actual)


def git(repo: str, *args: str) -> bytes:
    proc = subprocess.run(
        ["git", "-C", repo, *args], capture_output=True, check=False
    )
    if proc.returncode != 0:
        raise Mismatch(
            "git",
            " ".join(args),
            proc.stderr.decode("utf-8", "replace").strip() or "error",
        )
    return proc.stdout


def repo_root_for(path: str) -> str:
    proc = subprocess.run(
        ["git", "-C", os.path.dirname(path), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise Mismatch("git", "rev-parse --show-toplevel", proc.stderr.strip())
    return proc.stdout.strip()


def expand_array(spec: str) -> list[int]:
    """Expand a Slurm array spec like '2-15' or '4,7,9' to indices."""
    out = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True,
                        help="path to campaign.json")
    args = parser.parse_args()

    try:
        with open(args.campaign, encoding="utf-8") as campaign_file:
            campaign = json.load(campaign_file)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"MISMATCH campaign readable-json true {exc}")
        return 3

    try:
        run(campaign)
    except Mismatch as exc:
        print(f"MISMATCH {exc.field} {exc.expected} {exc.actual}")
        return 3
    print("CAMPAIGN_CHECK=passed")
    return 0


def run(campaign: dict[str, Any]) -> None:
    check(campaign.get("schema") == "fsd2-campaign-v1", "schema",
          "fsd2-campaign-v1", campaign.get("schema"))

    manifest_path = campaign["manifest"]["local_path"]
    manifest_sha = sha256_file(manifest_path)
    check(manifest_sha == campaign["manifest"]["sha256"],
          "manifest.sha256", manifest_sha, campaign["manifest"]["sha256"])
    with open(manifest_path, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)

    src = campaign["compute_source"]
    bundle_sha = sha256_file(src["bundle_local_path"])
    check(bundle_sha == src["bundle_sha256"],
          "compute_source.bundle_sha256", bundle_sha,
          src["bundle_sha256"])

    repo = repo_root_for(manifest_path)
    tree = git(repo, "rev-parse", src["commit"] + "^{tree}").decode().strip()
    check(tree == src["tree"], "compute_source.tree", tree, src["tree"])

    ident_path = campaign["data"]["identities_local_path"]
    with open(ident_path, encoding="utf-8") as ident_file:
        ident = json.load(ident_file)
    ident_files = []
    for ds in sorted(ident["dataset_fingerprints"]):
        fp = ident["dataset_fingerprints"][ds]
        ident_files.extend(fp["files"])
        got = campaign["data"]["fingerprints"].get(ds)
        check(got == fp["sha256"], f"data.fingerprints.{ds}",
              fp["sha256"], got)
        recomputed = canonical_sha256(fp["files"])
        check(recomputed == fp["sha256"], f"ident.fingerprints.{ds}",
              fp["sha256"], recomputed)
    local_root = campaign["data"]["local_root"]
    for entry in campaign["data"]["files"]:
        rel = entry["path"]
        check(rel.startswith(DATA_PREFIX), "data.files.path",
              DATA_PREFIX + "*", rel)
        fs_path = os.path.join(local_root, rel[len(DATA_PREFIX):])
        try:
            actual = sha256_file(fs_path)
        except OSError:
            actual = "MISSING " + fs_path
        check(actual == entry["sha256"],
              f"data.files {rel[len(DATA_PREFIX):]}",
              actual, entry["sha256"])
    check(campaign["data"]["files"] == ident_files, "data.files",
          ident_files, campaign["data"]["files"])
    check(len(campaign["data"]["files"]) == ident["data_file_count"],
          "data.files.count", ident["data_file_count"],
          len(campaign["data"]["files"]))

    # Cross-check the pinned identities against immutable-identities.json.
    check(src["commit"] == ident["source_commit"],
          "compute_source.commit", ident["source_commit"], src["commit"])
    check(src["tree"] == ident["source_tree"],
          "compute_source.tree(ident)", ident["source_tree"], src["tree"])
    check(src["bundle_sha256"] == ident["source_bundle_sha256"],
          "compute_source.bundle_sha256(ident)",
          ident["source_bundle_sha256"], src["bundle_sha256"])
    check(campaign["sif"]["sha256"] == ident["sif_sha256"],
          "sif.sha256", ident["sif_sha256"], campaign["sif"]["sha256"])
    check(campaign["sif"]["oci_digest"] == ident["sif_oci_digest"],
          "sif.oci_digest", ident["sif_oci_digest"],
          campaign["sif"]["oci_digest"])

    for cfg_path in CONFIG_PATHS:
        blob = git(repo, "show", f"{src['commit']}:{cfg_path}")
        actual = sha256_bytes(blob)
        expected = campaign["configs"].get(cfg_path)
        check(actual == expected, f"configs.{cfg_path}", actual, expected)
    check(sorted(campaign["configs"]) == sorted(CONFIG_PATHS),
          "configs", sorted(CONFIG_PATHS), sorted(campaign["configs"]))

    cells = manifest["cells"]
    check(len(cells) == 40, "manifest.cells.count", 40, len(cells))
    for cell in cells:
        recomputed = canonical_sha256(cell["dataset_fingerprint"]["files"])
        check(recomputed == cell["dataset_fingerprint_sha256"],
              f"fingerprint cell-{cell['array_index']:02d}",
              recomputed, cell["dataset_fingerprint_sha256"])

    covered = []
    for stage in campaign["stages"]:
        covered.extend(expand_array(stage["array"]))
        cap = 2 if stage["label"] == "s1" else 6
        check(stage["limit"] <= cap, f"stages.{stage['label']}.limit",
              f"<= {cap}", stage["limit"])
    check(sorted(covered) == list(range(40)), "stages.coverage",
          "0..39 disjoint", covered)


if __name__ == "__main__":
    sys.exit(main())
