#!/usr/bin/env python3
"""Create inputs/bin for a NEW root; never clone trials, receipts, or gates.

Compute source must describe an authorized successor bundle containing the
sampler/batch changes. This command does not create a commit or submit a job.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from generate_manifest import generate_manifest, json_bytes
from hpo_batch import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=Path(__file__).with_name("campaign.json"))
    parser.add_argument("--compute-source", required=True, type=Path,
                        help="JSON object with authorized commit/tree/bundle_ref/bundle_sha256/bundle_local_path")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--n-trials-target", required=True, type=int)
    parser.add_argument("--max-gpus-per-job", required=True, type=int, choices=(1, 2, 3),
                        help="per-job GPU cap; lncc-h100_shared (QoS sh_h100) allows 2 per node")
    args = parser.parse_args()
    if args.n_trials_target < 1:
        parser.error("positive trial target required")
    if not re.fullmatch(r"fhpo-\d{8}T\d{6}Z", args.campaign_id):
        parser.error("campaign-id must be fhpo-<UTC>")
    root = args.root.resolve()
    expected = args.campaign_id.replace("fhpo-", "fhpo-qualify-", 1) if args.qualify else args.campaign_id
    if root.name != expected or root.exists():
        parser.error("root must be absent and named " + expected)
    campaign = json.loads(args.template.read_text())
    source = json.loads(args.compute_source.read_text())
    if campaign["campaign"] == args.campaign_id or campaign["compute_source"]["commit"] == source["commit"]:
        parser.error("new campaign and successor compute pin required")
    for field, size in (("commit", 40), ("tree", 40), ("bundle_sha256", 64)):
        if not re.fullmatch(f"[0-9a-f]{{{size}}}", source[field]):
            parser.error("invalid source " + field)
    campaign.update(campaign=args.campaign_id, compute_source=source,
                    batch={"schema": "fhpo-batch-v1", "fresh_studies": True,
                           "qualification": args.qualify, "n_trials_target": args.n_trials_target,
                           "max_gpus_per_job": args.max_gpus_per_job})
    campaign["science"]["n_trials"] = args.n_trials_target
    campaign["remote"]["root"] = str(root)
    # The stage limit controls array tasks, not GPUs within a batch. Every
    # batch is a singleton array; live admission enforces the eight-GPU cap.
    for stage in campaign["stages"]:
        stage["limit"] = 6
    # No modification of fixed search spaces or fold/epoch contracts.
    manifest = generate_manifest(campaign)
    root.mkdir(parents=True)
    (root / "manifest.json").write_bytes(json_bytes(manifest))
    campaign["manifest"] = {"local_path": str(root / "manifest.json"),
                            "sha256": sha256(root / "manifest.json")}
    (root / "campaign.json").write_bytes(json_bytes(campaign))
    bins = root / "bin"
    bins.mkdir()
    for source_path in Path(__file__).parent.iterdir():
        if source_path.suffix in {".py", ".sh"}:
            shutil.copy2(source_path, bins / source_path.name)
    print("PREPARED " + str(root))


if __name__ == "__main__":
    main()
