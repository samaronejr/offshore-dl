"""Real producer/validator QA; every temporary root gets a cleanup receipt."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def producer(root: Path, segment: str, pause: bool = False) -> dict[str, object]:
    command = [PYTHON, "-m", "tests.stage1_segment_provenance_qa", "--produce", "--root", str(root),
               "--segment-id", segment]
    if pause:
        command.append("--signal-barrier")
    process = subprocess.Popen(command, cwd=REPO, env={**os.environ, "MLFLOW_ALLOW_FILE_STORE": "true"},
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines: list[str] = []
    def consume() -> int:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line)
            if pause and line.strip() == "STAGE1_SEGMENT_FOLD_START":
                process.send_signal(signal.SIGUSR1)
        return process.wait(timeout=10)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(consume)
            try:
                code = future.result(timeout=180)
            except BaseException:
                process.kill()
                process.wait(timeout=10)
                raise
    finally:
        assert process.stdout is not None
        process.stdout.close()
    return {"command": command, "returncode": code, "stdout": "".join(lines)}


def orphan_generations(root: Path) -> dict[str, object]:
    """Crash the real checkpoint writer at both pre-commit orphan boundaries."""
    from dataclasses import replace
    from unittest.mock import patch

    from offshore_dl.training import stage1_checkpoints as store
    latest_bytes = (root / "LATEST").read_bytes()
    latest = json.loads(latest_bytes)
    path = root / "checkpoints" / f"{latest['sequence']:06d}"
    identity = store.CheckpointIdentity.from_json(json.loads((path / "manifest.json").read_text())["identity"])
    loaded = store.read_latest(root, identity)
    assert loaded is not None
    for offset, boundary in ((1, "temp_dir_fsynced"), (2, "rename_done")):
        def crash(name: str, *, boundary: str = boundary) -> None:
            if name == boundary:
                raise RuntimeError("injected checkpoint crash")
        with patch.object(store, "_after_step", crash):
            try:
                store.write_checkpoint(root, replace(loaded.cursor, sequence=latest["sequence"] + offset),
                                       identity, path / "study.db", (path / "sampler.pkl").read_bytes(),
                                       (path / "rng.pkl").read_bytes())
            except RuntimeError as error:
                assert str(error) == "injected checkpoint crash"
            else:
                raise AssertionError("checkpoint fault did not fire")
    assert (root / "LATEST").read_bytes() == latest_bytes
    return {str(p): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for directory in (root / "checkpoints" / f"{latest['sequence'] + 1:06d}.tmp",
                              root / "checkpoints" / f"{latest['sequence'] + 2:06d}")
            for p in directory.rglob("*") if p.is_file()}


def exercise(root: Path) -> dict[str, object]:
    report: dict[str, object] = {"root": str(root)}
    try:
        pause = producer(root, "first", True)
        complete = producer(root, "last")
        report["producer"] = [pause, complete]
        assert pause["returncode"] == complete["returncode"] == 0, report
        result = root / "results/3w/stage1-cpu-fixture/tiny.json"
        original = result.read_bytes()
        payload = json.loads(original)
        block = payload["effective_execution"]["segmentation"]
        assert block["segments"][-1]["end_utc"] is None
        assert block["segments"][-1]["elapsed_seconds"] is None
        assert block["segments"][0]["end_utc"] is not None
        report["publication_lineage"] = block
        # A real third invocation sees PUBLISHED and must preserve every existing
        # checkpoint and result file by both hash and mtime.
        paths = [p for folder in (root / "checkpoints", root / "results") for p in folder.rglob("*") if p.is_file()]
        before = {str(p): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) for p in paths}
        replay = producer(root, "replay")
        assert replay["returncode"] == 0, replay
        assert before == {str(p): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) for p in paths}
        report["idempotent_replay"] = {"invocation": replay, "files_unchanged": len(paths)}
        command = [PYTHON, "scripts/validate_hpo_3w_results.py", "--campaign-id", "stage1-cpu-fixture",
                   "--output-dir", str(root / "results"), "--models", "tiny", "--require-segmented", "--campaign-root", str(root)]
        invocations: list[dict[str, object]] = []
        for case, token in (("good", None), ("missing_block", "segmentation_missing"),
                            ("non_monotonic_checkpoint", "segmentation_checkpoint_sequence"), ("altered_manifest", "segmentation_manifest_sha"),
                            ("missing_receipt", "segmentation_receipt_missing"), ("paused_receipt", "segmentation_receipt_disposition"),
                            ("state_paused", "segmentation_state"), ("29_trials", "segmentation_terminal_trials")):
            changed = copy.deepcopy(payload)
            restore: dict[Path, bytes] = {}
            try:
                if case == "missing_block":
                    del changed["effective_execution"]["segmentation"]
                elif case == "non_monotonic_checkpoint":
                    changed["effective_execution"]["segmentation"]["checkpoints"][1]["sequence"] = 0
                elif case == "altered_manifest":
                    path = root / "checkpoints/000000/manifest.json"
                    restore[path] = path.read_bytes()
                    path.write_bytes(restore[path] + b"\n")
                elif case in ("missing_receipt", "paused_receipt"):
                    path = next((root / "receipts").glob("segment-*-last.json"))
                    restore[path] = path.read_bytes()
                    if case == "missing_receipt":
                        path.unlink()
                    else:
                        receipt = json.loads(restore[path])
                        receipt["disposition"] = "PAUSED"
                        path.write_text(json.dumps(receipt))
                elif case == "state_paused":
                    path = root / "STATE.json"
                    restore[path] = path.read_bytes()
                    state = json.loads(restore[path])
                    state["status"] = "PAUSED"
                    path.write_text(json.dumps(state))
                elif case == "29_trials":
                    changed["hpo"]["n_trials"] = 29
                    changed["hpo"]["trials"].pop()
                if changed != payload:
                    result.write_text(json.dumps(changed, indent=2))
                run = subprocess.run(command, check=False, cwd=REPO, capture_output=True, text=True, timeout=60)
                invocations.append({"case": case, "command": command, "returncode": run.returncode,
                                    "stdout": run.stdout, "stderr": run.stderr, "expected_token": token})
                if token is None:
                    assert run.returncode == 0, invocations[-1]
                else:
                    assert run.returncode != 0 and token in run.stdout, invocations[-1]
            finally:
                result.write_bytes(original)
                for path, content in restore.items():
                    path.write_bytes(content)
        gap_root = root / "orphan-gap-campaign"
        try:
            gap_pause = producer(gap_root, "first", True)
            assert gap_pause["returncode"] == 0, gap_pause
            orphans = orphan_generations(gap_root)
            gap_complete = producer(gap_root, "last")
            assert gap_complete["returncode"] == 0, gap_complete
            assert orphans == {name: (hashlib.sha256(Path(name).read_bytes()).hexdigest(), Path(name).stat().st_mtime_ns)
                               for name in orphans}
            gap_payload = json.loads((gap_root / "results/3w/stage1-cpu-fixture/tiny.json").read_text())
            sequences = [row["sequence"] for row in gap_payload["effective_execution"]["segmentation"]["checkpoints"]]
            assert sequences[:3] == [0, 1, 4], sequences
            gap_command = [value.replace(str(root), str(gap_root)) for value in command]
            run = subprocess.run(gap_command, check=False, cwd=REPO, capture_output=True, text=True, timeout=60)
            invocations.append({"case": "orphan_gap", "command": gap_command, "returncode": run.returncode,
                                "stdout": run.stdout, "stderr": run.stderr})
            assert run.returncode == 0, invocations[-1]
            report["orphan_gap"] = {"producer": [gap_pause, gap_complete], "sequences": sequences,
                                    "orphan_files_unchanged": len(orphans)}
        finally:
            if gap_root.exists():
                shutil.rmtree(gap_root)
            report["gap_cleanup"] = {"root": str(gap_root), "removed": not gap_root.exists()}
        report["validator_invocations"] = invocations
        report["passed"] = True
    finally:
        shutil.rmtree(root)
        report["cleanup"] = {"root": str(root), "removed": not root.exists()}
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--produce", action="store_true")
    parser.add_argument("--segment-id", default="first")
    parser.add_argument("--signal-barrier", action="store_true")
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.produce:
        from tests.stage1_segment_cli_fixture import run
        args.campaign_root = args.root
        args.max_segments = 3
        args.segment_walltime_seconds = 3600
        args.checkpoint_boundary = "fold"
        from unittest.mock import patch

        from scripts import run_optuna_hpo as cli
        original_path = cli._result_path
        # Name the tiny-model fixture output at the producer's path boundary;
        # never rewrite or inject content into a published result.
        def fixture_path(*values, **kwargs):
            return original_path(*values, **kwargs).with_name("tiny.json")
        with patch.object(cli, "_result_path", fixture_path):
            return run(args)
    report = exercise(args.root)
    if args.evidence is not None:
        args.evidence.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
