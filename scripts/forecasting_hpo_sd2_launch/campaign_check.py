"""Read-only, local pre-submission checks for fhpo-campaign-v1.

Exit codes: 3 malformed/unreadable input, 4 identity/hash mismatch, 5 stage
coverage/resources, 6 science/budget policy, 7 invocation contract, 8 binding.
The SIF is checked as a recorded identity only; no remote paths are opened.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
from typing import Any

SIF_SHA256 = "c6b936c6a3ec5b826f10118e370e85b353777ebf8c1fc0fe91824b931c14786b"
SUPERSEDED_PIN = "9ae24a4b086b6fe0c5d17795d6a1a00b28010f3a"
CONFIG_PATHS = (
    "configs/base.yaml", "configs/data/ganymede.yaml", "configs/data/volve.yaml",
    "configs/models/lstm.yaml", "configs/models/patchtst.yaml",
    "configs/models/deeponet.yaml", "configs/models/tcn.yaml",
)
REPO_ROOT = Path(__file__).resolve().parents[2]


class CheckError(ValueError):
    def __init__(self, code: int, field: str, detail: str) -> None:
        super().__init__(f"{field}: {detail}")
        self.code: int = code


def require(condition: bool, code: int, field: str, detail: str) -> None:
    if not condition:
        raise CheckError(code, field, detail)


def equal(actual: Any, expected: Any, field: str, code: int = 4) -> None:
    require(actual == expected, code, field,
            f"expected {expected!r}, got {actual!r}")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def git(*args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args], capture_output=True, check=False,
    )
    require(result.returncode == 0, 4, "compute_source.git",
            result.stderr.decode(errors="replace").strip())
    return result.stdout


def expand_array(spec: str) -> list[int]:
    require(isinstance(spec, str) and bool(re.fullmatch(
        r"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*", spec
    )), 5, "stages.array", f"invalid array {spec!r}; limit must be separate")
    result: list[int] = []
    for part in spec.split(","):
        ends = [int(value) for value in part.split("-")]
        low, high = ends[0], ends[-1]
        require(low <= high, 5, "stages.array", f"reversed range {part}")
        require(len(result) + high - low + 1 <= 30, 5,
                "stages.element_count", "must be <= 30 (MaxSubmitPU)")
        result.extend(range(low, high + 1))
    return result


def check_array_override(campaign: dict[str, Any], stage_label: str | None,
                         spec: str) -> None:
    stages = {stage["label"]: stage for stage in campaign["stages"]}
    require(stage_label in stages, 5, "array", "a valid stage is required")
    indices = expand_array(spec)
    require(len(indices) == len(set(indices)), 5, "array", "duplicate indices")
    allowed = expand_array(stages[stage_label]["array"])
    require(set(indices) <= set(allowed), 5, "array",
            f"must be a subset of stage {stage_label}: {stages[stage_label]['array']}")


def check_cover(indices: list[int], field: str) -> None:
    counts = Counter(indices)
    missing = sorted(set(range(8)) - counts.keys())
    repeated = sorted(index for index, count in counts.items() if count > 1)
    extra = sorted(counts.keys() - set(range(8)))
    require(not (missing or repeated or extra), 5, field,
            f"missing indices {missing}; duplicate indices {repeated}; "
            f"out-of-range indices {extra}")


def check_walltime(walltime: Any, field: str) -> None:
    require(isinstance(walltime, str), 5, field, "expected HH:MM:SS")
    match = re.fullmatch(r"([0-9]+):([0-5][0-9]):([0-5][0-9])", walltime)
    require(match is not None, 5, field, "expected HH:MM:SS")
    if match is not None:
        hours, minutes, seconds = map(int, match.groups())
        require(0 < hours * 3600 + minutes * 60 + seconds <= 86400,
                5, field, "must be positive and <= 24:00:00")


def check_stages(campaign: dict[str, Any]) -> None:
    stages = campaign["stages"]
    equal(sorted(stage["label"] for stage in stages),
          ["s0", "s1"], "stages.labels", 5)
    by_label = {stage["label"]: stage for stage in stages}
    for stage in stages:
        field = f"stages.{stage['label']}"
        if "time" in stage:
            check_walltime(stage["time"], field + ".time")
        limit = stage["limit"]
        require(type(limit) is int and 1 <= limit <= 8, 5,
                field + ".limit", "must be an integer in 1..8 (QoS GPU cap)")
        expand_array(stage["array"])
    # Volve-only scope (campaign.json scope block): s0 pre-flights the three
    # completable cells and s1 runs science on cells 0-3. Cell 0 stays in s1
    # so its NO_TRIAL_FITS refusal is a documented receipt; cells 4-7 are
    # excluded (D8) and must never appear in a stage array. The literal arrays
    # are pinned so a coverage drift fails here, not at the submitter.
    equal(by_label["s0"]["array"], "1-3", "stages.s0.coverage", 5)
    equal(by_label["s1"]["array"], "0-3", "stages.science.coverage", 5)
    check_walltime(campaign["slurm"]["time"], "slurm.time")
    scope = campaign.get("scope")
    require(isinstance(scope, dict), 5, "scope", "scope block required")
    equal(scope.get("preflight_cells"), [1, 2, 3], "scope.preflight_cells", 5)
    equal(scope.get("science_stage_cells"), [0, 1, 2, 3],
          "scope.science_stage_cells", 5)
    for key, expected in (("excluded_cells", ["4", "5", "6", "7"]),
                          ("expected_refusals", ["0"])):
        block = scope.get(key)
        require(isinstance(block, dict), 5, f"scope.{key}", "expected object")
        equal(sorted(block), expected, f"scope.{key}", 5)
        for index, entry in block.items():
            require(isinstance(entry, dict)
                    and isinstance(entry.get("reason"), str)
                    and bool(entry["reason"].strip()), 5,
                    f"scope.{key}.{index}", "a non-empty reason is required")


def check_command(command: str, cell: dict[str, Any], campaign_id: str,
                  remaining_trials: int = 30) -> None:
    """Match one of the six literal argv rows; never execute the command.

    remaining_trials defaults to the untouched campaign's 30 attempts. Runtime
    callers can supply target - n_trials_total for resumed science invocations.
    """
    field = f"manifest.cell-{cell['array_index']:02d}.compute_command"
    argv = shlex.split(command)
    require(not any(arg.split("=", 1)[0] == "--force" for arg in argv),
            7, field, "forbidden destructive argument")
    prefix = [
        "scripts/run_optuna_hpo.py", "--dataset", cell["dataset"],
        "--models", cell["model"], "--horizon", "h7",
        "--preprocessing-profile", "A1_missing_robust",
        "--evaluation-track", "all_period", "--device", "cuda",
        "--campaign-id", campaign_id, "--no-summary", "--no-convergence-stop",
    ]
    require(argv[:len(prefix)] == prefix, 7, field,
            "common argv prefix does not match the literal contract")
    tail = argv[len(prefix):]
    require(len(tail) in (9, 10), 7, field, "extra or missing arguments")
    require(tail[0] == "--storage-dir" and tail[2] == "--output-dir"
            and tail[4] == "--n-trials" and tail[6:8] == ["--trial-folds", "3"],
            7, field, "suffix does not match the literal contract")
    require(bool(re.fullmatch(r"0|[1-9][0-9]*", tail[5])), 7, field,
            "n-trials must be a nonnegative integer")
    trials = int(tail[5])
    science_paths = ["--storage-dir", "${ROOT}/optuna", "--output-dir", "${RESULT_ROOT}"]
    preflight_paths = ["--storage-dir", "${ROOT}/preflight/optuna", "--output-dir",
                       f"${{ROOT}}/preflight/cell-{cell['array_index']:02d}"]
    mode = tail[8:]
    science_valid = tail[:4] == science_paths and (
        (1 <= trials <= remaining_trials and mode in (
            ["--no-final-eval"], ["--resume", "--no-final-eval"]))
        or (trials == 0 and mode == ["--resume", "--final-eval"])
    )
    preflight_valid = tail[:4] == preflight_paths and (
        (trials == 2 and mode == ["--final-eval"])
        or (trials == 1 and mode == ["--resume", "--no-final-eval"])
        or (trials == 0 and mode == ["--resume", "--final-eval"])
    )
    require(science_valid or preflight_valid, 7, field,
            "no permitted argv row matches (namespace, chunk trials, or final-eval)")


def check_shell_scripts(launcher_dir: Path) -> None:
    """Inspect executable shell invocation lines, not policy text or comments."""
    for path in sorted(launcher_dir.glob("*.sh")):
        text = path.read_text(encoding="utf-8").replace("\\\n", " ")
        for line_number, line in enumerate(text.splitlines(), 1):
            if "run_optuna_hpo.py" not in line:
                continue
            tokens = shlex.split(line, comments=True)
            if any("run_optuna_hpo.py" in token for token in tokens):
                require(not any(token.split("=", 1)[0] == "--force" for token in tokens),
                        7, f"{path.name}:{line_number}", "forbidden destructive argument")


def run(campaign: dict[str, Any], *, allow_unbound_campaign: bool = False,
        launcher_dir: Path | None = None, stage: str | None = None,
        array: str | None = None) -> None:
    equal(campaign["schema"], "fhpo-campaign-v1", "schema", 3)
    campaign_id = campaign["campaign"]
    if campaign_id is None:
        require(allow_unbound_campaign, 8, "campaign", "unbound campaign id")
        campaign_id = "<campaign-id>"
    else:
        require(isinstance(campaign_id, str) and bool(re.fullmatch(
            r"fhpo-[0-9]{8}T[0-9]{6}Z", campaign_id)), 8, "campaign", "invalid campaign id")
    batch = campaign.get("batch")
    root_name = (campaign_id.replace("fhpo-", "fhpo-qualify-", 1)
                 if isinstance(batch, dict) and batch.get("qualification") is True else campaign_id)
    equal(campaign["remote"]["root"],
          f"/scratch/hubdigital_coppe/samarone.lima/{root_name}", "remote.root", 8)
    source = campaign["compute_source"]
    pin = source["commit"]
    require(isinstance(pin, str) and bool(re.fullmatch(r"[0-9a-f]{40}", pin))
            and pin != SUPERSEDED_PIN, 4, "compute_source.commit",
            "must be a full repaired pin, not the superseded pin")
    equal(campaign["sif"]["sha256"], SIF_SHA256, "sif.sha256")
    equal(campaign["budget"]["gate_hours"], 170, "budget.gate_hours", 6)
    reserve = campaign["budget"]["retry_reserve_hours"]
    require(type(reserve) in (int, float) and math.isfinite(reserve) and reserve > 0,
            6, "budget.retry_reserve_hours", "must be finite and positive")
    target = 30
    if batch is not None:
        require(isinstance(batch, dict) and batch.get("schema") == "fhpo-batch-v1"
                and batch.get("fresh_studies") is True, 6, "batch", "invalid new-campaign contract")
        target = batch.get("n_trials_target")
        require(type(target) is int and target > 0, 6, "batch.n_trials_target", "positive target required")
        cap = batch.get("max_gpus_per_job", 3)
        require(type(cap) is int and 1 <= cap <= 3, 6, "batch.max_gpus_per_job", "must be 1, 2 or 3")
    for key, expected in {"n_trials": target, "seed": 42, "trial_folds": 3,
                          "claim_grade": True, "promotion_allowed": False,
                          "screening_only": False, "forbidden_flags": ["--force"]}.items():
        actual = campaign["science"][key]
        require(type(actual) is type(expected) and actual == expected,
                6, f"science.{key}", f"expected {expected!r}, got {actual!r}")
    # preflight.n_trials is the single source of truth for the pre-flight
    # target (D7); the argv contract's 2+1+0 row split pins it to 3.
    preflight = campaign.get("preflight")
    actual = preflight.get("n_trials") if isinstance(preflight, dict) else None
    require(type(actual) is int and actual == 3,
            6, "preflight.n_trials", f"expected 3, got {actual!r}")
    check_stages(campaign)
    if array is not None:
        check_array_override(campaign, stage, array)
    equal(sha256_file(REPO_ROOT / source["bundle_local_path"]), source["bundle_sha256"],
          "compute_source.bundle_sha256")
    equal(git("rev-parse", pin + "^{tree}").decode().strip(), source["tree"],
          "compute_source.tree")
    equal(sorted(campaign["configs"]), sorted(CONFIG_PATHS), "configs.paths")
    for path in CONFIG_PATHS:
        actual = hashlib.sha256(git("show", f"{pin}:{path}")).hexdigest()
        equal(actual, campaign["configs"][path], f"configs.{path}")
    manifest_path = REPO_ROOT / campaign["manifest"]["local_path"]
    equal(sha256_file(manifest_path), campaign["manifest"]["sha256"], "manifest.sha256")
    manifest = read_json(manifest_path)
    data = campaign["data"]
    by_dataset: dict[str, list[dict[str, Any]]] = {"ganymede": [], "volve": []}
    seen: set[str] = set()
    for entry in data["files"]:
        path = PurePosixPath(entry["path"])
        parts = list(path.parts)
        require(parts[:2] == ["data", "processed"] and ".." not in parts
                and len(parts) >= 4 and parts[2] in by_dataset,
                4, "data.files.path", f"invalid data path {str(path)!r}")
        require(str(path) not in seen, 4, "data.files.path", f"duplicate {path}")
        seen.add(str(path))
        equal(sha256_file((REPO_ROOT / data["local_root"]).joinpath(*parts[2:])),
              entry["sha256"], f"data.files.{path}")
        by_dataset[parts[2]].append(entry)
    equal(sorted(data["fingerprints"]), sorted(by_dataset), "data.fingerprints.datasets")
    for dataset, files in by_dataset.items():
        require(bool(files), 4, f"data.files.{dataset}", "empty dataset")
        equal(canonical_sha256(files), data["fingerprints"][dataset],
              f"data.fingerprints.{dataset}")
    cells = manifest["cells"]
    equal(sorted(cell["array_index"] for cell in cells), list(range(8)),
          "manifest.cells.indices")
    models = ("lstm", "deeponet", "tcn", "patchtst")
    for cell in cells:
        index = cell["array_index"]
        dataset = "volve" if index < 4 else "ganymede"
        scenario = "S4" if index < 4 else "S1"
        for key, expected in {"dataset": dataset, "model": models[index % 4],
                              "scenario": scenario, "horizon": "h7",
                              "preprocessing_profile": "A1_missing_robust",
                              "evaluation_track": "all_period"}.items():
            equal(cell[key], expected, f"manifest.cell-{index:02d}.{key}", 6)
        fingerprint = cell["dataset_fingerprint"]
        equal(fingerprint["files"], by_dataset[dataset],
              f"manifest.cell-{index:02d}.dataset_files")
        equal(fingerprint["sha256"], data["fingerprints"][dataset],
              f"manifest.cell-{index:02d}.dataset_fingerprint.sha256")
        equal(cell["dataset_fingerprint_sha256"], canonical_sha256(fingerprint["files"]),
              f"manifest.cell-{index:02d}.dataset_fingerprint_sha256")
        # The manifest's stage field is the cell runner's second gate: science
        # cells point at s1, excluded cells carry "excluded" and can never
        # match a submitted stage (CELL_STAGE_MISMATCH).
        equal(cell.get("stage"), "s1" if index < 4 else "excluded",
              f"manifest.cell-{index:02d}.stage", 6)
        check_command(cell["compute_command"], cell, campaign_id)
    scope = campaign["scope"]
    by_index = {cell["array_index"]: cell for cell in cells}
    for key, indices in (("excluded_cells", range(4, 8)),
                         ("expected_refusals", range(0, 1))):
        for index in indices:
            equal(scope[key][str(index)]["cell_id"], by_index[index]["cell_id"],
                  f"scope.{key}.{index}.cell_id", 6)
    check_shell_scripts(launcher_dir if launcher_dir is not None else Path(__file__).parent)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--campaign", type=Path, required=True)
    _ = parser.add_argument("--allow-unbound-campaign", action="store_true")
    _ = parser.add_argument("--stage", choices=("s0", "s1", "s2", "s3"),
                            help="stage whose array bounds a submission override")
    _ = parser.add_argument("--array", help="submission-only subset (e.g. 0,4 or 0-4)")
    args = parser.parse_args(argv)
    if args.array is not None and args.stage is None:
        parser.error("--array requires --stage")
    try:
        run(read_json(args.campaign), allow_unbound_campaign=args.allow_unbound_campaign,
            stage=args.stage, array=args.array)
    except CheckError as exc:
        print(f"CAMPAIGN_CHECK=failed code={exc.code} {exc}", file=sys.stderr)
        return exc.code
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"CAMPAIGN_CHECK=failed code=3 invalid input: {exc}", file=sys.stderr)
        return 3
    print("CAMPAIGN_CHECK=passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
