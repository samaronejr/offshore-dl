"""Fixed-config CPU batch boundary and atomic publication (host CLI is 3.9-safe).

No Stage-1 checkpoint can be resumed here: this lane has no Optuna study.
The scientific path delegates to the existing RF CV/refit/evaluation function.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import shlex
import sys
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path

# Also importable through scripts.lib from the production entry point.
from scripts.lib import stage2_grant as grant_lib

UTC = datetime.timezone(datetime.timedelta(0))


def atomic_json(path, value):
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode() + b"\n"
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def fail(code, detail):
    raise grant_lib.GrantError(code, detail)


def inputs():
    grant = grant_lib.load_grant(os.environ["STAGE2_GRANT"])
    variant = os.environ["VARIANT"]
    if variant not in grant["variants"]:
        fail("campaign_not_granted", variant)
    args = shlex.split(grant["sbatch_lines"][variant][0])
    exports = next(arg for arg in args if arg.startswith("--export="))
    expected = dict(pair.split("=", 1) for pair in exports.split(",")[1:])
    for key, value in expected.items():
        if os.environ.get(key) != value:
            fail("runtime_grant_mismatch", key)
    for key in ("PROJECT", "DATASET", "FEATURE_CACHE", "RESULTS_ROOT"):
        if not Path(os.environ[key]).is_dir():
            fail("runtime_path", key)
    for key in ("SIF", "STAGE2_GRANT"):
        if not Path(os.environ[key]).is_file():
            fail("runtime_path", key)
    print(grant_lib.VARIANT_DATA_CONFIG[variant])


def fresh():
    root = Path(os.environ["RESULTS_ROOT"])
    # Unlike Stage-1, there is no resume identity to reconstruct. Refuse all
    # retained partial/terminal science and batch attempts rather than adopt it.
    for name in ("LATEST", "checkpoints", "optuna", "result.json", "receipt.json",
                 "STATE.json", "FAILED.json", "batch-receipts"):
        if (root / name).exists() or (root / name).is_symlink():
            fail("fixed_root_not_fresh", name)
    print("STAGE2_FRESH_ROOT_GATE=passed")


def storage():
    grant = grant_lib.load_grant(os.environ["STAGE2_GRANT"])
    root = Path(os.environ["RESULTS_ROOT"])
    cap = grant["storage_cap_bytes_per_root"]
    used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    stat = os.statvfs(root)
    if used >= cap or stat.f_bavail * stat.f_frsize < cap - used:
        fail("storage_qualification", "byte cap or free-space reserve")
    # A durable RUNNING marker is also the single-shot restart latch. No
    # allocation can silently retry a process that died before publication.
    atomic_json(root / "STATE.json", {"status": "RUNNING"})
    print("STORAGE_QUALIFICATION=passed")


def preflight():
    from omegaconf import OmegaConf

    from offshore_dl.data.feature_cache import assert_cache_authorized

    grant = grant_lib.load_grant(os.environ["STAGE2_GRANT"])
    variant = os.environ["VARIANT"]
    feature = grant_lib.VARIANT_FEATURE_VARIANT[variant]
    for relative in ("configs/base.yaml", grant_lib.VARIANT_DATA_CONFIG[variant], grant_lib.MODEL_CONFIG):
        OmegaConf.load(relative)
    cfg = OmegaConf.merge(OmegaConf.load("configs/base.yaml"),
                          OmegaConf.load(grant_lib.VARIANT_DATA_CONFIG[variant]))
    dataset = Path(str(cfg.data.paths.processed))
    if not dataset.is_dir() or not any(dataset.iterdir()):
        fail("cwd_config", "empty or missing processed dataset bind")
    assert_cache_authorized(feature, os.environ["FEATURE_CACHE"], dict(grant), grant_key=variant)
    # Gate 8 imports the CPU evaluation boundary. Gate 9 exercises its actual
    # score guard: finite scores pass and NaN/Inf raise the typed CPU error.
    # Do not impose the deep-model CUDA numeric policy on RF input missingness.
    import numpy as np

    from offshore_dl.evaluation.classification_scores import (
        AucPrInputError,
        validated_score_matrix,
    )
    from offshore_dl.models.tirex_classifier import (
        fit_evaluate_random_forest_classification,
    )
    if not callable(fit_evaluate_random_forest_classification):
        fail("cpu_runtime", "missing RF evaluation boundary")
    validated_score_matrix(np.ones((2, 2)))
    for bad in (float("nan"), float("inf")):
        try:
            validated_score_matrix(np.full((2, 2), bad))
        except AucPrInputError:
            continue
        fail("numeric_preflight", "nonfinite score accepted")
    print("CPU_RUNTIME_GATE=passed\nNUMERIC_FAIL_CLOSED_PREFLIGHT_GATE=passed\n"
          "CWD_CONFIG_GATE=passed\nFEATURE_CACHE_AUTHORIZATION=passed")


def finish(code, started):
    root = Path(os.environ["RESULTS_ROOT"])
    receipts = root / "batch-receipts"
    receipts.mkdir(exist_ok=True)
    atomic_json(receipts / (os.environ["SLURM_JOB_ID"] + "-" + uuid.uuid4().hex + ".json"), {
        "schema": "offshore_dl.stage2_batch_receipt", "schema_version": 1,
        "job_id": os.environ["SLURM_JOB_ID"], "exit_code": code,
        "started_utc": started, "ended_utc": datetime.datetime.now(UTC).isoformat(),
    })
    # A zero shell exit never manufactures a publication receipt or COMPLETE.
    if code:
        atomic_json(root / "FAILED.json", {"exit_code": code})


def run_fixed(
    variant: str,
    root: str | Path,
    rf_runner: Callable[..., Mapping[str, object]],
) -> None:
    """Reuse the legacy scientific RF flow, with verified deterministic arrays."""
    import numpy as np
    import torch

    from offshore_dl.data.feature_cache import (
        assert_cache_authorized,
        compute_variant_arrays,
        load_cached,
    )
    from offshore_dl.evaluation.cv import HoldoutSplitter
    from offshore_dl.utils.serialization import make_serializable
    from scripts.validate_3w_stage2_results import (
        CV_CONTRACT,
        HOLDOUT_CONTRACT,
        validate_variant,
    )

    grant = grant_lib.load_grant(os.environ["STAGE2_GRANT"])
    if variant not in grant["variants"] or variant != os.environ["VARIANT"]:
        fail("campaign_not_granted", variant)
    root = Path(root)
    feature = grant_lib.VARIANT_FEATURE_VARIANT[variant]
    key = grant["feature_cache_keys"][variant]
    cache_root = os.environ["FEATURE_CACHE"]
    assert_cache_authorized(feature, cache_root, dict(grant), grant_key=variant)
    cache_events = []

    class CacheLog(logging.Handler):
        def emit(self, record):
            cache_events.append(record.getMessage())

    cache_logger = logging.getLogger("offshore_dl.data.feature_cache")
    handler = CacheLog()
    cache_logger.addHandler(handler)
    try:
        arrays = load_cached(feature, cache_root, expected_key=key)
    finally:
        cache_logger.removeHandler(handler)
    hit = arrays is not None
    if arrays is None:
        arrays = compute_variant_arrays(feature)
    cache = {"authorized_key": key, "consumed_key": key if hit else None,
             "outcome": "HIT" if hit else "MISS(integrity)", "events": cache_events}

    class ArrayDataset:
        # Only deterministic rows enter this adapter. No fitted preprocessing
        # is cached; the RF fold/refit consumer remains unchanged.
        n_vars = arrays.features.shape[2]
        window_size = arrays.features.shape[1]

        def __len__(self):
            return len(arrays.labels)

        def __getitem__(self, index):
            return (torch.from_numpy(arrays.features[index]), int(arrays.labels[index]),
                    dict(arrays.metadata[index]))

    labels = arrays.labels
    groups = np.asarray([row["instance_id"] for row in arrays.metadata], dtype=object)
    # Window variants have different cardinalities; each gets its own holdout.
    train, test = HoldoutSplitter(test_ratio=.2, mode="stratified_group",
                                  labels=labels, groups=groups, seed=42).split(len(labels))
    cpus = int(os.environ["SLURM_CPUS_PER_TASK"])
    raw_result = rf_runner(ArrayDataset(), labels, groups, train, test,
                          use_mlflow=False, n_jobs=cpus)
    result: dict[str, object] = {name: make_serializable(value) for name, value in raw_result.items()}
    result.update({
        "schema": "offshore_dl.stage2_fixed_result", "schema_version": 1,
        "variant": variant, "campaign_id": grant["campaign_ids"][variant],
        "feature_variant": feature, "data_config": grant_lib.VARIANT_DATA_CONFIG[variant],
        "model_config": grant_lib.MODEL_CONFIG, "source": grant["source"],
        "sif_sha256": grant["sif_sha256"], "dataset_fingerprint": grant["dataset_fingerprint"],
        "dataset_manifest_sha256": grant["dataset_manifest_sha256"],
        "config_sha256": {"base": grant["config_sha256"]["base"],
                          "data": grant["config_sha256"]["data"][variant],
                          "model": grant["config_sha256"]["model"][variant]},
        "feature_cache": cache, "holdout": HOLDOUT_CONTRACT, "cv": CV_CONTRACT,
        "resource_identity": {"partition": "lncc-cpu_amd", "cpus": cpus, "n_jobs": cpus},
    })
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode() + b"\n"
    used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if used + len(payload) + 65536 > grant["storage_cap_bytes_per_root"]:
        fail("storage_cap", "publication would exceed cap; preserve all evidence")
    atomic_json(root / "result.json", result)
    atomic_json(root / "receipt.json", {
        "schema": "offshore_dl.stage2_publication_receipt", "schema_version": 1,
        "variant": variant, "campaign_id": grant["campaign_ids"][variant],
        "published_utc": datetime.datetime.now(UTC).isoformat(),
        "cache": cache["outcome"], "feature_cache": cache,
        "artifacts": {"result.json": hashlib.sha256(payload).hexdigest()},
    })
    # Validate through the real consumer before marking this root COMPLETE.
    local_grant = grant.copy()
    local_grant["results_root"] = {**grant["results_root"], variant: str(root)}
    issues = validate_variant(local_grant, variant)
    if issues:
        fail("publication_validation", ";".join(issues))
    atomic_json(root / "STATE.json", {"status": "COMPLETE"})


def main():
    try:
        command = sys.argv[1]
        if command == "inputs":
            inputs()
        elif command == "fresh":
            fresh()
        elif command == "storage":
            storage()
        elif command == "preflight":
            preflight()
        elif command == "finish":
            finish(int(sys.argv[2]), sys.argv[3])
        else:
            fail("invalid_command", command)
        return 0
    except grant_lib.GrantError as error:
        print("REFUSED=" + str(error), file=sys.stderr)
        return 4
    except Exception as error:
        # Preserve every unexpected failure; cache authorization retains its
        # typed class name rather than being conflated with an integrity miss.
        logging.getLogger(__name__).debug("Stage-2 boundary refused", exc_info=True)
        print("REFUSED=" + type(error).__name__ + ": " + str(error), file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
