#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.analysis.fkmad_fixed_params_outputs import result_path, source_profile, write_summary
from offshore_dl.evaluation.cv import HoldoutSplitter, StratifiedGroupKFoldSKLearn
from offshore_dl.evaluation.scalar_metric import JsonObject, is_json_object
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.hpo_result_schema import ResultContractError, ValidationStatus
from offshore_dl.training.hpo_source_state import assess_current_hpo_source
from offshore_dl.utils.config import load_merged_config
from offshore_dl.utils.reproducibility import set_global_seed
from offshore_dl.utils.serialization import make_serializable

from run_optuna_hpo import (  # noqa: E402
    _apply_best_params_to_final_eval,
    _get_3w_models,
    _load_3w_feature_dataset_for_hpo,
    _split_metadata,
)
from validate_hpo_3w_results import validate_result  # noqa: E402


LOGGER = logging.getLogger(__name__)
DEFAULT_OUTPUT_DIR = Path("results/hpo")
DEFAULT_SEEDS = [41, 42, 73, 104, 137]


def load_source_result(path: str | Path) -> tuple[Path, JsonObject]:
    state = assess_current_hpo_source(Path(path), "3w")
    valid, reasons = validate_result(state.payload, required_best_params=("input_norm_mode",))
    if state.status is not ValidationStatus.COMPLETE or not valid or state.payload is None:
        details = list(state.reasons) or reasons
        raise ResultContractError("nonclaim_authoritative_source", "source_result", f"{state.path}: {details}")
    return state.path, state.payload


def _prepare_fixed_eval(
    *,
    source_result: dict[str, Any],
    device: str,
    split_seed: int,
) -> dict[str, Any]:
    models = _get_3w_models()
    entry = models["fkmad"]
    dataset = _load_3w_feature_dataset_for_hpo()
    labels = np.array([int(dataset[i][1]) for i in range(len(dataset))])
    groups = np.array(
        [dataset[i][2].get("instance_id", i) for i in range(len(dataset))]
    )
    holdout = HoldoutSplitter(
        test_ratio=0.2,
        mode="stratified_group",
        labels=labels,
        groups=groups,
        seed=split_seed,
    )
    train_pool, test_indices = holdout.split(len(dataset))
    pool_labels = labels[train_pool]
    pool_groups = groups[train_pool]

    cfg = load_merged_config(
        "configs/base.yaml", "configs/data/3w.yaml", entry["config"]
    )
    cfg.training.max_epochs = 50
    cfg.training.batch_size = 64
    cfg.device = device
    cfg.training.scheduler = "cosine"
    cfg.training.checkpoint_metric = "f1_macro"
    cfg.training.checkpoint_mode = "max"

    best_kwargs = _apply_best_params_to_final_eval(
        best_params=source_result["hpo"]["best_params"],
        base_kwargs=dict(entry["kwargs"]),
        cfg=cfg,
    )
    return {
        "entry": entry,
        "dataset": dataset,
        "pool_labels": pool_labels,
        "pool_groups": pool_groups,
        "train_pool": train_pool,
        "test_indices": test_indices,
        "cfg": cfg,
        "baseline_kwargs": entry["kwargs"],
        "best_kwargs": best_kwargs,
        "split_metadata": _split_metadata(
            n_train=len(train_pool),
            n_test=len(test_indices),
            n_cv_folds=5,
        ),
    }


def run_one_seed(
    *,
    prepared: dict[str, Any],
    source_result: dict[str, Any],
    source_result_label: str,
    campaign_id: str,
    seed: int,
    split_seed: int,
    output_dir: str | Path,
    use_mlflow: bool,
) -> dict[str, Any]:
    set_global_seed(seed)
    cv = StratifiedGroupKFoldSKLearn(
        n_folds=5,
        labels=prepared["pool_labels"],
        groups=prepared["pool_groups"],
        seed=split_seed,
    )
    runner = ExperimentRunner(
        model_class=prepared["entry"]["class"],
        dataset=prepared["dataset"],
        cv_strategy=cv,
        cfg=prepared["cfg"],
        model_kwargs=dict(prepared["best_kwargs"]),
        classification_preprocessing_profile=source_profile(source_result),
    )
    nested = runner.run_nested(
        train_pool=prepared["train_pool"],
        test_indices=prepared["test_indices"],
        experiment_name=f"fkmad-fixed-confirm-seed-{seed}",
        use_mlflow=use_mlflow,
    )
    result = {
        "hpo": {
            "best_params": source_result["hpo"]["best_params"],
            "best_value": source_result["hpo"].get("best_value"),
            "n_trials": source_result["hpo"].get("n_trials"),
        },
        "fixed_param_evaluation": {
            "mode": "fixed_params_confirmatory",
            "campaign_id": campaign_id,
            "source_result": source_result_label,
            "seed": int(seed),
            "split_seed": int(split_seed),
            "model": "fkmad",
            "dataset": "3w",
        },
        "selection_metric": "f1_macro",
        "checkpoint_metric": "f1_macro",
        "test_metrics": nested["test_metrics"],
        "cv_aggregate": nested["cv_aggregate"],
        "split_metadata": prepared["split_metadata"],
        "preprocessing_profile": source_result.get(
            "preprocessing_profile",
            "A0_current_baseline",
        ),
        "retrain_history": nested.get("retrain_history", {}),
        "baseline_kwargs": prepared["baseline_kwargs"],
        "best_kwargs": prepared["best_kwargs"],
    }
    path = result_path(output_dir, campaign_id, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            make_serializable(result), indent=2, sort_keys=True, allow_nan=False
        )
    )
    LOGGER.info("Wrote fixed-param seed result: %s", path)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-result", required=True)
    parser.add_argument(
        "--source-result-label",
        default=None,
        help="Stable provenance string to store in outputs when runtime path differs.",
    )
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Do not write campaign summary JSON; use this in SLURM seed arrays.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    args = parse_args(argv)
    source_path, source = load_source_result(Path(args.source_result))
    source_hpo = source.get("hpo")
    if not is_json_object(source_hpo):
        raise ResultContractError("missing_hpo", "hpo", "claim-grade source has no HPO object")
    source_label = args.source_result_label or str(source_path)
    planned = [
        result_path(args.output_dir, args.campaign_id, seed) for seed in args.seeds
    ]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "source_result": source_label,
                    "runtime_source_result": str(source_path),
                    "campaign_id": args.campaign_id,
                    "seeds": args.seeds,
                    "planned_outputs": [str(path) for path in planned],
                    "best_params": source_hpo["best_params"],
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return 0

    for path in planned:
        if path.exists() and not args.skip_existing and not args.force:
            raise FileExistsError(
                f"Refusing to overwrite existing result without --force: {path}"
            )

    prepared = _prepare_fixed_eval(
        source_result=source,
        device=args.device,
        split_seed=args.split_seed,
    )
    for seed, path in zip(args.seeds, planned, strict=True):
        if path.exists() and args.skip_existing and not args.force:
            LOGGER.info("Skipping existing seed result: %s", path)
            continue
        run_one_seed(
            prepared=prepared,
            source_result=source,
            source_result_label=source_label,
            campaign_id=args.campaign_id,
            seed=seed,
            split_seed=args.split_seed,
            output_dir=args.output_dir,
            use_mlflow=not args.no_mlflow,
        )
    if not args.no_summary:
        summary_path = write_summary(
            output_dir=args.output_dir,
            campaign_id=args.campaign_id,
            seeds=args.seeds,
            source_result_label=source_label,
        )
        LOGGER.info("Wrote summary: %s", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
