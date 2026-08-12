"""Run TiRex 5-fold RF classification from pre-extracted embeddings.

Reads embeddings from results/tirex/3w_embeddings.dat (memmap),
trains RF per fold on host (no Docker/GPU needed).

Usage:
    PYTHONPATH=src python scripts/run_tirex_rf_folds.py
"""
from __future__ import annotations

import gc
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.evaluation.aggregation import (
    aggregate_scalar_fold_metrics,
    format_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.classification_evaluation import (
    ClassificationObservations,
    TiRexCachePaths,
    TiRexClassificationCache,
    load_tirex_classification_cache,
)
from offshore_dl.models.tirex_classifier import (
    fit_evaluate_random_forest_classification,
)
from offshore_dl.evaluation.three_w_prediction_contract import CLASS_LABELS
from offshore_dl.evaluation.scalar_metric import JsonObject, parse_metric_json_object

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

EMB_DIM = 6144  # TiRex: 12 layers × 512 hidden


def load_tirex_cache(paths: TiRexCachePaths) -> TiRexClassificationCache:
    return load_tirex_classification_cache(paths, EMB_DIM)


def main() -> None:
    from offshore_dl.evaluation.cv import StratifiedGroupKFoldSKLearn

    out_dir = Path("results/tirex")

    # Load from memmap — stays on disk, doesn't consume RAM until accessed
    emb_path = out_dir / "3w_embeddings.dat"
    cache = load_tirex_cache(
        TiRexCachePaths(
            embeddings=emb_path,
            labels=out_dir / "3w_labels.npy",
            instance_ids=out_dir / "3w_groups.npy",
        )
    )
    embeddings = cache.embeddings
    labels = cache.labels
    groups = cache.instance_ids
    n = len(labels)
    logger.info("Loaded labels (%d) and groups (%d unique)", n, len(np.unique(groups)))

    logger.info("Embeddings memmap: %s", embeddings.shape)

    cv = StratifiedGroupKFoldSKLearn(n_folds=5, labels=labels, groups=groups, seed=42)
    splits = cv.get_splits(n)
    fold_results: list[JsonObject] = []
    t0 = time.time()

    for fi, (tr, va) in enumerate(splits):
        logger.info("RF fold %d/5 (train=%d, val=%d)", fi, len(tr), len(va))

        # Copy only what RF needs into contiguous arrays
        X_train = np.array(embeddings[tr])
        y_train = labels[tr]
        X_val = np.array(embeddings[va])
        y_val = labels[va]

        evaluation = fit_evaluate_random_forest_classification(
            {
                "n_estimators": 500,
                "max_depth": None,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "class_weight": "balanced",
                "n_jobs": -1,
                "random_state": 42,
            },
            X_train,
            y_train,
            X_val,
            ClassificationObservations(
                targets=y_val,
                class_labels=CLASS_LABELS,
                instance_ids=groups[va],
            ),
        )
        fold_metrics = parse_metric_json_object(
            json.dumps(evaluation.metrics, allow_nan=False)
        )
        fold_results.append({
            "fold_idx": fi,
            "metrics": fold_metrics,
        })
        logger.info(
            "  acc=%s f1m=%s auc=%s",
            format_metric(read_direct_metric(fold_metrics, "accuracy"), precision=4),
            format_metric(read_direct_metric(fold_metrics, "f1_macro"), precision=4),
            format_metric(read_direct_metric(fold_metrics, "auc_pr"), precision=4),
        )

        # Free memory
        del X_train, X_val, evaluation
        gc.collect()

    elapsed = time.time() - t0

    agg = aggregate_scalar_fold_metrics(fold_results)

    result = parse_metric_json_object(
        json.dumps(
            {
                "fold_results": fold_results,
                "aggregate": agg,
                "n_folds": 5,
                "embedding_dim": EMB_DIM,
                "n_estimators": 500,
            },
            allow_nan=False,
        )
    )

    # Handle Docker root-owned directories
    out_path = Path("results") / "tirex_3w_5fold.json"
    _ = out_path.write_text(json.dumps(result, indent=2, allow_nan=False))
    logger.info("DONE → %s (%.1fs)", out_path, elapsed)
    logger.info("Aggregate: %s", agg)


if __name__ == "__main__":
    main()
