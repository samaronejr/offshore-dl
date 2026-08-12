"""TiRex RF with nested CV: holdout test + inner 5-fold CV.

Uses pre-extracted embeddings from results/tirex/3w_embeddings.dat
(memmap, 208K × 6144 float32). Runs entirely on CPU — no GPU needed.

Protocol:
  1. Load cached embeddings + labels + groups
  2. Stratified group holdout: 80% train pool, 20% test
  3. Inner 5-fold SGKF within train pool (variance estimates)
  4. Retrain RF on full train pool
  5. Evaluate on held-out test set
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from numpy.typing import NDArray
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
from offshore_dl.training.hpo_random_forest_schema import RandomForestKwargs
from offshore_dl.evaluation.three_w_prediction_contract import CLASS_LABELS
from offshore_dl.evaluation.cv import HoldoutSplitter, StratifiedGroupKFoldSKLearn
from offshore_dl.evaluation.scalar_metric import JsonObject, parse_metric_json_object

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
EMBED_PATH = RESULTS_DIR / "tirex" / "3w_embeddings.dat"
LABELS_PATH = RESULTS_DIR / "tirex" / "3w_labels.npy"
GROUPS_PATH = RESULTS_DIR / "tirex" / "3w_groups.npy"

EMB_DIM = 6144
N_ESTIMATORS = 500
RF_KWARGS: RandomForestKwargs = {
    "n_estimators": N_ESTIMATORS,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": 42,
}


def _compute_metrics(
    training_features: NDArray[np.generic],
    training_targets: NDArray[np.generic],
    evaluation_features: NDArray[np.generic],
    y_true: NDArray[np.int64],
    instance_ids: NDArray[np.str_],
) -> JsonObject:
    evaluation = fit_evaluate_random_forest_classification(
        RF_KWARGS,
        training_features,
        training_targets,
        evaluation_features,
        ClassificationObservations(
            targets=y_true,
            class_labels=CLASS_LABELS,
            instance_ids=instance_ids,
        ),
    )
    return parse_metric_json_object(
        json.dumps(evaluation.metrics, allow_nan=False)
    )


def load_tirex_cache(paths: TiRexCachePaths) -> TiRexClassificationCache:
    return load_tirex_classification_cache(paths, EMB_DIM)


def main() -> None:
    logger.info("Loading cached TiRex embeddings …")
    cache = load_tirex_cache(
        TiRexCachePaths(
            embeddings=EMBED_PATH,
            labels=LABELS_PATH,
            instance_ids=GROUPS_PATH,
        )
    )
    embeddings = cache.embeddings
    labels = cache.labels
    groups = cache.instance_ids
    n_samples = labels.size
    logger.info("  Embeddings: %s, Labels: %s, Groups: %d unique",
                embeddings.shape, labels.shape, len(np.unique(groups)))

    # ── Outer holdout: 80/20 stratified group split ──
    holdout = HoldoutSplitter(
        test_ratio=0.2,
        mode="stratified_group",
        labels=labels,
        groups=groups,
        seed=42,
    )
    train_pool, test_indices = holdout.split(n_samples)

    # ── Inner 5-fold CV within train pool ──
    pool_labels = labels[train_pool]
    pool_groups = groups[train_pool]
    inner_cv = StratifiedGroupKFoldSKLearn(
        n_folds=5, labels=pool_labels, groups=pool_groups, seed=42,
    )
    inner_splits = inner_cv.get_splits(len(train_pool))

    logger.info("═══ Nested CV: %d inner folds on %d train, %d test ═══",
                len(inner_splits), len(train_pool), len(test_indices))

    cv_fold_results: list[JsonObject] = []
    for fold_idx, (local_train, local_val) in enumerate(inner_splits):
        global_train = train_pool[local_train]
        global_val = train_pool[local_val]

        logger.info("── Inner fold %d/%d (train=%d, val=%d) ──",
                     fold_idx + 1, len(inner_splits),
                     len(global_train), len(global_val))

        t0 = time.time()
        metrics = _compute_metrics(
            embeddings[global_train],
            labels[global_train],
            embeddings[global_val],
            labels[global_val],
            groups[global_val],
        )
        cv_fold_results.append({"fold_idx": fold_idx, "metrics": metrics})
        logger.info(
            "  acc=%s  f1m=%s  auc=%s  (%.1fs)",
            format_metric(read_direct_metric(metrics, "accuracy"), precision=4),
            format_metric(read_direct_metric(metrics, "f1_macro"), precision=4),
            format_metric(read_direct_metric(metrics, "auc_pr"), precision=4),
            time.time() - t0,
        )

    cv_agg = aggregate_scalar_fold_metrics(cv_fold_results)

    logger.info("Inner CV aggregate: %s", cv_agg)

    # ── Retrain RF on full train pool ──
    logger.info("═══ Retraining RF on full train pool (%d samples) ═══", len(train_pool))
    t0 = time.time()
    test_metrics = _compute_metrics(
        embeddings[train_pool],
        labels[train_pool],
        embeddings[test_indices],
        labels[test_indices],
        groups[test_indices],
    )
    logger.info("  RF trained and evaluated in %.1fs", time.time() - t0)
    logger.info(
        "TEST: acc=%s  f1m=%s  auc=%s",
        format_metric(read_direct_metric(test_metrics, "accuracy"), precision=4),
        format_metric(read_direct_metric(test_metrics, "f1_macro"), precision=4),
        format_metric(read_direct_metric(test_metrics, "auc_pr"), precision=4),
    )

    # ── Save results ──
    results = parse_metric_json_object(
        json.dumps(
            {
                "test_metrics": test_metrics,
                "cv_aggregate": cv_agg,
                "cv_fold_results": cv_fold_results,
                "n_train": len(train_pool),
                "n_test": len(test_indices),
                "n_cv_folds": len(inner_splits),
                "embedding_dim": EMB_DIM,
                "n_estimators": N_ESTIMATORS,
            },
            allow_nan=False,
        )
    )

    out_path = RESULTS_DIR / "tirex_3w_nested.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _ = out_path.write_text(json.dumps(results, indent=2, allow_nan=False))
    logger.info("Results saved: %s", out_path)


if __name__ == "__main__":
    main()
