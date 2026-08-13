"""Statistical significance tests across models.

Produces Friedman test (multi-model ranking) + Nemenyi post-hoc
and pairwise Wilcoxon signed-rank tests on inner CV fold-level metrics.

Reads nested CV results from results/ directory.
Outputs reports/statistical_tests_nested.json.
"""

from __future__ import annotations

import json
import logging
import numbers
import sys
from pathlib import Path
from typing import Protocol, TypeAlias, runtime_checkable

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.utils.results import resolve_results_dir
from offshore_dl.evaluation.aggregation import MetricContainerInput, read_direct_metric
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    finite_json_float,
    is_json_object,
    parse_json_value,
)
from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_artifact_consumer import (
    load_forecasting_artifact_for_consumer,
)
from offshore_dl.utils.config import load_merged_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = resolve_results_dir(for_write=False)
REPORT_PATH = Path("reports") / "statistical_tests_nested.json"

# ── 3W classification models ──
CLS_MODELS = [
    "lstm",
    "deeponet",
    "patchtst",
    "convtran",
    "convtimenet",
    "mambasl",
    "fkmad",
    "random_forest",
    "wavelet_rf",
    "wavelet_deeponet",
    "physics_rf",
    "physics_deeponet",
]
CLS_METRICS = ["accuracy", "f1_macro", "auc_pr"]

# ── CDF anomaly models ──
CDF_TRAINED = ["lstm", "deeponet", "patchtst"]
CDF_FMS = ["chronos", "timesfm", "tirex"]
CDF_MODELS = CDF_TRAINED + CDF_FMS
CDF_METRICS = ["error_mean", "error_p50"]
CDF_FM_METRICS = ["forecast_error_mean", "forecast_error_p50"]

# ── Ganymede forecasting models (trained only for now) ──
FC_TRAINED = ["lstm", "deeponet", "patchtst", "tcn"]
FC_TREE = []
FC_FMS = ["chronos", "timesfm", "tirex"]
FC_METRICS = ["mae", "r2_prod"]
HORIZONS = [7, 14, 30, 90]

# ── SPE BERG forecasting models ──
SPE_BERG_TRAINED = ["lstm", "deeponet", "patchtst", "tcn"]
SPE_BERG_FMS = ["chronos", "timesfm", "tirex"]

# ── Volve forecasting models ──
VOLVE_TRAINED = ["lstm", "deeponet", "patchtst", "tcn"]
VOLVE_FMS = ["chronos", "timesfm", "tirex"]

# ── Inner Mongolia forecasting models ──
IM_TRAINED = ["lstm", "deeponet", "patchtst", "tcn"]
IM_FMS = ["chronos", "timesfm", "tirex"]

FoldResult: TypeAlias = JsonObject
FoldScores: TypeAlias = dict[int, float]
MetricFoldScores: TypeAlias = dict[str, FoldScores]
ModelScores: TypeAlias = dict[str, FoldScores]


@runtime_checkable
class _StatisticResult(Protocol):
    @property
    def statistic(self) -> numbers.Real: ...

    @property
    def pvalue(self) -> numbers.Real: ...


def _statistic_values(
    result: _StatisticResult,
) -> tuple[float | None, float | None]:
    return finite_json_float(result.statistic), finite_json_float(result.pvalue)

def read_fold_results(
    path: Path,
    dataset_name: str | None = None,
) -> list[FoldResult] | None:
    if dataset_name is not None:
        cfg = load_merged_config(
            "configs/base.yaml", f"configs/data/{dataset_name}.yaml"
        )
        try:
            raw, _identity = load_forecasting_artifact_for_consumer(cfg, path)
        except (FeatureSchemaContractError, ValueError, OSError) as exc:
            logger.warning("Skipping invalid forecasting result %s: %s", path, exc)
            return None
        if raw["status"] != "ok":
            return None
    else:
        with open(path) as f:
            value = parse_json_value(f.read())
        if not is_json_object(value):
            return None
        raw = value
    folds = raw.get("cv_fold_results")
    if not isinstance(folds, list) or not folds:
        return None
    parsed: list[FoldResult] = []
    for fold in folds:
        if not is_json_object(fold):
            return None
        parsed.append(fold)
    return parsed


def _friedman_dimensions(
    result: dict[str, MetricContainerInput],
) -> tuple[int, int] | None:
    n_models = result.get("n_models")
    n_folds = result.get("n_folds")
    if (
        isinstance(n_models, bool)
        or not isinstance(n_models, int)
        or isinstance(n_folds, bool)
        or not isinstance(n_folds, int)
    ):
        return None
    return n_models, n_folds


def fold_metric_values(folds: list[FoldResult], metric: str) -> FoldScores | None:
    values: FoldScores = {}
    for fold in folds:
        fold_idx = fold.get("fold_idx")
        if (
            isinstance(fold_idx, bool)
            or not isinstance(fold_idx, int)
            or fold_idx in values
        ):
            return None
        metrics_value = fold.get("metrics")
        metrics = metrics_value if is_json_object(metrics_value) else None
        parsed = read_direct_metric(metrics, metric)
        if parsed.value is None:
            return None
        values[fold_idx] = parsed.value
    return values


_fold_metric_values = fold_metric_values


def _usable_fold_metrics(
    folds: list[FoldResult], metrics: list[str]
) -> MetricFoldScores:
    usable: MetricFoldScores = {}
    for metric in metrics:
        values = fold_metric_values(folds, metric)
        if values is not None:
            usable[metric] = values
    return usable


def _load_3w_folds(model: str) -> MetricFoldScores | None:
    """Load inner CV fold metrics for a 3W model."""
    if model == "tirex":
        path = RESULTS_DIR / "tirex_3w_nested.json"
    else:
        path = RESULTS_DIR / model / "3w.json"

    if not path.exists():
        return None
    folds = read_fold_results(path)
    if folds is None:
        return None
    return _usable_fold_metrics(folds, CLS_METRICS)


def _load_ganymede_folds(model: str, horizon: int, mode: str = "multi_well") -> MetricFoldScores | None:
    """Load inner CV fold metrics for a Ganymede model."""
    path = RESULTS_DIR / model / f"ganymede_h{horizon}_{mode}.json"
    if not path.exists():
        return None
    folds = read_fold_results(path, "ganymede")
    if folds is None:
        return None
    return _usable_fold_metrics(folds, FC_METRICS)


def _score_error(
    scores: ModelScores,
) -> dict[str, MetricContainerInput] | None:
    populations = {model: sorted(values) for model, values in scores.items()}
    if len({tuple(indices) for indices in populations.values()}) > 1:
        return {
            "status": "unaligned_fold_populations",
            "fold_populations": populations,
        }
    for model, values in scores.items():
        for fold_idx, value in values.items():
            parsed = read_direct_metric({"score": value}, "score")
            if not parsed.available:
                return {
                    "status": "invalid_scores",
                    "model": model,
                    "fold_idx": fold_idx,
                    "reason": parsed.unavailable_reason,
                }
    return None


def friedman_test(
    scores: ModelScores,
) -> dict[str, MetricContainerInput]:
    """Run Friedman test on model scores (each value = list of fold scores).

    Requires ≥ 3 models and ≥ 3 folds.
    """
    models = sorted(scores.keys())
    n_models = len(models)
    if n_models < 3:
        return {"status": "insufficient_models", "n_models": n_models}

    if error := _score_error(scores):
        return error

    fold_indices = sorted(next(iter(scores.values())))
    arrays = [np.array([scores[m][fold_idx] for fold_idx in fold_indices]) for m in models]
    n_folds = len(arrays[0])
    if n_folds < 3:
        return {"status": "insufficient_folds", "n_folds": n_folds}
    if all(np.array_equal(array, arrays[0]) for array in arrays[1:]):
        return {
            "status": "unavailable",
            "reason": "degenerate_friedman_input",
            "statistic": None,
            "p_value": None,
            "significant": None,
            "n_models": n_models,
            "n_folds": n_folds,
            "models": models,
            "fold_indices": fold_indices,
        }

    friedman_result = stats.friedmanchisquare(*arrays)
    statistic, probability = _statistic_values(friedman_result)
    if statistic is None or probability is None:
        return {
            "status": "unavailable",
            "reason": "nonfinite_friedman_result",
            "statistic": None,
            "p_value": None,
            "significant": None,
            "n_models": n_models,
            "n_folds": n_folds,
            "models": models,
            "fold_indices": fold_indices,
        }
    return {
        "statistic": statistic,
        "p_value": probability,
        "significant": probability < 0.05,
        "n_models": n_models,
        "n_folds": n_folds,
        "models": models,
        "fold_indices": fold_indices,
    }


_friedman_test = friedman_test


def _nemenyi_cd(n_models: int, n_folds: int, alpha: float = 0.05) -> float:
    """Compute Nemenyi critical difference.

    CD = q_α * sqrt(n_models * (n_models + 1) / (6 * n_folds))

    q_α values from Demšar (2006) Table 5 for α = 0.05.
    """
    # q_α for α=0.05, k models (studentized range / sqrt(2))
    q_table = {
        2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728,
        6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
        11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391,
    }
    q = q_table.get(n_models, q_table[max(q_table.keys())])  # fallback to largest known k
    return q * np.sqrt(n_models * (n_models + 1) / (6 * n_folds))


def _compute_ranks(scores: ModelScores, higher_is_better: bool = True) -> dict:
    """Compute average ranks across folds (with proper tie handling)."""
    if _score_error(scores):
        return {}
    models = sorted(scores.keys())
    fold_indices = sorted(next(iter(scores.values())))
    arrays = np.array(
        [[scores[m][fold_idx] for fold_idx in fold_indices] for m in models]
    )
    n_models, n_folds = arrays.shape

    # Rank per fold (1 = best) using scipy.stats.rankdata for correct tie handling
    ranks = np.zeros_like(arrays, dtype=float)
    for j in range(n_folds):
        col = arrays[:, j]
        if higher_is_better:
            col = -col  # negate so rank 1 = highest value
        ranks[:, j] = stats.rankdata(col, method="average")

    avg_ranks = ranks.mean(axis=1)
    return {models[i]: float(avg_ranks[i]) for i in range(n_models)}


def _holm_correct(p_values: list[float]) -> list[float]:
    """Return Holm-corrected p-values without requiring statsmodels."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    corrected = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        adjusted = (m - rank) * float(p_values[idx])
        running_max = max(running_max, adjusted)
        corrected[int(idx)] = min(running_max, 1.0)
    return corrected


def _wilcoxon_pairwise(
    scores: ModelScores,
) -> list[dict[str, MetricContainerInput]]:
    """Pairwise Wilcoxon signed-rank tests with Holm correction."""
    if error := _score_error(scores):
        return [error]
    models = sorted(scores.keys())
    results: list[dict[str, MetricContainerInput]] = []
    raw_pvals: list[float] = []
    fold_indices = sorted(next(iter(scores.values())))
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            a = np.array([scores[models[i]][fold_idx] for fold_idx in fold_indices])
            b = np.array([scores[models[j]][fold_idx] for fold_idx in fold_indices])
            diff = a - b
            if np.all(diff == 0):
                results.append({
                    "model_a": models[i], "model_b": models[j],
                    "statistic": 0.0, "p_value": 1.0, "p_value_raw": 1.0,
                    "significant": False,
                    "note": "identical scores",
                })
                raw_pvals.append(1.0)
                continue
            try:
                wilcoxon_result = stats.wilcoxon(a, b)
                if not isinstance(wilcoxon_result, _StatisticResult):
                    results.append({
                        "model_a": models[i], "model_b": models[j],
                        "status": "unavailable",
                        "reason": "invalid_wilcoxon_result_shape",
                        "statistic": None,
                        "p_value": None,
                        "significant": None,
                    })
                    raw_pvals.append(1.0)
                    continue
                statistic, probability = _statistic_values(wilcoxon_result)
                if statistic is None or probability is None:
                    results.append({
                        "model_a": models[i], "model_b": models[j],
                        "status": "unavailable",
                        "reason": "nonfinite_wilcoxon_result",
                        "statistic": None,
                        "p_value": None,
                        "significant": None,
                    })
                    raw_pvals.append(1.0)
                else:
                    results.append({
                        "model_a": models[i], "model_b": models[j],
                        "statistic": statistic, "p_value_raw": probability,
                    })
                    raw_pvals.append(probability)
            except ValueError as e:
                results.append({
                    "model_a": models[i], "model_b": models[j],
                    "error": str(e),
                })
                raw_pvals.append(1.0)

    # Apply Holm correction for multiple comparisons — only over valid Wilcoxon
    # p-values. Placeholder 1.0s appended for identical-score and ValueError
    # pairs must NOT inflate n (family size) in the step-down formula.
    if raw_pvals:
        valid_idx = [
            i for i, r in enumerate(results)
            if "error" not in r and "note" not in r and "status" not in r
        ]
        if valid_idx:
            valid_p = [raw_pvals[i] for i in valid_idx]
            try:
                from statsmodels.stats.multitest import multipletests

                _, corrected, _, _ = multipletests(valid_p, method="holm")
            except ModuleNotFoundError:
                corrected = _holm_correct(valid_p)
            for k, i in enumerate(valid_idx):
                results[i]["p_value"] = float(corrected[k])
                results[i]["significant"] = bool(corrected[k] < 0.05)

    return results


def _run_3w_tests() -> dict:
    """Run statistical tests on 3W classification results."""
    logger.info("═══ 3W Classification Statistical Tests ═══")

    all_folds: dict[str, MetricFoldScores] = {}
    for model in CLS_MODELS:
        folds = _load_3w_folds(model)
        if folds:
            all_folds[model] = folds
            logger.info("  %s: %d folds loaded", model, len(next(iter(folds.values()))))

    if len(all_folds) < 2:
        return {"status": "insufficient_models", "n_models": len(all_folds)}

    results = {"n_models": len(all_folds), "metrics": {}}

    for metric in CLS_METRICS:
        scores = {m: all_folds[m][metric] for m in all_folds if metric in all_folds[m]}
        higher_is_better = True  # all classification metrics are higher=better

        friedman = friedman_test(scores)
        ranks = _compute_ranks(scores, higher_is_better=higher_is_better)
        wilcoxon = _wilcoxon_pairwise(scores)

        metric_result: dict[str, MetricContainerInput] = {
            "models": sorted(scores.keys()),
            "friedman": friedman,
            "average_ranks": ranks,
            "wilcoxon_pairwise": wilcoxon,
        }

        if friedman.get("significant") and (
            dimensions := _friedman_dimensions(friedman)
        ):
            cd = _nemenyi_cd(*dimensions)
            metric_result["nemenyi_cd"] = float(cd)
            # Check which pairs differ significantly
            sig_pairs = []
            models = sorted(ranks.keys())
            for i in range(len(models)):
                for j in range(i + 1, len(models)):
                    rank_diff = abs(ranks[models[i]] - ranks[models[j]])
                    if rank_diff > cd:
                        sig_pairs.append({
                            "model_a": models[i], "model_b": models[j],
                            "rank_diff": float(rank_diff),
                        })
            metric_result["nemenyi_significant_pairs"] = sig_pairs

        results["metrics"][metric] = metric_result
        logger.info("  %s: Friedman p=%s sig=%s | ranks: %s",
                     metric, friedman.get("p_value", -1), friedman.get("significant"),
                     {k: f"{v:.2f}" for k, v in ranks.items()})

    return results


def _run_ganymede_tests() -> dict:
    """Run statistical tests on Ganymede forecasting results per horizon."""
    logger.info("═══ Ganymede Forecasting Statistical Tests ═══")

    results = {}
    all_models = FC_TRAINED + FC_TREE + FC_FMS

    for horizon in HORIZONS:
        all_folds: dict[str, MetricFoldScores] = {}
        for model in all_models:
            folds = _load_ganymede_folds(model, horizon)
            if folds:
                all_folds[model] = folds

        if len(all_folds) < 2:
            results[f"h{horizon}"] = {"status": "insufficient_models", "n_models": len(all_folds)}
            logger.info("  h%d: only %d models with fold data", horizon, len(all_folds))
            continue

        logger.info("  h%d: %d models with fold data: %s", horizon, len(all_folds), list(all_folds.keys()))

        horizon_results = {"n_models": len(all_folds), "metrics": {}}

        for metric in FC_METRICS:
            scores = {m: all_folds[m][metric] for m in all_folds if metric in all_folds[m]}
            if len(scores) < 2:
                continue

            higher_is_better = metric in ("r2", "r2_prod")  # MAE/RMSE lower=better

            friedman = _friedman_test(scores)
            ranks = _compute_ranks(scores, higher_is_better=higher_is_better)
            wilcoxon = _wilcoxon_pairwise(scores)

            metric_result: dict[str, MetricContainerInput] = {
                "models": sorted(scores.keys()),
                "friedman": friedman,
                "average_ranks": ranks,
                "wilcoxon_pairwise": wilcoxon,
            }

            if friedman.get("significant") and (
                dimensions := _friedman_dimensions(friedman)
            ):
                cd = _nemenyi_cd(*dimensions)
                metric_result["nemenyi_cd"] = float(cd)
                sig_pairs = []
                models = sorted(ranks.keys())
                for i in range(len(models)):
                    for j in range(i + 1, len(models)):
                        rank_diff = abs(ranks[models[i]] - ranks[models[j]])
                        if rank_diff > cd:
                            sig_pairs.append({
                                "model_a": models[i], "model_b": models[j],
                                "rank_diff": float(rank_diff),
                            })
                metric_result["nemenyi_significant_pairs"] = sig_pairs

            horizon_results["metrics"][metric] = metric_result
            logger.info("    %s %s: Friedman p=%s sig=%s",
                         f"h{horizon}", metric,
                         friedman.get("p_value", -1), friedman.get("significant"))

        results[f"h{horizon}"] = horizon_results

    return results


def _load_spe_berg_folds(model: str, horizon: int, mode: str = "multi_well") -> MetricFoldScores | None:
    """Load inner CV fold metrics for a SPE BERG model."""
    path = RESULTS_DIR / model / f"spe_berg_h{horizon}_{mode}.json"
    if not path.exists():
        return None
    folds = read_fold_results(path, "spe_berg")
    if folds is None:
        return None
    return _usable_fold_metrics(folds, FC_METRICS)


def _run_spe_berg_tests() -> dict:
    """Run statistical tests on SPE BERG forecasting results per horizon."""
    logger.info("═══ SPE BERG Forecasting Statistical Tests ═══")

    results = {}
    all_models = SPE_BERG_TRAINED + SPE_BERG_FMS

    for horizon in HORIZONS:
        all_folds: dict[str, MetricFoldScores] = {}
        for model in all_models:
            folds = _load_spe_berg_folds(model, horizon)
            if folds:
                all_folds[model] = folds

        if len(all_folds) < 2:
            results[f"h{horizon}"] = {"status": "insufficient_models", "n_models": len(all_folds)}
            logger.info("  h%d: only %d models with fold data", horizon, len(all_folds))
            continue

        logger.info("  h%d: %d models with fold data: %s", horizon, len(all_folds), list(all_folds.keys()))

        horizon_results = {"n_models": len(all_folds), "metrics": {}}

        for metric in FC_METRICS:
            scores = {m: all_folds[m][metric] for m in all_folds if metric in all_folds[m]}
            if len(scores) < 2:
                continue

            higher_is_better = metric in ("r2", "r2_prod")  # MAE/RMSE lower=better

            friedman = friedman_test(scores)
            ranks = _compute_ranks(scores, higher_is_better=higher_is_better)
            wilcoxon = _wilcoxon_pairwise(scores)

            metric_result: dict[str, MetricContainerInput] = {
                "models": sorted(scores.keys()),
                "friedman": friedman,
                "average_ranks": ranks,
                "wilcoxon_pairwise": wilcoxon,
            }

            if friedman.get("significant") and (
                dimensions := _friedman_dimensions(friedman)
            ):
                cd = _nemenyi_cd(*dimensions)
                metric_result["nemenyi_cd"] = float(cd)
                sig_pairs = []
                models = sorted(ranks.keys())
                for i in range(len(models)):
                    for j in range(i + 1, len(models)):
                        rank_diff = abs(ranks[models[i]] - ranks[models[j]])
                        if rank_diff > cd:
                            sig_pairs.append({
                                "model_a": models[i], "model_b": models[j],
                                "rank_diff": float(rank_diff),
                            })
                metric_result["nemenyi_significant_pairs"] = sig_pairs

            horizon_results["metrics"][metric] = metric_result
            logger.info("    %s %s: Friedman p=%s sig=%s",
                         f"h{horizon}", metric,
                         friedman.get("p_value", -1), friedman.get("significant"))

        results[f"h{horizon}"] = horizon_results

    return results


def _load_volve_folds(model: str, horizon: int, mode: str = "multi_well") -> MetricFoldScores | None:
    """Load inner CV fold metrics for a Volve model."""
    path = RESULTS_DIR / model / f"volve_h{horizon}_{mode}.json"
    if not path.exists():
        return None
    folds = read_fold_results(path, "volve")
    if folds is None:
        return None
    return _usable_fold_metrics(folds, FC_METRICS)


def _run_volve_tests() -> dict:
    """Run statistical tests on Volve forecasting results per horizon."""
    logger.info("═══ Volve Oil Forecasting Statistical Tests ═══")

    results = {}
    all_models = VOLVE_TRAINED + VOLVE_FMS

    for horizon in HORIZONS:
        all_folds: dict[str, MetricFoldScores] = {}
        for model in all_models:
            folds = _load_volve_folds(model, horizon)
            if folds:
                all_folds[model] = folds

        if len(all_folds) < 2:
            results[f"h{horizon}"] = {"status": "insufficient_models", "n_models": len(all_folds)}
            logger.info("  h%d: only %d models with fold data", horizon, len(all_folds))
            continue

        logger.info("  h%d: %d models with fold data: %s", horizon, len(all_folds), list(all_folds.keys()))

        horizon_results = {"n_models": len(all_folds), "metrics": {}}

        for metric in FC_METRICS:
            scores = {m: all_folds[m][metric] for m in all_folds if metric in all_folds[m]}
            if len(scores) < 2:
                continue

            higher_is_better = metric in ("r2", "r2_prod")  # MAE/RMSE lower=better

            friedman = friedman_test(scores)
            ranks = _compute_ranks(scores, higher_is_better=higher_is_better)
            wilcoxon = _wilcoxon_pairwise(scores)

            metric_result: dict[str, MetricContainerInput] = {
                "models": sorted(scores.keys()),
                "friedman": friedman,
                "average_ranks": ranks,
                "wilcoxon_pairwise": wilcoxon,
            }

            if friedman.get("significant") and (
                dimensions := _friedman_dimensions(friedman)
            ):
                cd = _nemenyi_cd(*dimensions)
                metric_result["nemenyi_cd"] = float(cd)
                sig_pairs = []
                models = sorted(ranks.keys())
                for i in range(len(models)):
                    for j in range(i + 1, len(models)):
                        rank_diff = abs(ranks[models[i]] - ranks[models[j]])
                        if rank_diff > cd:
                            sig_pairs.append({
                                "model_a": models[i], "model_b": models[j],
                                "rank_diff": float(rank_diff),
                            })
                metric_result["nemenyi_significant_pairs"] = sig_pairs

            horizon_results["metrics"][metric] = metric_result
            logger.info("    %s %s: Friedman p=%s sig=%s",
                         f"h{horizon}", metric,
                         friedman.get("p_value", -1), friedman.get("significant"))

        results[f"h{horizon}"] = horizon_results

    return results


def _load_inner_mongolia_folds(model: str, horizon: int, mode: str = "multi_well") -> MetricFoldScores | None:
    """Load inner CV fold metrics for an Inner Mongolia model."""
    path = RESULTS_DIR / model / f"inner_mongolia_h{horizon}_{mode}.json"
    if not path.exists():
        return None
    folds = read_fold_results(path, "inner_mongolia")
    if folds is None:
        return None
    return _usable_fold_metrics(folds, FC_METRICS)


def _run_inner_mongolia_tests() -> dict:
    """Run statistical tests on Inner Mongolia forecasting results per horizon."""
    logger.info("═══ Inner Mongolia Gas Forecasting Statistical Tests ═══")

    results = {}
    all_models = IM_TRAINED + IM_FMS

    for horizon in HORIZONS:
        all_folds: dict[str, MetricFoldScores] = {}
        for model in all_models:
            folds = _load_inner_mongolia_folds(model, horizon)
            if folds:
                all_folds[model] = folds

        if len(all_folds) < 2:
            results[f"h{horizon}"] = {"status": "insufficient_models", "n_models": len(all_folds)}
            logger.info("  h%d: only %d models with fold data", horizon, len(all_folds))
            continue

        logger.info("  h%d: %d models with fold data: %s", horizon, len(all_folds), list(all_folds.keys()))

        horizon_results = {"n_models": len(all_folds), "metrics": {}}

        for metric in FC_METRICS:
            scores = {m: all_folds[m][metric] for m in all_folds if metric in all_folds[m]}
            if len(scores) < 2:
                continue

            higher_is_better = metric in ("r2", "r2_prod")  # MAE/RMSE lower=better

            friedman = friedman_test(scores)
            ranks = _compute_ranks(scores, higher_is_better=higher_is_better)
            wilcoxon = _wilcoxon_pairwise(scores)

            metric_result: dict[str, MetricContainerInput] = {
                "models": sorted(scores.keys()),
                "friedman": friedman,
                "average_ranks": ranks,
                "wilcoxon_pairwise": wilcoxon,
            }

            if friedman.get("significant") and (
                dimensions := _friedman_dimensions(friedman)
            ):
                cd = _nemenyi_cd(*dimensions)
                metric_result["nemenyi_cd"] = float(cd)
                sig_pairs = []
                models = sorted(ranks.keys())
                for i in range(len(models)):
                    for j in range(i + 1, len(models)):
                        rank_diff = abs(ranks[models[i]] - ranks[models[j]])
                        if rank_diff > cd:
                            sig_pairs.append({
                                "model_a": models[i], "model_b": models[j],
                                "rank_diff": float(rank_diff),
                            })
                metric_result["nemenyi_significant_pairs"] = sig_pairs

            horizon_results["metrics"][metric] = metric_result
            logger.info("    %s %s: Friedman p=%s sig=%s",
                         f"h{horizon}", metric,
                         friedman.get("p_value", -1), friedman.get("significant"))

        results[f"h{horizon}"] = horizon_results

    return results


def _load_cdf_folds(
    model: str, metrics: list[str] | None = None
) -> MetricFoldScores | None:
    """Load inner CV fold metrics for a CDF model."""
    metrics = metrics or CDF_METRICS
    path = RESULTS_DIR / model / "cdf.json"
    if not path.exists():
        return None
    folds = read_fold_results(path)
    if folds is None:
        return None
    return _usable_fold_metrics(folds, metrics)


def _run_cdf_group_tests(
    models: list[str], metrics: list[str], *, label: str
) -> dict:
    """Run CDF tests for models that share metric semantics."""
    all_folds: dict[str, MetricFoldScores] = {}
    for model in models:
        folds = _load_cdf_folds(model, metrics)
        if folds:
            all_folds[model] = folds
            logger.info(
                "  %s/%s: %d folds loaded",
                label,
                model,
                len(next(iter(folds.values()))),
            )

    if len(all_folds) < 2:
        return {
            "status": "insufficient_models",
            "group": label,
            "n_models": len(all_folds),
        }

    results = {"group": label, "n_models": len(all_folds), "metrics": {}}

    for metric in metrics:
        scores = {m: all_folds[m][metric] for m in all_folds if metric in all_folds[m]}
        if len(scores) < 2:
            continue
        higher_is_better = False  # error metrics: lower is better

        friedman = friedman_test(scores)
        ranks = _compute_ranks(scores, higher_is_better=higher_is_better)
        wilcoxon = _wilcoxon_pairwise(scores)

        metric_result: dict[str, MetricContainerInput] = {
            "models": sorted(scores.keys()),
            "friedman": friedman,
            "average_ranks": ranks,
            "wilcoxon_pairwise": wilcoxon,
        }

        if friedman.get("significant") and (
            dimensions := _friedman_dimensions(friedman)
        ):
            cd = _nemenyi_cd(*dimensions)
            metric_result["nemenyi_cd"] = float(cd)
            sig_pairs = []
            models = sorted(ranks.keys())
            for i in range(len(models)):
                for j in range(i + 1, len(models)):
                    rank_diff = abs(ranks[models[i]] - ranks[models[j]])
                    if rank_diff > cd:
                        sig_pairs.append({
                            "model_a": models[i], "model_b": models[j],
                            "rank_diff": float(rank_diff),
                        })
            metric_result["nemenyi_significant_pairs"] = sig_pairs

        results["metrics"][metric] = metric_result
        logger.info("  %s: Friedman p=%s sig=%s | ranks: %s",
                     metric, friedman.get("p_value", -1), friedman.get("significant"),
                     {k: f"{v:.2f}" for k, v in ranks.items()})

    return results


def _run_cdf_tests() -> dict:
    """Run CDF tests without pooling different anomaly semantics."""
    logger.info("═══ CDF Anomaly Detection Statistical Tests ═══")

    trained = _run_cdf_group_tests(
        CDF_TRAINED,
        CDF_METRICS,
        label="trained_reconstruction",
    )
    foundation = _run_cdf_group_tests(
        CDF_FMS,
        CDF_FM_METRICS,
        label="foundation_forecast",
    )

    return {
        "status": "metric_semantics_separated",
        "pooled_status": "not_run_metric_semantics_differ",
        "trained": trained,
        "foundation": foundation,
        # Backward-compatible top-level fields preserve the trained CDF section
        # used by legacy report checks, while the explicit group fields prevent
        # accidental trained-vs-FM pooling.
        "n_models": trained.get("n_models", 0),
        "metrics": trained.get("metrics", {}),
    }


def main():
    report = {
        "description": "Statistical significance tests on inner CV fold-level results (nested evaluation)",
        "tests": ["Friedman chi-square (multi-model)", "Nemenyi post-hoc (if Friedman significant)", "Wilcoxon signed-rank (pairwise)"],
        "alpha": 0.05,
        "3w": _run_3w_tests(),
        "ganymede": _run_ganymede_tests(),
        "spe_berg": _run_spe_berg_tests(),
        "volve": _run_volve_tests(),
        "inner_mongolia": _run_inner_mongolia_tests(),
        "cdf": _run_cdf_tests(),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, allow_nan=False))
    logger.info("Results saved: %s", REPORT_PATH)


if __name__ == "__main__":
    main()
