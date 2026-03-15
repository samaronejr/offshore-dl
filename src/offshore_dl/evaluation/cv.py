"""Cross-validation strategies with leakage prevention.

Provides CV split generators for all 3 experimental tracks:
- ``StratifiedGroupKFoldCV`` for 3W (existing benchmark folds)
- ``ExpandingWindowCV`` for Ganymede (temporal expanding window)
- ``TemporalSplitCV`` for CDF (single temporal split)

Also: ``LeakageGuard`` for validating split integrity and
``FoldNormalizer`` for per-fold z-score normalization.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

from offshore_dl.data.transforms import apply_zscore, compute_zscore_stats

logger = logging.getLogger(__name__)


class BaseCVStrategy(ABC):
    """Abstract base for cross-validation strategies.

    Subclasses implement ``get_splits()`` which returns a list of
    ``(train_indices, val_indices)`` tuples, each as numpy arrays.
    """

    @abstractmethod
    def get_splits(self, n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return train/val index splits.

        Args:
            n_samples: Total number of samples in the dataset.

        Returns:
            List of (train_idx_array, val_idx_array) tuples.
        """


class StratifiedGroupKFoldCV(BaseCVStrategy):
    """3W benchmark folds from ``folds_clf_02.csv``.

    Maps instance-level fold assignments to dataset sample indices.
    Each instance maps to multiple sliding windows — all windows from
    the same instance go to the same fold.

    Args:
        folds_path: Path to folds CSV (columns: instancia, fold, is_ova).
        dataset: ThreeWDataset instance for mapping instances to sample indices.
        n_folds: Number of CV folds (default 5, folds 0-4).
    """

    def __init__(
        self,
        folds_path: str | Path,
        dataset,
        n_folds: int = 5,
    ) -> None:
        self.folds_path = Path(folds_path)
        self.dataset = dataset
        self.n_folds = n_folds

        self._folds_df = pd.read_csv(self.folds_path)
        # Parse class_id from instance path (e.g. "2/WELL-00012_xxx.csv" → 2)
        self._folds_df["class_id"] = (
            self._folds_df["instancia"].str.split("/").str[0].astype(int)
        )

    def _build_instance_to_fold_map(self) -> dict[str, int]:
        """Map instance identifiers to fold assignments.

        The folds CSV uses paths like ``2/WELL-00012_20170320143144.csv``.
        The dataset metadata has ``instance_id`` which is the parquet stem
        (e.g., ``WELL-00012_20170320143144``). Match by extracting the stem.
        """
        inst_to_fold = {}
        for _, row in self._folds_df.iterrows():
            fold = int(row["fold"])
            if fold < 0:
                continue  # skip holdout (fold=-1)
            # Extract stem: "2/WELL-00012_20170320143144.csv" → "WELL-00012_20170320143144"
            stem = row["instancia"].split("/")[-1].replace(".csv", "")
            inst_to_fold[stem] = fold
        return inst_to_fold

    def get_splits(self, n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return 5-fold train/val splits mapped from folds_clf_02.csv.

        Samples whose instance_id isn't in the folds file (e.g., classes 4,8,9
        or holdout instances) are excluded from all splits.
        """
        inst_to_fold = self._build_instance_to_fold_map()

        # Map each dataset sample to its fold
        sample_folds = np.full(n_samples, -1, dtype=np.int32)
        for idx in range(n_samples):
            _, _, meta = self.dataset[idx]
            instance_id = meta.get("instance_id", "")
            if instance_id in inst_to_fold:
                sample_folds[idx] = inst_to_fold[instance_id]

        splits = []
        for fold_id in range(self.n_folds):
            # Val = samples in this fold; Train = samples in other folds (excluding -1)
            val_mask = sample_folds == fold_id
            train_mask = (sample_folds >= 0) & (sample_folds != fold_id)

            val_idx = np.where(val_mask)[0]
            train_idx = np.where(train_mask)[0]

            if len(val_idx) == 0 or len(train_idx) == 0:
                logger.warning("Fold %d has empty train or val set, skipping", fold_id)
                continue

            splits.append((train_idx, val_idx))

        logger.info(
            "StratifiedGroupKFoldCV: %d folds, %d mapped samples / %d total",
            len(splits),
            int((sample_folds >= 0).sum()),
            n_samples,
        )
        return splits


class ExpandingWindowCV(BaseCVStrategy):
    """Expanding window cross-validation for temporal forecasting.

    Training window grows with each fold while validation window stays
    constant. All train indices < all val indices (causal guarantee).

    Args:
        n_splits: Number of CV folds.
        min_train_ratio: Minimum fraction of data for the first training window.
        gap: Number of samples to skip between train and val (prevent leakage
            from overlapping windows).
    """

    def __init__(
        self,
        n_splits: int = 5,
        min_train_ratio: float = 0.5,
        gap: int = 0,
    ) -> None:
        self.n_splits = n_splits
        self.min_train_ratio = min_train_ratio
        self.gap = gap

    def get_splits(self, n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return expanding-window splits.

        The data is divided into n_splits+1 blocks after the minimum
        training portion. Each fold trains on all blocks up to fold i
        and validates on block i+1.
        """
        min_train = max(1, int(n_samples * self.min_train_ratio))
        remaining = n_samples - min_train
        block_size = max(1, remaining // (self.n_splits))

        splits = []
        for i in range(self.n_splits):
            train_end = min_train + i * block_size
            val_start = train_end + self.gap
            val_end = min(train_end + block_size, n_samples)

            if val_start >= n_samples or val_start >= val_end:
                break

            train_idx = np.arange(0, train_end)
            val_idx = np.arange(val_start, val_end)
            splits.append((train_idx, val_idx))

        logger.info(
            "ExpandingWindowCV: %d folds, n=%d, min_train=%d, block=%d, gap=%d",
            len(splits), n_samples, min_train, block_size, self.gap,
        )
        return splits


class TemporalSplitCV(BaseCVStrategy):
    """Single temporal train/val split for small datasets (CDF).

    Args:
        train_ratio: Fraction of data for training (default 0.8).
    """

    def __init__(self, train_ratio: float = 0.8) -> None:
        self.train_ratio = train_ratio

    def get_splits(self, n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return a single split: first train_ratio for train, rest for val."""
        split_point = int(n_samples * self.train_ratio)
        split_point = max(1, min(split_point, n_samples - 1))

        train_idx = np.arange(0, split_point)
        val_idx = np.arange(split_point, n_samples)

        logger.info(
            "TemporalSplitCV: train=%d, val=%d, ratio=%.2f",
            len(train_idx), len(val_idx), self.train_ratio,
        )
        return [(train_idx, val_idx)]


class LeakageGuard:
    """Validates cross-validation splits for data leakage.

    Two independent checks:
    - Temporal: no train timestamp ≥ any val timestamp
    - Group: no group (e.g., well/instance) appears in both train and val
    """

    @staticmethod
    def check_temporal(
        train_timestamps: np.ndarray,
        val_timestamps: np.ndarray,
    ) -> dict:
        """Check that no train timestamp is ≥ any val timestamp.

        Returns:
            Dict with 'passed' bool and 'violations' count.

        Raises:
            ValueError: If temporal leakage is detected.
        """
        if len(train_timestamps) == 0 or len(val_timestamps) == 0:
            return {"passed": True, "violations": 0}

        max_train = np.max(train_timestamps)
        min_val = np.min(val_timestamps)

        violations = int(np.sum(train_timestamps >= min_val))
        passed = max_train < min_val

        if not passed:
            msg = (
                f"Temporal leakage: {violations} train timestamps ≥ min val timestamp. "
                f"max_train={max_train}, min_val={min_val}"
            )
            raise ValueError(msg)

        return {"passed": True, "violations": 0}

    @staticmethod
    def check_group(
        train_groups: np.ndarray | list,
        val_groups: np.ndarray | list,
    ) -> dict:
        """Check that no group appears in both train and val.

        Returns:
            Dict with 'passed' bool and 'leaked_groups' set.

        Raises:
            ValueError: If group leakage is detected.
        """
        train_set = set(np.asarray(train_groups).flat)
        val_set = set(np.asarray(val_groups).flat)
        leaked = train_set & val_set

        if leaked:
            msg = f"Group leakage: {len(leaked)} groups in both train and val: {leaked}"
            raise ValueError(msg)

        return {"passed": True, "leaked_groups": set()}


class FoldNormalizer:
    """Per-fold z-score normalization with leakage prevention.

    Fits normalization statistics on training data only, then applies
    the same transform to both train and validation partitions.

    Args:
        columns: Column names to normalize. If None, normalizes all float columns.
    """

    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = columns
        self._stats: dict[str, tuple[float, float]] | None = None

    def fit(self, train_df: pd.DataFrame) -> "FoldNormalizer":
        """Compute z-score statistics from training data only.

        Args:
            train_df: Training partition DataFrame.

        Returns:
            self, for chaining.
        """
        self._stats = compute_zscore_stats(train_df, columns=self.columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply z-score normalization using stored training statistics.

        Args:
            df: DataFrame to normalize.

        Returns:
            Normalized DataFrame.

        Raises:
            RuntimeError: If ``fit()`` hasn't been called.
        """
        if self._stats is None:
            msg = "FoldNormalizer.fit() must be called before transform()"
            raise RuntimeError(msg)
        return apply_zscore(df, self._stats)

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on train_df and return transformed copy."""
        return self.fit(train_df).transform(train_df)

    @property
    def stats(self) -> dict[str, tuple[float, float]] | None:
        """Return computed (mean, std) stats. None if not yet fitted."""
        return self._stats
