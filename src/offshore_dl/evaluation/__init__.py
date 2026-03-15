"""Evaluation — CV strategies, metrics, baselines, reporting, statistical testing."""

from offshore_dl.evaluation.cv import (
    BaseCVStrategy,
    ExpandingWindowCV,
    FoldNormalizer,
    LeakageGuard,
    StratifiedGroupKFoldCV,
    TemporalSplitCV,
)

__all__ = [
    "BaseCVStrategy",
    "ExpandingWindowCV",
    "FoldNormalizer",
    "LeakageGuard",
    "StratifiedGroupKFoldCV",
    "TemporalSplitCV",
]
