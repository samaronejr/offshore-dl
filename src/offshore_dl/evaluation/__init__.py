"""Evaluation — CV strategies, metrics, baselines, reporting, statistical testing."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from offshore_dl.evaluation.cv import (
        BaseCVStrategy,
        ExpandingWindowCV,
        FoldNormalizer,
        GroupedExpandingWindowCV,
        GroupedTemporalHoldoutSplitter,
        HoldoutSplitter,
        LeakageGuard,
        SlidingWindowCV,
        StratifiedGroupKFoldCV,
        StratifiedGroupKFoldSKLearn,
        TemporalSplitCV,
    )


_LAZY_EXPORTS = {
    name: ("offshore_dl.evaluation.cv", name)
    for name in (
        "BaseCVStrategy",
        "ExpandingWindowCV",
        "FoldNormalizer",
        "GroupedExpandingWindowCV",
        "GroupedTemporalHoldoutSplitter",
        "HoldoutSplitter",
        "LeakageGuard",
        "SlidingWindowCV",
        "StratifiedGroupKFoldCV",
        "StratifiedGroupKFoldSKLearn",
        "TemporalSplitCV",
    )
}

__all__ = [
    "BaseCVStrategy",
    "ExpandingWindowCV",
    "FoldNormalizer",
    "GroupedExpandingWindowCV",
    "GroupedTemporalHoldoutSplitter",
    "HoldoutSplitter",
    "LeakageGuard",
    "SlidingWindowCV",
    "StratifiedGroupKFoldCV",
    "StratifiedGroupKFoldSKLearn",
    "TemporalSplitCV",
]


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _LAZY_EXPORTS[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None

    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value
