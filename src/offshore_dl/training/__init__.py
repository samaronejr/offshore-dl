"""Training engine — trainer, experiment runner, Optuna integration."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from offshore_dl.training.experiment import ExperimentRunner
    from offshore_dl.training.optuna_utils import (
        convergence_callback,
        create_study,
        run_hpo,
    )
    from offshore_dl.training.trainer import CostTracker, EarlyStopping, Trainer


_LAZY_EXPORTS = {
    "CostTracker": ("offshore_dl.training.trainer", "CostTracker"),
    "EarlyStopping": ("offshore_dl.training.trainer", "EarlyStopping"),
    "ExperimentRunner": ("offshore_dl.training.experiment", "ExperimentRunner"),
    "Trainer": ("offshore_dl.training.trainer", "Trainer"),
    "convergence_callback": (
        "offshore_dl.training.optuna_utils",
        "convergence_callback",
    ),
    "create_study": ("offshore_dl.training.optuna_utils", "create_study"),
    "run_hpo": ("offshore_dl.training.optuna_utils", "run_hpo"),
}

__all__ = [
    "CostTracker",
    "EarlyStopping",
    "ExperimentRunner",
    "Trainer",
    "convergence_callback",
    "create_study",
    "run_hpo",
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
