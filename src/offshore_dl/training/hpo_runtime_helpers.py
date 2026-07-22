from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

from offshore_dl.evaluation.scalar_metric import JsonObject


class _PytorchDeps(TypedDict):
    LSTMModel: type
    DeepONetModel: type
    PatchTSTModel: type
    TCNModel: type
    FKMADModel: type | None
    MambaSLModel: type | None
    ConvTimeNetModel: type | None


def forecast_model_kwargs(
    base_kwargs: JsonObject,
    sample_shape: Sequence[int],
    horizon_days: int,
    *,
    target_channel: int | None,
) -> JsonObject:
    kwargs = dict(base_kwargs)
    kwargs.update(
        {
            "n_vars": int(sample_shape[-1]),
            "window_size": int(sample_shape[0]),
            "horizon": horizon_days,
        }
    )
    if target_channel is not None:
        kwargs["target_channel"] = target_channel
    return kwargs


def load_pytorch_deps() -> _PytorchDeps:
    from offshore_dl.models.deeponet import DeepONetModel
    from offshore_dl.models.lstm import LSTMModel
    from offshore_dl.models.patchtst import PatchTSTModel
    from offshore_dl.models.tcn import TCNModel

    try:
        from offshore_dl.models.fkmad import FKMADModel
    except (ImportError, ModuleNotFoundError, RuntimeError):
        FKMADModel = None
    try:
        from offshore_dl.models.mambasl import MambaSLModel
    except (ImportError, ModuleNotFoundError, RuntimeError):
        MambaSLModel = None
    try:
        from offshore_dl.models.convtimenet import ConvTimeNetModel
    except (ImportError, ModuleNotFoundError, RuntimeError):
        ConvTimeNetModel = None
    return {
        "LSTMModel": LSTMModel,
        "DeepONetModel": DeepONetModel,
        "PatchTSTModel": PatchTSTModel,
        "TCNModel": TCNModel,
        "FKMADModel": FKMADModel,
        "MambaSLModel": MambaSLModel,
        "ConvTimeNetModel": ConvTimeNetModel,
    }
