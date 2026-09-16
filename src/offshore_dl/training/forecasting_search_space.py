"""Forecasting HPO search-space sanitizer.

The shared ``configs/models/*.yaml`` search spaces serve both the
classification and the forecasting tracks. Two classes of dimensions are
unsafe for forecasting HPO:

* ``ReduceLROnPlateau`` scheduler choices crash the fixed-budget final refit
  (``Trainer.fixed_epoch_scheduler_metadata`` raises
  ``FinalFitConfigurationError``), so a study can complete every trial and
  then die at the refit.
* Dead dimensions (``loss_type``/``focal_gamma`` are classification-only;
  ``branch_width``/``branch_type`` are only read by DeepONet when
  ``window_size <= 30``) waste trials on parameters nothing consumes.

This module parses the YAML space exactly like
``scripts/run_optuna_hpo.py:model_search_space``, then removes those
dimensions and fails closed on anything unrecognized, because the Optuna
objective silently ignores unknown keys.
"""

from __future__ import annotations

import hashlib
import json
from typing import Final

from omegaconf import OmegaConf

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_json_value,
)
from offshore_dl.training.hpo_result_schema import ResultContractError

# ``Trainer._canonical_scheduler_name`` lowercases and strips ``_``/``-``;
# every spelling below canonicalizes to ``reduceonplateau`` or
# ``reducelronplateau``, both of which the fixed-budget final fit rejects.
_FORBIDDEN_SCHEDULER_CHOICES: Final = frozenset(
    {"reduce_on_plateau", "reduceonplateau", "ReduceLROnPlateau"}
)

# Keys that are valid Optuna dimensions for the shared classification track
# but provably dead for forecasting. They are recognized (never an error)
# and always dropped.
_KNOWN_DEAD_KEYS: Final = frozenset({"loss_type", "focal_gamma"})

# Per-model allowlists of dimensions a forecasting HPO may search.
_FORECASTING_ALLOWLIST: Final[dict[str, frozenset[str]]] = {
    "lstm": frozenset(
        {"hidden_size", "num_layers", "dropout", "lr", "batch_size", "scheduler"}
    ),
    "patchtst": frozenset({"d_model", "n_heads", "n_layers", "lr", "dropout"}),
    "deeponet": frozenset({"rank", "lr", "dropout", "batch_size", "scheduler"}),
    "tcn": frozenset({"n_channels", "n_layers", "kernel_size", "dropout", "lr"}),
}

# DeepONet reads ``branch_width``/``branch_type`` only for short windows
# (``window_size <= 30``); at longer windows the CNN branch ignores them.
_DEEPONET_SHORT_WINDOW_KEYS: Final = frozenset({"branch_width", "branch_type"})
_DEEPONET_SHORT_WINDOW_MAX: Final = 30


def forecasting_search_space(
    config_path: str,
    model_name: str,
    *,
    window_size: int,
) -> JsonObject:
    """Return the sanitized forecasting Optuna search space for ``model_name``.

    Parses ``model.optuna_search_space`` from ``config_path`` the same way
    ``model_search_space`` does, then drops crash-prone scheduler choices and
    dead dimensions. Fails closed: an unknown model, an unrecognized key, or
    a space sanitized down to nothing raises ``ResultContractError``.
    """
    allowlist = _FORECASTING_ALLOWLIST.get(model_name)
    if allowlist is None:
        raise ResultContractError(
            "unknown_forecasting_model",
            "model_name",
            f"no forecasting search-space allowlist for {model_name!r}",
        )

    model_cfg = OmegaConf.load(config_path)
    raw = OmegaConf.to_container(
        model_cfg.model.optuna_search_space,
        resolve=True,
    )
    parsed = parse_json_value(json.dumps(raw, allow_nan=False))
    if not is_json_object(parsed):
        raise ResultContractError(
            "invalid_search_space",
            config_path,
            "expected JSON object",
        )

    recognized = set(allowlist) | set(_KNOWN_DEAD_KEYS)
    if model_name == "deeponet":
        # Real DeepONet dims, but dead at long windows: recognized always,
        # kept only when the model actually reads them.
        recognized |= _DEEPONET_SHORT_WINDOW_KEYS
        if int(window_size) <= _DEEPONET_SHORT_WINDOW_MAX:
            allowlist = allowlist | _DEEPONET_SHORT_WINDOW_KEYS

    sanitized: JsonObject = {}
    for key, spec in parsed.items():
        if key not in recognized:
            raise ResultContractError(
                "unrecognized_search_space_key",
                key,
                f"{config_path}: key is not a recognized forecasting "
                f"dimension for model {model_name!r}",
            )
        if key not in allowlist:
            continue  # recognized but dead for this model/window
        if key == "scheduler":
            spec = _sanitize_scheduler_spec(spec, config_path)
            if spec is None:
                continue
        sanitized[key] = spec

    if not sanitized:
        raise ResultContractError(
            "empty_search_space",
            config_path,
            f"sanitized forecasting space for {model_name!r} is empty",
        )
    return sanitized


def _sanitize_scheduler_spec(spec: object, config_path: str) -> JsonObject | None:
    """Remove plateau-dependent choices; return ``None`` if <2 remain."""
    if not isinstance(spec, dict):
        raise ResultContractError(
            "invalid_search_space",
            config_path,
            "scheduler spec must be a JSON object",
        )
    choices = spec.get("choices")
    if not isinstance(choices, list):
        raise ResultContractError(
            "invalid_search_space",
            config_path,
            "scheduler spec requires a 'choices' list",
        )
    kept = [c for c in choices if c not in _FORBIDDEN_SCHEDULER_CHOICES]
    if len(kept) < 2:
        # A single-choice categorical wastes a search dimension.
        return None
    return {**spec, "choices": kept}


def search_space_sha256(space: JsonObject) -> str:
    """Return the sha256 of the space's canonical JSON encoding."""
    canonical = json.dumps(space, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
