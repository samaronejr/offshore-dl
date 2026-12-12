from __future__ import annotations

import functools
import hashlib
import inspect
import json
import math
from collections.abc import Callable, Sequence
from types import FunctionType, SimpleNamespace

import numpy as np
import optuna
from numpy.typing import NDArray
from optuna.distributions import BaseDistribution, FloatDistribution, IntDistribution
from optuna.samplers._tpe import (
    _erf,
    _truncnorm,
    parzen_estimator,
    probability_distributions,
)
from optuna.samplers._tpe.parzen_estimator import (
    _ParzenEstimator,
    _ParzenEstimatorParameters,
)
from optuna.samplers._tpe.probability_distributions import (
    _BatchedDiscreteTruncLogNormDistributions,
    _BatchedDiscreteTruncNormDistributions,
    _BatchedDistributions,
    _BatchedTruncLogNormDistributions,
    _BatchedTruncNormDistributions,
    _MixtureOfProductDistribution,
)


def encoded(value: object) -> object:
    if isinstance(value, np.ndarray):
        flat = value.ravel()
        items = [float(v).hex() for v in flat] if value.dtype.kind == "f" else flat.tolist()
        return {"dtype": value.dtype.str, "shape": list(value.shape), "bits": items,
                "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
    if isinstance(value, (float, np.floating)):
        return {"binary64_hex": float(value).hex()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): encoded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encoded(v) for v in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if callable(value):
        return {"callable": getattr(value, "__qualname__", type(value).__name__)}
    return {"type": type(value).__qualname__}


def random_digest(rng: np.random.RandomState) -> str:
    state = encoded(rng.get_state())
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


class ObservationRecorder:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []
        self.context: tuple[int, str] = (-1, "")
        self.deep_pairs = {(11, "lr"), (15, "dropout"), (19, "lr"),
                           (20, "dropout"), (28, "lr"), (29, "dropout")}

    def add(self, event: str, **values: object) -> None:
        if len(self.events) >= 100000:
            raise RuntimeError("bounded sampler observation event budget exhausted")
        self.events.append({"index": len(self.events), "trial": self.context[0],
                            "parameter": self.context[1], "event": event,
                            **{key: encoded(value) for key, value in values.items()}})

    def wrap(self, name: str, function: Callable[..., object]) -> Callable[..., object]:
        def observe(*args: object, **kwargs: object) -> object:
            if self.context not in self.deep_pairs:
                return function(*args, **kwargs)
            self.add("numerical_call_enter", operation=name, args=args, kwargs=kwargs)
            result = function(*args, **kwargs)
            self.add("numerical_call_return", operation=name, result=result)
            return result
        return observe


class _NumericalProxy:
    def __init__(self, target: object, recorder: ObservationRecorder, label: str) -> None:
        self.target = target
        self.recorder = recorder
        self.label = label

    def __getattr__(self, name: str) -> object:
        value = getattr(self.target, name)
        if callable(value) and name in {
            "log", "log1p", "exp", "expm1", "sqrt", "logaddexp", "erf", "erfc",
        }:
            return self.recorder.wrap(f"{self.label}.{name}", value)
        return value


class _RandomProxy:
    def __init__(self, rng: np.random.RandomState, recorder: ObservationRecorder) -> None:
        self.rng = rng
        self.recorder = recorder

    def __getattr__(self, name: str) -> object:
        value = getattr(self.rng, name)
        if name not in {"choice", "uniform", "rand", "normal", "random_sample"}:
            return value
        if not callable(value):
            raise TypeError("expected a callable RandomState draw")

        def draw(*args: object, **kwargs: object) -> object:
            before = random_digest(self.rng)
            result = value(*args, **kwargs)
            self.recorder.add("rng_draw", method=name, args=args, kwargs=kwargs,
                              state_before=before, state_after=random_digest(self.rng),
                              result=result)
            return result
        return draw


def _copy_function(
    function: Callable[..., object], namespace: dict[str, object],
) -> Callable[..., object]:
    if not isinstance(function, FunctionType):
        raise TypeError("observation copy requires reviewed installed Python function code")
    copied = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    copied.__kwdefaults__ = function.__kwdefaults__
    return copied


def _private_truncnorm(recorder: ObservationRecorder) -> SimpleNamespace:
    erf_namespace = dict(vars(_erf))
    erf_namespace["np"] = _NumericalProxy(np, recorder, "numpy")
    erf_namespace["math"] = _NumericalProxy(math, recorder, "math")
    for name, original in vars(_erf).items():
        if inspect.isfunction(original) and original.__module__ == _erf.__name__:
            copied = _copy_function(original, erf_namespace)
            erf_namespace[name] = recorder.wrap(f"optuna._erf.{name}", copied)
    namespace = dict(vars(_truncnorm))
    namespace["np"] = _NumericalProxy(np, recorder, "numpy")
    namespace["math"] = _NumericalProxy(math, recorder, "math")
    namespace["erf"] = erf_namespace["erf"]
    for name, original in vars(_truncnorm).items():
        if inspect.isfunction(original) and original.__module__ == _truncnorm.__name__:
            copied = _copy_function(original, namespace)
        elif isinstance(original, functools._lru_cache_wrapper):
            copied = _copy_function(original.__wrapped__, namespace)
            parameters = original.cache_parameters()
            copied = functools.lru_cache(maxsize=parameters["maxsize"], typed=parameters["typed"])(copied)
        else:
            continue
        if name in {"rvs", "ppf", "_ndtri_exp", "_log_gauss_mass", "_log_ndtr", "_ndtr"}:
            copied = recorder.wrap(f"optuna._truncnorm.{name}", copied)
        namespace[name] = copied
    return SimpleNamespace(**namespace)


def observed_sampler(recorder: ObservationRecorder) -> optuna.samplers.TPESampler:
    private_truncnorm = _private_truncnorm(recorder)
    probability_globals = dict(vars(probability_distributions))
    probability_globals["_truncnorm"] = private_truncnorm
    probability_globals["np"] = _NumericalProxy(np, recorder, "numpy")
    for name, original in vars(probability_distributions).items():
        if inspect.isfunction(original) and original.__module__ == probability_distributions.__name__:
            probability_globals[name] = _copy_function(original, probability_globals)
    mixture_sample = _copy_function(_MixtureOfProductDistribution.sample, probability_globals)
    mixture_density = _copy_function(_MixtureOfProductDistribution.log_pdf, probability_globals)
    parzen_globals = dict(vars(parzen_estimator))
    parzen_globals["np"] = _NumericalProxy(np, recorder, "numpy")
    numerical_distributions = _copy_function(
        _ParzenEstimator._calculate_numerical_distributions, parzen_globals)
    random_globals = dict(optuna.samplers.RandomSampler.sample_independent.__globals__)
    random_sample = _copy_function(optuna.samplers.RandomSampler.sample_independent, random_globals)
    independent_globals = dict(optuna.samplers.TPESampler.sample_independent.__globals__)
    independent_sample = _copy_function(
        optuna.samplers.TPESampler.sample_independent, independent_globals)

    class ObservedMixture(_MixtureOfProductDistribution):
        def sample(self, rng: np.random.RandomState, batch_size: int) -> NDArray[np.float64]:
            recorder.add("mixture_sample_inputs", weights=self.weights,
                         distributions=[d._asdict() for d in self.distributions])
            result = mixture_sample(self, _RandomProxy(rng, recorder), batch_size)
            if not isinstance(result, np.ndarray):
                raise TypeError("mixture sample did not return its original ndarray")
            recorder.add("mixture_sample_output", result=result)
            return result

        def log_pdf(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
            result = mixture_density(self, x)
            if not isinstance(result, np.ndarray):
                raise TypeError("mixture density did not return its original ndarray")
            return result

    class ObservedParzen(_ParzenEstimator):
        def __init__(
            self, observations: dict[str, NDArray[np.float64]],
            search_space: dict[str, BaseDistribution],
            parameters: _ParzenEstimatorParameters,
            predetermined_weights: NDArray[np.float64] | None = None,
        ) -> None:
            recorder.add("parzen_inputs", observations=observations,
                         distributions={k: optuna.distributions.distribution_to_json(v)
                                        for k, v in search_space.items()})
            super().__init__(observations, search_space, parameters, predetermined_weights)
            mixture = self._mixture_distribution
            self._mixture_distribution = ObservedMixture(mixture.weights, mixture.distributions)
            recorder.add("parzen_output", weights=mixture.weights,
                         distributions=[d._asdict() for d in mixture.distributions])

        def _calculate_numerical_distributions(
            self, observations: NDArray[np.float64],
            search_space: FloatDistribution | IntDistribution,
            parameters: _ParzenEstimatorParameters,
        ) -> _BatchedDistributions:
            result = numerical_distributions(self, observations, search_space, parameters)
            if not isinstance(result, (
                _BatchedTruncNormDistributions, _BatchedTruncLogNormDistributions,
                _BatchedDiscreteTruncNormDistributions, _BatchedDiscreteTruncLogNormDistributions,
            )):
                raise TypeError("numerical Parzen estimator changed its distribution type")
            return result

        def log_pdf(self, samples_dict: dict[str, NDArray[np.float64]]) -> NDArray[np.float64]:
            result = super().log_pdf(samples_dict)
            recorder.add("candidate_log_pdf", inputs=samples_dict, result=result)
            return result

    class RandomSamplerFacade:
        def __init__(self, original: optuna.samplers.RandomSampler) -> None:
            self.original = original
            self._rng = SimpleNamespace(rng=_RandomProxy(original._rng.rng, recorder))

        def sample_independent(self, *args: object, **kwargs: object) -> object:
            return random_sample(self, *args, **kwargs)

    class SamplerFacade:
        def __init__(self, original: optuna.samplers.TPESampler) -> None:
            self.original = original
            self._random_sampler = RandomSamplerFacade(original._random_sampler)

        def __getattr__(self, name: str) -> object:
            return getattr(self.original, name)

    class ObservedTPE(optuna.samplers.TPESampler):
        def sample_independent(
            self, study: optuna.Study, trial: optuna.trial.FrozenTrial,
            param_name: str, param_distribution: BaseDistribution,
        ) -> float | int:
            recorder.context = (trial.number, param_name)
            recorder.add("sample_independent_enter",
                         distribution=optuna.distributions.distribution_to_json(param_distribution))
            result = independent_sample(SamplerFacade(self), study, trial, param_name, param_distribution)
            if not isinstance(result, (float, int)):
                raise TypeError("sampler did not return its original numeric parameter")
            recorder.add("sample_independent_return", result=result)
            return result

        def before_trial(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            recorder.context = (trial.number, "")
            recorder.add("before_trial")
            super().before_trial(study, trial)

        def after_trial(
            self, study: optuna.Study, trial: optuna.trial.FrozenTrial,
            state: optuna.trial.TrialState, values: Sequence[float] | None,
        ) -> None:
            recorder.context = (trial.number, "")
            recorder.add("after_trial", terminal_state=state.name, values=values)
            super().after_trial(study, trial, state, values)

        def _compute_acquisition_func(
            self, samples: dict[str, NDArray[np.float64]],
            mpe_below: _ParzenEstimator, mpe_above: _ParzenEstimator,
        ) -> NDArray[np.float64]:
            result = super()._compute_acquisition_func(samples, mpe_below, mpe_above)
            recorder.add("candidate_selection", samples=samples, acquisition=result,
                         selected_index=int(np.argmax(result)))
            return result

    sampler = ObservedTPE(seed=42)
    sampler._parzen_estimator_cls = ObservedParzen
    return sampler
