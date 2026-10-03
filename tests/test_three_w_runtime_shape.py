from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType

import pytest
import torch
from torch import nn

from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.evaluation.three_w_prediction_contract import (
    CLASS_LABELS,
    REQUIRED_MEMBER_NAMES,
    ThreeWBenchmarkWitness,
)
from offshore_dl.evaluation.three_w_split_authority import ThreeWProducerPlan
from offshore_dl.utils.config import load_merged_config
from scripts import run_optuna_hpo

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = (
    "lstm",
    "deeponet",
    "patchtst",
    "convtimenet",
    "mambasl",
    "fkmad",
)
MODEL_CONFIGS = {
    model_name: f"configs/models/{model_name}.yaml" for model_name in MODEL_NAMES
}
REQUIRED_MEMBER_NAMES_SOURCE = (
    b'REQUIRED_MEMBER_NAMES: Final = ("random_forest", "convtimenet", "fkmad", "mambasl")\n'
)


class _IdentityMamba(nn.Module):
    def __init__(self, **_kwargs: float | bool | str | None) -> None:
        super().__init__()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value


class _MambaDependencyModule(ModuleType):
    Mamba: type[nn.Module] = _IdentityMamba


def _selective_scan_fn(
    *,
    u: torch.Tensor,
    **_kwargs: torch.Tensor | bool | None,
) -> torch.Tensor:
    return u


class _SelectiveScanModule(ModuleType):
    selective_scan_fn: Callable[..., torch.Tensor] = staticmethod(_selective_scan_fn)


_MAMBA_MODEL_IMPORTS = (("fkmad", "FKMADModel"), ("mambasl", "MambaSLModel"))


def _evict_mamba_import_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    models_package = sys.modules.get("offshore_dl.models")
    for module_name, class_name in _MAMBA_MODEL_IMPORTS:
        monkeypatch.delitem(sys.modules, f"offshore_dl.models.{module_name}", raising=False)
        if models_package is not None:
            monkeypatch.delattr(models_package, module_name, raising=False)
            monkeypatch.delattr(models_package, class_name, raising=False)


def _install_cpu_mamba_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: hosted CPU tests need shape-preserving stand-ins for CUDA-only kernels.
    mamba = _MambaDependencyModule("mamba_ssm")
    mamba.__path__ = []
    ops = ModuleType("mamba_ssm.ops")
    ops.__path__ = []
    scan = _SelectiveScanModule("mamba_ssm.ops.selective_scan_interface")

    # When: the production model loader imports its optional Mamba dependencies.
    monkeypatch.setitem(sys.modules, "mamba_ssm", mamba)
    monkeypatch.setitem(sys.modules, "mamba_ssm.ops", ops)
    monkeypatch.setitem(
        sys.modules,
        "mamba_ssm.ops.selective_scan_interface",
        scan,
    )
    # Both models bind their optional dependencies at import time.
    _evict_mamba_import_cache(monkeypatch)

    # Then: model constructors and shape-sensitive forward paths remain real.


@contextmanager
def _cpu_mamba_dependencies() -> Generator[None, None, None]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        _install_cpu_mamba_dependencies(monkeypatch)
        try:
            yield
        finally:
            # Imports are not monkeypatch operations: remove new stub-bound modules
            # and aliases before the context restores any pre-existing cache state.
            models_package = sys.modules.get("offshore_dl.models")
            for module_name, class_name in _MAMBA_MODEL_IMPORTS:
                _ = sys.modules.pop(f"offshore_dl.models.{module_name}", None)
                if models_package is not None:
                    _ = models_package.__dict__.pop(module_name, None)
                    _ = models_package.__dict__.pop(class_name, None)


@pytest.fixture(autouse=True)
def _stub_cpu_mamba_dependencies() -> Iterator[None]:
    with _cpu_mamba_dependencies():
        yield


def _prediction_plan() -> ThreeWProducerPlan:
    witness = ThreeWBenchmarkWitness(
        schema_version=1,
        dataset_config_sha256="0" * 64,
        dataset_fingerprint="1" * 64,
        split_fingerprint="2" * 64,
        seed=42,
        holdout_fraction=0.2,
        holdout_mode="stratified_group",
        oof_folds=5,
        oof_mode="stratified_group",
        class_labels=CLASS_LABELS,
        training_ids=(),
        heldout_ids=(),
        folds=(),
    )
    return ThreeWProducerPlan(witness, (), (), (), (), (), ())


def _assert_effective_shape(model_name: str, model: nn.Module) -> None:
    match model_name:
        case "lstm":
            assert model.lstm.input_size == 81
        case "patchtst":
            assert model.backbone.config.num_input_channels == 81
        case "deeponet":
            assert model.branch[1][0].in_features == 14 * 81
        case "convtimenet":
            assert model.depatch_embedding.proj.in_channels == 81
            assert model.window_size == 14
        case "mambasl":
            assert model.embedding.tokenConv.in_channels == 81
            assert model.window_size == 14
        case "fkmad":
            assert model.input_projection.n_vars == 81
            assert model.projection.linear_branch.in_features == 81
            assert model.window_size == 14
        case unreachable:
            raise AssertionError(f"unexpected model: {unreachable}")


@pytest.mark.parametrize("prediction_plan", [None, _prediction_plan()], ids=["none", "present"])
@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_three_w_runtime_shape_overrides_static_kwargs_and_forwards_finitely(
    model_name: str,
    prediction_plan: ThreeWProducerPlan | None,
) -> None:
    # Given: either kwargs branch contains a planted stale 27-channel shape.
    binder = run_optuna_hpo.bind_three_w_runtime_shape
    entry = run_optuna_hpo._get_3w_models()[model_name]
    cfg = load_merged_config(
        "configs/base.yaml",
        "configs/data/3w.yaml",
        MODEL_CONFIGS[model_name],
    )
    base_kwargs = (
        run_optuna_hpo.claim_three_w_model_kwargs(
            cfg,
            n_vars=81,
            window_size=14,
        )
        if prediction_plan is not None and model_name in REQUIRED_MEMBER_NAMES
        else dict(entry["kwargs"])
    )
    base_kwargs["n_vars"] = 27
    preserved_kwargs = {
        key: value
        for key, value in base_kwargs.items()
        if key not in {"n_vars", "window_size"}
    }

    # When: loaded-dataset dimensions bind after branch-specific resolution.
    resolved = binder(base_kwargs, n_vars=81, window_size=14)
    model = entry["class"](**resolved)
    match model:
        case nn.Module() as typed_model:
            pass
        case invalid_model:
            pytest.fail(f"unexpected model type: {type(invalid_model).__name__}")
    typed_model.eval()
    with torch.no_grad():
        output = typed_model(torch.randn(2, 14, 81))

    # Then: only runtime-owned dimensions change and every real ingress accepts 81 channels.
    assert resolved["n_vars"] == 81
    assert resolved["window_size"] == 14
    assert resolved["n_vars"] != 27
    assert {
        key: value
        for key, value in resolved.items()
        if key not in {"n_vars", "window_size"}
    } == preserved_kwargs
    _assert_effective_shape(model_name, typed_model)
    assert output.shape == (2, 10)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("prediction_plan", [None, _prediction_plan()], ids=["none", "present"])
def test_cpu_mamba_isolation_with_preloaded_fkmad(
    monkeypatch: pytest.MonkeyPatch,
    prediction_plan: ThreeWProducerPlan | None,
) -> None:
    # Given: collection has already bound a CUDA-only dependency in the real model.
    class PreloadedMamba(_IdentityMamba):
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("preloaded Mamba dependency reached CPU forward")

    models_package = importlib.import_module("offshore_dl.models")
    preloaded = importlib.import_module("offshore_dl.models.fkmad")
    monkeypatch.setattr(preloaded, "Mamba", PreloadedMamba)
    monkeypatch.setattr(models_package, "FKMADModel", preloaded.FKMADModel, raising=False)
    dependency_modules = {
        name: sys.modules[name]
        for name in (
            "mamba_ssm",
            "mamba_ssm.ops",
            "mamba_ssm.ops.selective_scan_interface",
        )
    }

    # When: the same CPU isolation used by the autouse fixture encloses a real forward.
    with _cpu_mamba_dependencies():
        test_three_w_runtime_shape_overrides_static_kwargs_and_forwards_finitely(
            "fkmad", prediction_plan,
        )
        isolated = importlib.import_module("offshore_dl.models.fkmad")
        assert isolated is not preloaded
        assert isolated.Mamba is _IdentityMamba

    # Then: no stub-bound replacement survives and collection-time aliases are restored.
    assert sys.modules["offshore_dl.models.fkmad"] is preloaded
    assert models_package.fkmad is preloaded
    assert models_package.FKMADModel is preloaded.FKMADModel
    assert preloaded.Mamba is PreloadedMamba
    assert all(sys.modules[name] is module for name, module in dependency_modules.items())


@pytest.mark.parametrize("forward_failed", [False, True], ids=["normal", "exception"])
def test_cpu_mamba_isolation_cleans_cold_imports(
    monkeypatch: pytest.MonkeyPatch,
    forward_failed: bool,
) -> None:
    # Given: neither optional model has a cached module or package export.
    models_package = importlib.import_module("offshore_dl.models")
    _evict_mamba_import_cache(monkeypatch)

    class ForwardFailed(Exception):
        pass

    # When: both real model modules are imported inside the CPU fixture scope.
    expected = pytest.raises(ForwardFailed) if forward_failed else nullcontext()
    with expected:
        with _cpu_mamba_dependencies():
            entries = run_optuna_hpo._get_3w_models()
            for module_name, class_name in _MAMBA_MODEL_IMPORTS:
                module = sys.modules[f"offshore_dl.models.{module_name}"]
                assert entries[module_name]["class"] is getattr(module, class_name)
                assert getattr(models_package, module_name) is module
            if forward_failed:
                raise ForwardFailed

    # Then: even an exceptional exit restores the original absence of both imports.
    for module_name, class_name in _MAMBA_MODEL_IMPORTS:
        assert f"offshore_dl.models.{module_name}" not in sys.modules
        assert module_name not in vars(models_package)
        assert class_name not in vars(models_package)


def test_required_member_names_source_bytes_remain_unchanged() -> None:
    # Given: the owner-ratified prediction-evidence membership source file.
    source = (
        REPOSITORY_ROOT
        / "src/offshore_dl/evaluation/three_w_prediction_contract.py"
    ).read_bytes()

    # When: the exact REQUIRED_MEMBER_NAMES declaration line is selected.
    declaration = next(
        line
        for line in source.splitlines(keepends=True)
        if line.startswith(b"REQUIRED_MEMBER_NAMES:")
    )

    # Then: protocol membership remains byte-identical and semantically exact.
    assert declaration == REQUIRED_MEMBER_NAMES_SOURCE
    assert REQUIRED_MEMBER_NAMES == (
        "random_forest",
        "convtimenet",
        "fkmad",
        "mambasl",
    )


def test_all_model_shape_preflight_forwards_before_dataset_loading() -> None:
    # Given: the all-model preflight owns only the synthetic runtime shape.
    preflight = run_optuna_hpo.run_three_w_runtime_shape_preflight

    # When: every neural 3W model executes the pre-submission CPU shape path.
    result = preflight()

    # Then: all six models produce finite classification outputs at (2, 14, 81).
    assert result["status"] == "pass"
    assert result["input_shape"] == [2, 14, 81]
    model_results = result["models"]
    assert isinstance(model_results, dict)
    assert tuple(model_results) == MODEL_NAMES
    assert all(
        model_result == {"finite": True, "output_shape": [2, 10]}
        for model_result in model_results.values()
    )


def test_convtimenet_hpo_geometry_metadata_uses_effective_best_kwargs() -> None:
    # Given: the governed short-window combination that previously under-padded.
    best_kwargs: JsonObject = {
        "window_size": 14,
        "patch_size": 16,
        "patch_stride": 2,
        "dw_ks": [7, 13, 19],
    }

    # When: the HPO result path records its effective ConvTimeNet geometry.
    metadata = run_optuna_hpo.convtimenet_geometry_metadata(best_kwargs)

    # Then: the receipt exposes the exact construction geometry used by the model.
    assert metadata == {
        "input_seq_len": 14,
        "patch_size": 16,
        "patch_stride": 2,
        "pad_len": 2,
        "padded_len": 16,
        "patch_count": 1,
        "dw_ks": [7, 13, 19],
    }


def test_cli_shape_preflight_exits_before_descriptor_precompute(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a preflight receipt and a descriptor loader that must stay unreachable.
    receipt = {"status": "pass", "input_shape": [2, 14, 81], "models": {}}
    monkeypatch.setattr(
        run_optuna_hpo,
        "run_three_w_runtime_shape_preflight",
        lambda: receipt,
    )

    def descriptor_precompute_forbidden(*, prediction_only: bool = False) -> None:
        del prediction_only
        raise AssertionError("descriptor precompute ran before shape preflight")

    monkeypatch.setattr(
        run_optuna_hpo,
        "_load_3w_feature_dataset_for_hpo",
        descriptor_precompute_forbidden,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_optuna_hpo.py", "--dataset", "3w", "--runtime-shape-preflight"],
    )

    # When: the parser-authorized preflight CLI path runs.
    run_optuna_hpo.main()

    # Then: it emits the receipt and returns before dataset construction.
    assert json.loads(capsys.readouterr().out) == receipt


def test_cli_shape_preflight_runs_without_optional_mamba_distribution() -> None:
    # Given: the committed CPU environment intentionally omits CUDA-only Mamba wheels.
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPOSITORY_ROOT / "src")

    # When: the real pre-submission CLI runs in a fresh interpreter.
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--device",
            "cpu",
            "--runtime-shape-preflight",
        ],
        cwd=REPOSITORY_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    # Then: all six model shapes are checked rather than omitted by discovery.
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads(completed.stdout)
    assert set(receipt["models"]) == set(MODEL_NAMES)
