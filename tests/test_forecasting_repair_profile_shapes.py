from __future__ import annotations

import ast
from dataclasses import fields
from pathlib import Path
from typing import Never

import pytest
from omegaconf import OmegaConf
from transformers import PatchTSTConfig

from offshore_dl.data import feature_schema
from offshore_dl.data.feature_schema import FeatureSchema, FeatureSchemaSpec
from offshore_dl.models.lstm import LSTMModel
from offshore_dl.models.patchtst import PatchTSTModel
from offshore_dl.models.tcn import TCNModel
from offshore_dl.training.experiment import ExperimentRunner
from tests.test_forecasting_repair_profiles_a2 import _fit, _TwoWellDataset

ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = (
    "run_production_ganymede.py",
    "run_production_spe_berg.py",
    "run_production_volve.py",
    "run_production_inner_mongolia.py",
)


def _runner(model_class: type) -> ExperimentRunner:
    return ExperimentRunner(
        model_class=model_class,
        dataset=_TwoWellDataset(),
        cv_strategy=object(),
        cfg=OmegaConf.create({"training": {"batch_size": 2, "max_epochs": 1}}),
        model_kwargs={
            "task": "forecasting",
            "n_vars": 6,
            "horizon": 2,
            "window_size": 4,
        },
        forecasting_preprocessing_profile="A2_per_well_robust",
    )


def _base_schema() -> FeatureSchema:
    return feature_schema.build_feature_schema(
        FeatureSchemaSpec(
            base_feature_names=("rate", "pressure"),
            missing_indicator_features=("rate",),
            absent_indicator_features=("pressure",),
            target_identity="daily_rate",
            target_unit="m3/day",
            preprocessing_schema_version=3,
            preprocessing_profile="forecasting_missingness",
            preprocessing_profile_version=4,
            missingness_profile="observed_absent",
            missingness_profile_version=5,
            imputation_policy="training_median",
            model_input_shape=(4, 4),
        )
    )


def _old_patchtst_config() -> PatchTSTConfig:
    config = PatchTSTConfig(
        num_input_channels=3,
        context_length=16,
        patch_length=4,
        patch_stride=2,
        d_model=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        ffn_dim=32,
        head_dropout=0.2,
        prediction_length=2,
        num_targets=3,
        loss="mse",
    )
    config.dropout = 0.2
    return config


def test_a2_width_propagates_to_lstm_patchtst_and_tcn() -> None:
    # Given: one A2 transform that appends two well-identity channels.
    transform = _fit(_TwoWellDataset())

    # When: every supported forecasting model receives effective kwargs.
    observed = {
        model_class.__name__: _runner(model_class)._model_kwargs_for_feature_transform(
            transform
        )
        for model_class in (LSTMModel, PatchTSTModel, TCNModel)
    }

    # Then: all consume V+K, with PatchTST's identity channels scientifically active.
    assert {kwargs["n_vars"] for kwargs in observed.values()} == {8}
    assert observed["PatchTSTModel"]["channel_attention"] is True
    assert observed["PatchTSTModel"]["scaling"] is False


def test_a2_patchtst_effective_identity_kwargs_are_persisted() -> None:
    # Given: A2 and a PatchTST runner over V=6, K=2.
    transform = _fit(_TwoWellDataset())
    runner = _runner(PatchTSTModel)

    # When: effective model and publication metadata are derived.
    kwargs = runner._model_kwargs_for_feature_transform(transform)
    metadata = runner._model_shape_metadata(transform)

    # Then: channel interaction and disabled scaling are explicit with width V+K.
    assert kwargs["channel_attention"] is True
    assert kwargs["scaling"] is False
    assert metadata["n_vars"] == 8
    assert metadata["channel_attention"] is True
    assert metadata["scaling"] is False


@pytest.mark.parametrize("required_kwarg", ["channel_attention", "scaling"])
def test_a2_patchtst_rejects_unsupported_identity_kwarg(
    monkeypatch: pytest.MonkeyPatch,
    required_kwarg: str,
) -> None:
    from offshore_dl.models import patchtst

    # Given: an installed config implementation that rejects one required kwarg.
    def rejecting_config(**kwargs: str | float | bool) -> Never:
        if required_kwarg in kwargs:
            raise TypeError({required_kwarg: kwargs[required_kwarg]})
        raise AssertionError(f"A2 PatchTST omitted {required_kwarg}")

    monkeypatch.setattr("offshore_dl.models.patchtst.PatchTSTConfig", rejecting_config)

    # When/Then: construction fails loudly rather than reverting to inert defaults.
    with pytest.raises(TypeError, match=required_kwarg):
        _ = patchtst.PatchTSTModel(
            task="forecasting",
            n_vars=8,
            horizon=2,
            window_size=4,
            patch_len=2,
            stride=1,
            d_model=8,
            n_heads=2,
            n_layers=1,
            d_ff=16,
            channel_attention=True,
            scaling=False,
        )


def test_appended_schema_preserves_identity_and_rehashes() -> None:
    # Given: a base input schema and two ordered A2 identity names.
    base = _base_schema()
    appended_names = ("well_identity::well-a", "well_identity::well-b")

    # When: transformed channels become part of checkpoint identity.
    transformed = feature_schema.append_feature_schema_channels(
        base,
        appended_feature_names=appended_names,
        model_input_shape=(4, 6),
    )

    # Then: only names, shape, and their full-identity hash change.
    preserved = {
        field.name
        for field in fields(FeatureSchema)
        if field.name
        not in {"ordered_feature_names", "model_input_shape", "feature_schema_hash"}
    }
    assert all(getattr(transformed, name) == getattr(base, name) for name in preserved)
    assert transformed.ordered_feature_names == base.ordered_feature_names + appended_names
    assert transformed.model_input_shape[-1] == len(transformed.ordered_feature_names)
    assert transformed.feature_schema_hash != base.feature_schema_hash
    assert feature_schema.normalize_checkpoint_metadata(
        transformed.checkpoint_metadata()
    ) == transformed.checkpoint_metadata()

    experiment_tree = ast.parse(
        (ROOT / "src/offshore_dl/training/experiment.py").read_text(encoding="utf-8")
    )
    checkpoint_calls = [
        node
        for node in ast.walk(experiment_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "append_feature_schema_channels"
    ]
    assert checkpoint_calls

    with pytest.raises(feature_schema.FeatureSchemaContractError):
        _ = feature_schema.append_feature_schema_channels(
            base,
            appended_feature_names=("rate",),
            model_input_shape=(4, 5),
        )
    with pytest.raises(feature_schema.FeatureSchemaContractError):
        _ = feature_schema.append_feature_schema_channels(
            base,
            appended_feature_names=("well_identity::well-a",),
            model_input_shape=(4, 4),
        )


def test_launchers_publish_run_model_shape_metadata() -> None:
    # Given: all four forecasting launchers and a transformed run width.
    published_results = {
        "model_shape_metadata": {
            "n_vars": 8,
            "input_n_vars": 6,
            "output_n_vars": 8,
        }
    }

    # When: each launcher's campaign attachment expression is inspected.
    for launcher in LAUNCHERS:
        tree = ast.parse((ROOT / "scripts" / launcher).read_text(encoding="utf-8"))
        values = [
            keyword.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            for keyword in node.keywords
            if keyword.arg == "model_shape_metadata"
        ]

        # Then: publication selects the run result, never a post-hoc recomputation.
        assert len(values) == 1
        value = values[0]
        assert isinstance(value, ast.Subscript)
        assert isinstance(value.value, ast.Name) and value.value.id == "results"
        assert isinstance(value.slice, ast.Constant)
        key = value.slice.value
        assert isinstance(key, str)
        assert key == "model_shape_metadata"
        assert published_results[key]["n_vars"] == 8

    # The generic forecasting entry point must use the same strict run-result seam.
    generic_tree = ast.parse(
        (ROOT / "src/offshore_dl/run_experiment.py").read_text(encoding="utf-8")
    )
    generic_values = [
        keyword.value
        for node in ast.walk(generic_tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "model_shape_metadata"
    ]
    assert len(generic_values) == 1
    generic_value = generic_values[0]
    assert isinstance(generic_value, ast.IfExp)
    assert ast.unparse(generic_value.test) == "forecasting_artifact is not None"
    assert ast.unparse(generic_value.body) == "forecasting_model_shape"
    bound_shapes = [
        node.value
        for node in ast.walk(generic_tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "forecasting_model_shape"
            for target in node.targets
        )
        and not (isinstance(node.value, ast.Constant) and node.value.value is None)
    ]
    assert len(bound_shapes) == 1
    assert ast.unparse(bound_shapes[0]) == "results['model_shape_metadata']"

    with pytest.raises(KeyError):
        _ = {}["model_shape_metadata"]


def test_default_patchtst_config_equals_pre_task14_config() -> None:
    # Given/When: default identity options and the exact pre-task14 constructor.
    model = PatchTSTModel(
        task="forecasting",
        n_vars=3,
        horizon=2,
        window_size=16,
        patch_len=4,
        stride=2,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        dropout=0.2,
    )

    # Then: every effective HuggingFace config field remains byte-for-byte equal.
    assert model.backbone.config.to_dict() == _old_patchtst_config().to_dict()
