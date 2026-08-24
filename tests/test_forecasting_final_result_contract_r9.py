from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict

import pytest as pytest
from typing_extensions import override

import offshore_dl.run_experiment as run_experiment
from offshore_dl.analysis import compare
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ExperimentDatasetOptions,
    ForecastingSplitIdentity,
    build_forecasting_artifact_contract,
)
from scripts import run_production_ganymede
from scripts import run_ganymede_ensemble
from scripts import populate_spe_berg_tables
from scripts import run_statistical_tests
from scripts import validate_spe_berg_results
from offshore_dl.utils.serialization import JsonValue

from tests.forecasting_final_result_r15_support import (
    NonReusableCvRunner,
    PRODUCTION_WRITERS,
    ForecastingProductionModule,
    SyntheticForecastingDataset,
    SyntheticRunner,
    VALID_ALTERNATE_EVIDENCE,
    assert_strict_consumers,
    empty_split_metadata,
    synthetic_experiment_builder,
    synthetic_holdout,
    synthetic_dataset,
)


class _RunAndSave(Protocol):
    def __call__(
        self,
        model_name: str,
        dataset_name: str,
        *,
        use_mlflow: bool,
        output_dir: Path,
        dataset_kwargs: ExperimentDatasetOptions,
    ) -> dict[str, JsonValue]: ...


class _StoredBundle(TypedDict):
    source: str


class _ResolveModelBundle(Protocol):
    def __call__(
        self,
        model_name: str,
        horizon: int,
        batch_size: int,
        device: str,
        max_epochs: int | None,
        retrain_trained_models: bool,
        current_split_identity: ForecastingSplitIdentity,
        /,
    ) -> tuple[_StoredBundle | None, str | None]: ...


if TYPE_CHECKING:
    run_and_save: _RunAndSave
    resolve_model_bundle: _ResolveModelBundle
else:
    run_and_save = getattr(run_experiment, "run_and_save")
    resolve_model_bundle = getattr(run_ganymede_ensemble, "_resolve_model_bundle")


class BenchmarkSyntheticRunner(SyntheticRunner):
    @override
    def _result(self) -> dict[str, JsonValue]:
        result = super()._result()
        result["artifact_purpose"] = "benchmark_evaluation"
        return result


@pytest.mark.parametrize("result_evidence", VALID_ALTERNATE_EVIDENCE)
@pytest.mark.parametrize("cv_kind", ("malformed", "complete"))
def test_complete_result_payload_rejects_nonempty_cv_with_alternate_evidence(
    tmp_path: Path,
    result_evidence: dict[str, ContractValue],
    cv_kind: str,
) -> None:
    # Given: a successful producer payload with alternate and nonempty CV evidence.
    dataset = synthetic_dataset(run_production_ganymede)
    payload = SyntheticRunner(dataset).result()
    payload["result_evidence"] = result_evidence
    if cv_kind == "malformed":
        payload["cv_fold_results"] = [None]
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    output_path = tmp_path / contract.filename

    # When / Then: producer completion rejects before returning or writing.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = contract.complete_result_payload(
            payload,
            dataset.get_metadata(),
            output_path,
        )
    assert raised.value.code == "well_selection_mismatch"
    assert not output_path.exists()


@pytest.mark.parametrize("result_evidence", VALID_ALTERNATE_EVIDENCE)
def test_complete_result_payload_accepts_explicit_no_cv_alternate(
    tmp_path: Path,
    result_evidence: dict[str, ContractValue],
) -> None:
    # Given: a successful producer payload in explicit alternate-evidence mode.
    dataset = synthetic_dataset(run_production_ganymede)
    payload = SyntheticRunner(dataset).result()
    payload["n_cv_folds"] = 0
    payload["cv_fold_results"] = []
    payload["result_evidence"] = result_evidence
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    output_path = tmp_path / contract.filename

    # When: producer completion normalizes the current identity.
    complete = contract.complete_result_payload(
        payload,
        dataset.get_metadata(),
        output_path,
    )

    # Then: the result is reusable through the same strict contract.
    assert contract.validate_existing(complete, output_path) == contract.metadata()


def test_complete_result_payload_accepts_valid_cv_without_alternate(
    tmp_path: Path,
) -> None:
    dataset = synthetic_dataset(run_production_ganymede)
    payload = SyntheticRunner(dataset).result()
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    output_path = tmp_path / contract.filename

    complete = contract.complete_result_payload(
        payload,
        dataset.get_metadata(),
        output_path,
    )

    assert contract.validate_existing(complete, output_path) == contract.metadata()


def test_complete_result_payload_preserves_explicit_nonreusable_stub(
    tmp_path: Path,
) -> None:
    dataset = synthetic_dataset(run_production_ganymede)
    payload = SyntheticRunner(dataset).result()
    payload.update(
        {
            "status": "unavailable",
            "test_metrics": {},
            "n_cv_folds": 0,
            "cv_fold_results": [],
        }
    )
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    output_path = tmp_path / contract.filename

    complete = contract.complete_result_payload(
        payload,
        dataset.get_metadata(),
        output_path,
    )

    assert complete["status"] == "unavailable"
    with pytest.raises(PreprocessingContractError) as raised:
        _ = contract.validate_existing(complete, output_path)
    assert raised.value.code == "well_selection_mismatch"


def test_generic_run_and_save_preserves_output_when_completion_rejects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a real generic writer path with ambiguous CV-plus-alternate evidence.
    dataset = synthetic_dataset(run_production_ganymede)
    runner = NonReusableCvRunner(dataset)
    monkeypatch.setattr(
        run_experiment,
        "build_experiment",
        synthetic_experiment_builder(runner, run_production_ganymede),
    )
    artifact_path = tmp_path / "lstm" / "ganymede_h7_multi_well.json"
    artifact_path.parent.mkdir(parents=True)
    original = b"existing-result\n"
    _ = artifact_path.write_bytes(original)

    # When / Then: completion fails before the active writer replaces the file.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = run_and_save(
            "lstm",
            "ganymede",
            use_mlflow=False,
            output_dir=tmp_path,
            dataset_kwargs={"horizon": 7, "mode": "multi_well"},
        )
    assert raised.value.code == "well_selection_mismatch"
    assert artifact_path.read_bytes() == original


def test_generic_run_and_save_rejects_before_creating_absent_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset = synthetic_dataset(run_production_ganymede)
    runner = NonReusableCvRunner(dataset)
    monkeypatch.setattr(
        run_experiment,
        "build_experiment",
        synthetic_experiment_builder(runner, run_production_ganymede),
    )
    output_root = tmp_path / "absent-generic-root"

    with pytest.raises(PreprocessingContractError) as raised:
        _ = run_and_save(
            "lstm",
            "ganymede",
            use_mlflow=False,
            output_dir=output_root,
            dataset_kwargs={"horizon": 7, "mode": "multi_well"},
        )

    assert raised.value.code == "well_selection_mismatch"
    assert not output_root.exists()


@pytest.mark.parametrize(
    ("module", "dataset_name", "dataset_class_name"),
    PRODUCTION_WRITERS,
    ids=tuple(name for _module, name, _class_name in PRODUCTION_WRITERS),
)
def test_production_writer_rejects_before_creating_absent_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    module: ForecastingProductionModule,
    dataset_name: str,
    dataset_class_name: str,
) -> None:
    dataset = synthetic_dataset(module)
    runner = NonReusableCvRunner(dataset)
    output_root = tmp_path / f"absent-{dataset_name}-root"
    monkeypatch.setattr(
        run_experiment,
        "build_experiment",
        synthetic_experiment_builder(runner, module),
    )
    monkeypatch.setattr(module, dataset_class_name, SyntheticForecastingDataset)
    monkeypatch.setattr(module, "_make_holdout", synthetic_holdout)
    monkeypatch.setattr(module, "_split_metadata", empty_split_metadata)
    monkeypatch.setattr(module, "RESULTS_DIR", output_root)
    monkeypatch.setattr(module, "CAMPAIGN_METADATA", {})

    with pytest.raises(PreprocessingContractError) as raised:
        _ = module.run_trained_model(
            "lstm", 7, "multi_well", None, 1, "cpu", use_mlflow=False
        )

    assert raised.value.code == "well_selection_mismatch"
    assert not output_root.exists()


@pytest.mark.parametrize(
    ("module", "dataset_name", "dataset_class_name"),
    PRODUCTION_WRITERS,
    ids=tuple(name for _module, name, _class_name in PRODUCTION_WRITERS),
)
def test_production_writer_replace_failure_rolls_back_absent_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    module: ForecastingProductionModule,
    dataset_name: str,
    dataset_class_name: str,
) -> None:
    # Given
    dataset = synthetic_dataset(module)
    runner = SyntheticRunner(dataset)
    output_root = tmp_path / f"interrupted-{dataset_name}-root"
    monkeypatch.setattr(
        run_experiment,
        "build_experiment",
        synthetic_experiment_builder(runner, module),
    )
    monkeypatch.setattr(module, dataset_class_name, SyntheticForecastingDataset)
    monkeypatch.setattr(module, "_make_holdout", synthetic_holdout)
    monkeypatch.setattr(module, "_split_metadata", empty_split_metadata)
    monkeypatch.setattr(module, "RESULTS_DIR", output_root)
    monkeypatch.setattr(module, "CAMPAIGN_METADATA", {})

    def interrupt_replace(
        _source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        _target: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        _ = (src_dir_fd, dst_dir_fd)
        raise OSError("synthetic production replace interruption")

    monkeypatch.setattr(os, "replace", interrupt_replace)

    # When / Then
    with pytest.raises(OSError, match="synthetic production replace interruption"):
        _ = module.run_trained_model(
            "lstm", 7, "multi_well", None, 1, "cpu", use_mlflow=False
        )
    assert not output_root.exists()


@pytest.mark.parametrize(
    ("module", "dataset_name", "dataset_class_name"),
    PRODUCTION_WRITERS,
    ids=tuple(name for _module, name, _class_name in PRODUCTION_WRITERS),
)
def test_production_writer_round_trips_through_strict_consumers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    module: ForecastingProductionModule,
    dataset_name: str,
    dataset_class_name: str,
) -> None:
    dataset = synthetic_dataset(module)
    runner = BenchmarkSyntheticRunner(dataset)
    output_root = tmp_path / "results" / "post_fix" / dataset_name
    monkeypatch.setattr(
        run_experiment,
        "build_experiment",
        synthetic_experiment_builder(runner, module),
    )
    monkeypatch.setattr(module, dataset_class_name, SyntheticForecastingDataset)
    monkeypatch.setattr(module, "_make_holdout", synthetic_holdout)
    monkeypatch.setattr(module, "_split_metadata", empty_split_metadata)
    monkeypatch.setattr(module, "RESULTS_DIR", output_root)
    monkeypatch.setattr(module, "CAMPAIGN_METADATA", {})

    _ = module.run_trained_model(
        "lstm",
        7,
        "multi_well",
        None,
        1,
        "cpu",
        use_mlflow=False,
    )

    artifact_path = output_root / "lstm" / f"{dataset_name}_h7_multi_well.json"
    assert_strict_consumers(output_root, dataset_name, artifact_path)
    assert run_statistical_tests.read_fold_results(
        artifact_path, dataset_name
    ) is not None
    if dataset_name == "ganymede":
        assert compare.load_multihorizon_results(output_root)["lstm"][7]
        monkeypatch.setattr(run_ganymede_ensemble, "RESULTS_DIR", output_root)
        bundle, error = resolve_model_bundle(
            "lstm",
            7,
            1,
            "cpu",
            None,
            False,
            dataset.split_identity,
        )
        assert error is None
        assert bundle is not None
        assert bundle["source"] == "stored_result"
    if dataset_name == "spe_berg":
        loaded, error = validate_spe_berg_results.load_result_json(artifact_path)
        assert error is None
        assert loaded is not None
        monkeypatch.setattr(populate_spe_berg_tables, "RESULTS_DIR", output_root)
        assert populate_spe_berg_tables.load_result("lstm", 7) is not None
