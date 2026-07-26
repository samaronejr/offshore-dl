from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from scripts import run_optuna_hpo
from offshore_dl.data import datasets
from offshore_dl.evaluation import three_w_campaign_registry
from offshore_dl.evaluation import three_w_hpo_publication
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
)
from offshore_dl.evaluation.three_w_campaign_registry import (
    CampaignModelUnavailable,
    campaign_member_specs,
    executed_config_identity,
    load_registered_model_class,
    load_three_w_protocol,
    member_spec,
)
from offshore_dl.evaluation.three_w_hpo_publication import (
    capture_repository_identity,
)
from offshore_dl.evaluation.three_w_identity import (
    ThreeWPrivateLocator,
    build_sample_identity_records,
    canonical_locator_bytes,
    dataset_fingerprint_from_payload,
    locator_sha256,
    normalize_source_relative_path,
    partition_alignment_from_payload,
    sample_id,
    split_fingerprint_from_payload,
)
from offshore_dl.evaluation.three_w_prediction_builder import (
    build_synthetic_prediction_draft,
    expand_probability_columns,
    finalize_synthetic_prediction_evidence,
    sorted_fold_prediction,
    sorted_heldout_prediction_with_targets,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    CLASS_LABELS,
    OrdinaryThreeWPredictionEvidence,
    PredictionContractError,
    SourceTreeKind,
    ThreeWBenchmarkWitness,
    ThreeWFoldWitness,
    ThreeWPredictionMetadata,
    ThreeWPredictionMaterial,
)
from offshore_dl.evaluation.prediction_artifact_io import (
    load_prediction_artifact,
    write_benchmark_witness,
    write_prediction_artifact,
)
from offshore_dl.evaluation.three_w_summary_receipt import build_selection_receipt
from offshore_dl.evaluation.three_w_effective_execution import (
    effective_execution_payload,
    parse_effective_execution,
)
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
from offshore_dl.training.hpo_artifact_writer import (
    PendingJsonPublication,
    atomic_write_json as write_json_atomically,
)
from offshore_dl.evaluation.three_w_split_authority import (
    FoldIndices,
    ThreeWProducerPlan,
    ThreeWPredictionOnlyView,
    build_three_w_split_authority,
)
from offshore_dl.training.experiment import ExperimentRunner, PredictionNormalizedSubset
from offshore_dl.utils.config import load_merged_config
from tests.fkmad_canonical_fixtures import canonical_hpo_result

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIGEST = "6a4115bcc69a9c8e3adbd58ea5ffbf906672eaffd43ed279acb0a07a7e526414"
SPLIT_DIGEST = "24a3286d2d7588150b551c258ece15ee4fe762090d390541aef9f9e4b0dce7f3"
TRAIN_IDS = (
    402914575875347107,
    2840367587040608990,
    2872788073381155629,
    3637606552740672913,
    4930215881388719887,
)
HELDOUT_IDS = (7949598064080876381,)


def _golden_witness() -> ThreeWBenchmarkWitness:
    folds = tuple(
        ThreeWFoldWitness(
            fold_index,
            tuple(identifier for offset, identifier in enumerate(TRAIN_IDS) if offset != fold_index),
            (TRAIN_IDS[fold_index],),
        )
        for fold_index in range(5)
    )
    return ThreeWBenchmarkWitness(
        1,
        "0123456789abcdef" * 4,
        DATASET_DIGEST,
        SPLIT_DIGEST,
        42,
        0.2,
        "stratified_group",
        5,
        "stratified_group",
        CLASS_LABELS,
        TRAIN_IDS,
        HELDOUT_IDS,
        folds,
    )


def _golden_plan() -> ThreeWProducerPlan:
    witness = _golden_witness()
    folds = tuple(
        FoldIndices(
            fold.fold_index,
            tuple(
                index
                for index in range(len(TRAIN_IDS))
                if index != fold.fold_index
            ),
            (fold.fold_index,),
        )
        for fold in witness.folds
    )
    return ThreeWProducerPlan(
        witness,
        (*TRAIN_IDS, *HELDOUT_IDS),
        tuple(range(len(TRAIN_IDS))),
        tuple(range(len(TRAIN_IDS))),
        (len(TRAIN_IDS),),
        folds,
    )


def _golden_material() -> ThreeWPredictionMaterial:
    witness = _golden_witness()
    folds = tuple(
        sorted_fold_prediction(
            fold.fold_index,
            fold.validation_ids,
            (fold.fold_index,),
            (_one_hot(fold.fold_index),),
            CLASS_LABELS,
        )
        for fold in witness.folds
    )
    heldout, targets = sorted_heldout_prediction_with_targets(
        witness.heldout_ids,
        (5,),
        (_one_hot(5),),
        CLASS_LABELS,
    )
    return ThreeWPredictionMaterial(folds, heldout, targets)


def _one_hot(label: int) -> tuple[float, ...]:
    return tuple(1.0 if column == label else 0.0 for column in CLASS_LABELS)


def _arbitrary_claim_source() -> JsonObject:
    selected_kwargs: JsonObject = {"n_estimators": 100}
    final_kwargs: JsonObject = {"n_estimators": 100}
    payload = canonical_hpo_result(
        "f1_macro",
        trial_values=(0.80, 0.81, 0.82, 0.83, 0.84),
        final_cv_values=(0.80, 0.81, 0.82, 0.83, 0.84),
        best_params=selected_kwargs,
        test_metrics={"f1_macro": 0.80, "accuracy": 0.80},
        n_train=len(TRAIN_IDS),
        n_test=len(HELDOUT_IDS),
    )
    payload["source_commit"] = "1" * 40
    payload["repository_snapshot_sha256"] = "2" * 64
    payload["campaign_id"] = "caller-authored-bypass"
    hpo = payload["hpo"]
    assert isinstance(hpo, dict)
    hpo["invocation_id"] = "caller-authored-bypass"
    spec = member_spec("random_forest")
    config = load_merged_config(
        REPOSITORY_ROOT / "configs/base.yaml",
        REPOSITORY_ROOT / "configs/data/3w.yaml",
        REPOSITORY_ROOT / spec.config_relative_path,
    )
    snapshot = three_w_campaign_registry.build_effective_execution_snapshot(
        spec,
        config,
        selected_kwargs,
        final_kwargs,
        repository_root=REPOSITORY_ROOT,
    )
    payload["best_kwargs"] = final_kwargs
    payload["effective_execution"] = effective_execution_payload(snapshot)
    return payload


def _initialize_race_repository(path: Path) -> None:
    path.mkdir()
    for arguments in (
        ("init",),
        ("config", "user.email", "qa@example.invalid"),
        ("config", "user.name", "R15 QA"),
    ):
        _ = subprocess.run(
            ("git", *arguments),
            cwd=path,
            check=True,
            capture_output=True,
        )
    product = path / "product.py"
    config = path / "configs/models/random_forest.yaml"
    config.parent.mkdir(parents=True)
    _ = product.write_text("VALUE = 1\n", encoding="utf-8")
    _ = config.write_text("model: {}\n", encoding="utf-8")
    _ = subprocess.run(("git", "add", "."), cwd=path, check=True)
    _ = subprocess.run(
        ("git", "commit", "-m", "fixture"),
        cwd=path,
        check=True,
        capture_output=True,
    )


def _install_claim_race_preflight(
    monkeypatch: pytest.MonkeyPatch,
    repository: Path,
    plan: ThreeWProducerPlan,
) -> None:
    def repository_root() -> Path:
        return repository

    def dataset(*_args: object, **_kwargs: object) -> object:
        return object()

    def dataset_digest(_root: Path) -> str:
        return "a" * 64

    def split_authority(
        *_args: object,
        **_kwargs: object,
    ) -> SimpleNamespace:
        return SimpleNamespace(producer=plan)

    monkeypatch.setattr(
        run_optuna_hpo,
        "canonical_repository_root",
        repository_root,
    )
    monkeypatch.setattr(run_optuna_hpo, "ThreeWDataset", dataset)
    monkeypatch.setattr(
        run_optuna_hpo,
        "dataset_config_sha256",
        dataset_digest,
    )
    monkeypatch.setattr(
        run_optuna_hpo,
        "build_three_w_split_authority",
        split_authority,
    )


def test_repository_identity_rejects_dirty_product_worktree(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    for arguments in (
        ("init",),
        ("config", "user.email", "qa@example.invalid"),
        ("config", "user.name", "R14 QA"),
    ):
        _ = subprocess.run(
            ("git", *arguments),
            cwd=repository,
            check=True,
            capture_output=True,
        )
    product = repository / "product.py"
    product.write_text("VALUE = 1\n", encoding="utf-8")
    _ = subprocess.run(
        ("git", "add", "product.py"),
        cwd=repository,
        check=True,
    )
    _ = subprocess.run(
        ("git", "commit", "-m", "fixture"),
        cwd=repository,
        check=True,
        capture_output=True,
    )
    evidence = repository / ".omo/evidence/probe.txt"
    evidence.parent.mkdir(parents=True)
    evidence.write_text("allowed\n", encoding="utf-8")
    assert len(capture_repository_identity(repository).source_commit) == 40
    product.write_text("VALUE = 2\n", encoding="utf-8")
    with pytest.raises(PredictionContractError) as raised:
        _ = capture_repository_identity(repository)
    assert raised.value.code == "repository_dirty"


def test_registered_material_and_arbitrary_hpo_cannot_mint_claim_sidecar(
    tmp_path: Path,
) -> None:
    probe = "\n".join(
        (
            "import json",
            "from pathlib import Path",
            "from offshore_dl.evaluation import three_w_hpo_publication",
            (
                "from offshore_dl.evaluation.three_w_campaign_registry "
                "import load_registered_model_class, load_three_w_protocol"
            ),
            (
                "from tests.test_3w_prediction_producers "
                "import _arbitrary_claim_source, _golden_material, _golden_plan"
            ),
            f"root = Path({str(tmp_path)!r})",
            "source = root / 'random_forest.json'",
            (
                "source.write_text(json.dumps(_arbitrary_claim_source(), "
                "allow_nan=False), encoding='utf-8')"
            ),
            "registered = load_registered_model_class('random_forest')",
            "material = _golden_material()",
            "plan = _golden_plan()",
            (
                "draft = three_w_hpo_publication.route_prediction_draft("
                "'random_forest', registered, plan, material)"
            ),
            (
                "receipt = three_w_hpo_publication.publish_prediction_sidecar("
                "root, load_three_w_protocol(), draft, source)"
            ),
            (
                "print(json.dumps({'origin': draft.origin, "
                "'promotable': draft.promotable, 'receipt': receipt.relative_path}))"
            ),
        )
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(REPOSITORY_ROOT), str(REPOSITORY_ROOT / "src"))
    )
    completed = subprocess.run(
        (sys.executable, "-c", probe),
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )
    assert completed.returncode != 0, completed.stdout
    assert "route_prediction_draft" in completed.stderr
    assert not (tmp_path / "prediction_artifacts").exists()


def test_effective_execution_snapshot_binds_runtime_and_final_kwargs() -> None:
    spec = campaign_member_specs()[0]
    config = load_merged_config(
        REPOSITORY_ROOT / "configs/base.yaml",
        REPOSITORY_ROOT / "configs/data/3w.yaml",
        REPOSITORY_ROOT / spec.config_relative_path,
    )
    OmegaConf.update(config, "training.batch_size", 17, merge=True)
    selected: JsonObject = {"n_estimators": 101}
    final: JsonObject = {
        "n_estimators": 101,
        "n_jobs": -1,
        "random_state": 42,
    }
    first = three_w_campaign_registry.build_effective_execution_snapshot(
        spec,
        config,
        selected,
        final,
        repository_root=REPOSITORY_ROOT,
    )
    OmegaConf.update(config, "training.batch_size", 19, merge=True)
    second = three_w_campaign_registry.build_effective_execution_snapshot(
        spec,
        config,
        selected,
        final,
        repository_root=REPOSITORY_ROOT,
    )
    third = three_w_campaign_registry.build_effective_execution_snapshot(
        spec,
        config,
        selected,
        {**final, "n_estimators": 103},
        repository_root=REPOSITORY_ROOT,
    )
    training = first.effective_config.get("training")
    assert is_json_object(training)
    assert training.get("batch_size") == 17
    assert first.selected_hpo_kwargs == selected
    assert first.final_model_kwargs == final
    assert len(first.snapshot_sha256) == 64
    assert first.snapshot_sha256 != second.snapshot_sha256
    assert second.snapshot_sha256 != third.snapshot_sha256


@pytest.mark.parametrize("drift_kind", ("dirty_source", "committed_config"))
def test_claim_route_rejects_repository_drift_after_preflight_without_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    drift_kind: str,
) -> None:
    repository = tmp_path / "repository"
    _initialize_race_repository(repository)
    output_root = tmp_path / "output"
    plan = _golden_plan()
    registered_class = load_registered_model_class("random_forest")

    _install_claim_race_preflight(monkeypatch, repository, plan)

    def drifted_result(*_args: object, **_kwargs: object) -> object:
        if drift_kind == "dirty_source":
            _ = (repository / "product.py").write_text(
                "VALUE = 2\n",
                encoding="utf-8",
            )
        else:
            config = repository / "configs/models/random_forest.yaml"
            _ = config.write_text("model:\n  changed: true\n", encoding="utf-8")
            _ = subprocess.run(("git", "add", "."), cwd=repository, check=True)
            _ = subprocess.run(
                ("git", "commit", "-m", "drift"),
                cwd=repository,
                check=True,
                capture_output=True,
            )
        assert registered_class is load_registered_model_class("random_forest")
        return _arbitrary_claim_source(), _golden_material()

    monkeypatch.setattr(run_optuna_hpo, "run_3w_rf_hpo", drifted_result)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "random_forest",
            "--campaign-id",
            "r15-race",
            "--output-dir",
            str(output_root),
            "--n-trials",
            "1",
            "--device",
            "cpu",
        ],
    )
    with pytest.raises(SystemExit) as raised:
        run_optuna_hpo.main()
    assert raised.value.code == 1
    campaign = output_root / "3w/r15-race"
    assert not (campaign / "random_forest.json").exists()
    assert not (campaign / "summary.json").exists()
    assert not (campaign / "prediction_artifacts").exists()


def test_claim_route_rechecks_repository_immediately_before_sidecar(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    _initialize_race_repository(repository)
    output_root = tmp_path / "output"
    plan = _golden_plan()
    registered_class = load_registered_model_class("random_forest")

    _install_claim_race_preflight(monkeypatch, repository, plan)

    def successful_result(*_args: object, **_kwargs: object) -> object:
        assert registered_class is load_registered_model_class("random_forest")
        return _arbitrary_claim_source(), _golden_material()

    def write_then_drift(
        path: Path,
        payload: JsonObject,
        *,
        publication: PendingJsonPublication | None = None,
    ) -> None:
        write_json_atomically(
            path,
            payload,
            publication=publication,
        )
        if payload.get("artifact_kind") == "hpo_model_result":
            _ = (repository / "product.py").write_text(
                "VALUE = 2\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(run_optuna_hpo, "run_3w_rf_hpo", successful_result)
    monkeypatch.setattr(run_optuna_hpo, "atomic_write_json", write_then_drift)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "random_forest",
            "--campaign-id",
            "r15-sidecar-race",
            "--output-dir",
            str(output_root),
            "--n-trials",
            "1",
            "--device",
            "cpu",
        ],
    )
    with pytest.raises(SystemExit) as raised:
        run_optuna_hpo.main()
    assert raised.value.code == 1
    campaign = output_root / "3w/r15-sidecar-race"
    assert not (campaign / "random_forest.json").exists()
    assert not (campaign / "summary.json").exists()
    assert not (campaign / "prediction_artifacts").exists()


def test_claim_route_rolls_back_witness_when_repository_drifts_before_sidecar(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    _initialize_race_repository(repository)
    output_root = tmp_path / "output"
    plan = _golden_plan()

    _install_claim_race_preflight(monkeypatch, repository, plan)

    def successful_result(*_args: object, **_kwargs: object) -> object:
        return _arbitrary_claim_source(), _golden_material()

    monkeypatch.setattr(
        run_optuna_hpo,
        "run_3w_rf_hpo",
        successful_result,
    )
    def write_then_drift(
        result_root: Path,
        relative_path: str,
        witness: ThreeWBenchmarkWitness,
    ) -> str:
        witness_sha256 = write_benchmark_witness(
            result_root,
            relative_path,
            witness,
        )
        _ = (repository / "product.py").write_text(
            "VALUE = 2\n",
            encoding="utf-8",
        )
        return witness_sha256

    monkeypatch.setattr(
        run_optuna_hpo,
        "write_benchmark_witness",
        write_then_drift,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "random_forest",
            "--campaign-id",
            "r15-witness-race",
            "--output-dir",
            str(output_root),
            "--n-trials",
            "1",
            "--device",
            "cpu",
        ],
    )
    with pytest.raises(SystemExit) as raised:
        run_optuna_hpo.main()
    assert raised.value.code == 1
    campaign = output_root / "3w/r15-witness-race"
    assert not (campaign / "random_forest.json").exists()
    assert not (campaign / "summary.json").exists()
    assert not (campaign / "prediction_artifacts").exists()


def test_claim_route_rechecks_repository_before_finalizing_hpo_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    _initialize_race_repository(repository)
    output_root = tmp_path / "output"
    plan = _golden_plan()

    _install_claim_race_preflight(monkeypatch, repository, plan)

    def successful_result(*_args: object, **_kwargs: object) -> object:
        return _arbitrary_claim_source(), _golden_material()

    def write_then_drift(
        result_root: Path,
        relative_path: str,
        evidence: OrdinaryThreeWPredictionEvidence,
    ) -> str:
        sidecar_sha256 = write_prediction_artifact(
            result_root,
            relative_path,
            evidence,
        )
        _ = (repository / "product.py").write_text(
            "VALUE = 2\n",
            encoding="utf-8",
        )
        return sidecar_sha256

    monkeypatch.setattr(
        run_optuna_hpo,
        "run_3w_rf_hpo",
        successful_result,
    )
    monkeypatch.setattr(
        run_optuna_hpo,
        "write_prediction_artifact",
        write_then_drift,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "random_forest",
            "--campaign-id",
            "r15-finalize-race",
            "--output-dir",
            str(output_root),
            "--n-trials",
            "1",
            "--device",
            "cpu",
        ],
    )
    with pytest.raises(SystemExit) as raised:
        run_optuna_hpo.main()
    assert raised.value.code == 1
    campaign = output_root / "3w/r15-finalize-race"
    assert not (campaign / "random_forest.json").exists()
    assert not (campaign / "summary.json").exists()
    assert not (campaign / "prediction_artifacts").exists()


def test_prediction_normalized_subset_has_typed_target_free_boundaries() -> None:
    class PredictionOnlyDataset:
        def prediction_item(
            self,
            index: int,
        ) -> tuple[torch.Tensor, ThreeWPredictionMetadata]:
            return torch.tensor([[float(index)]]), {
                "well_id": "WELL-1",
                "class_id": 0,
                "source_type": "real",
                "instance_id": "instance-1",
                "window_start": 0,
                "window_end": 1,
                "source_tree_kind": "processed",
                "source_relative_path": "0/instance-1.parquet",
            }

    class DoubleFeatures:
        def transform_tensor(self, features: torch.Tensor) -> torch.Tensor:
            return features * 2

    subset = PredictionNormalizedSubset(
        PredictionOnlyDataset(),
        [3],
        torch.tensor(1.0),
        torch.tensor(5.0),
        DoubleFeatures(),
    )
    features, metadata = subset[0]
    source = inspect.getsource(PredictionNormalizedSubset)
    assert torch.equal(features, torch.tensor([[1.0]]))
    assert metadata["instance_id"] == "instance-1"
    assert "Any" not in source
    assert "object" not in source


class _TinyIdentityDataset:
    source_tree_kind: SourceTreeKind = "processed"

    def __init__(self) -> None:
        self.target_reads: list[int] = []
        self.prediction_reads: list[int] = []

    def __len__(self) -> int:
        return 100

    def prediction_item(self, index: int) -> tuple[torch.Tensor, dict[str, object]]:
        self.prediction_reads.append(index)
        return torch.tensor([[float(index)]]), {"instance_id": f"instance-{index}"}

    def target_item(self, index: int) -> int:
        self.target_reads.append(index)
        return index % 10

    def sample_locator(self, index: int) -> ThreeWPrivateLocator:
        return ThreeWPrivateLocator(
            "processed",
            f"{index % 10}/WELL-{index:04d}.csv",
            "real",
            f"WELL-{index:04d}",
            0,
            720,
        )


def test_sample_identity_matches_normative_golden_vectors() -> None:
    locator = ThreeWPrivateLocator(
        "processed",
        "1/WELL-0001.csv",
        "real",
        "WELL-0001",
        0,
        720,
    )
    assert canonical_locator_bytes(locator).decode() == (
        '{"instance_id":"WELL-0001","schema_version":1,'
        '"source_relative_path":"1/WELL-0001.csv",'
        '"source_tree_kind":"processed","source_type":"real",'
        '"window_end":720,"window_start":0}'
    )
    assert locator_sha256(locator) == (
        "276b03458116c2de1ebdd1884617009f64d1059a4ba1b70a4afe6c5a0b66c920"
    )
    assert sample_id(locator) == 2840367587040608990
    raw = ThreeWPrivateLocator(
        "raw_fallback",
        locator.source_relative_path,
        locator.source_type,
        locator.instance_id,
        locator.window_start,
        locator.window_end,
    )
    assert locator_sha256(raw) == (
        "8cdc03a87186a7eb5f3eff5667b7689b5c11eefcde39a445124eabfb5c31cbd3"
    )
    assert sample_id(raw) == 926619645325518827


def test_identity_normalizes_unicode_and_rejects_unsafe_paths() -> None:
    assert normalize_source_relative_path("1\\WE\u0301LL.csv") == "1/WÉLL.csv"
    for unsafe in ("/1/WELL.csv", "./1/WELL.csv", "1/../WELL.csv", ""):
        with pytest.raises(PredictionContractError) as raised:
            _ = normalize_source_relative_path(unsafe)
        assert raised.value.code == "identity_path"


def test_nonclaim_dataset_preserves_cwd_relative_data_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    processed = tmp_path / "relative-data/processed/0"
    processed.mkdir(parents=True)
    pd.DataFrame({"sensor": (1.0, 2.0)}).to_parquet(
        processed / "sample.parquet"
    )
    config = OmegaConf.create(
        {
            "data": {
                "paths": {
                    "processed": "relative-data/processed",
                    "raw": "relative-data/raw",
                },
                "preprocessing": {
                    "window_size": 2,
                    "window_stride": 2,
                    "cache_in_memory": False,
                },
                "sensor_columns": ["sensor"],
                "n_classes": 1,
            }
        }
    )
    monkeypatch.chdir(tmp_path)
    dataset = datasets.ThreeWDataset(config)
    assert len(dataset) == 1
    assert dataset.sample_locator(0).source_relative_path == "0/sample.parquet"


def test_full_dataset_identity_collision_aborts() -> None:
    locators = (
        ThreeWPrivateLocator("processed", "0/A.csv", "real", "A", 0, 720),
        ThreeWPrivateLocator("processed", "0/B.csv", "real", "B", 0, 720),
    )
    with pytest.raises(PredictionContractError) as raised:
        _ = build_sample_identity_records(locators, lambda _locator: "1" * 64)
    assert raised.value.code == "identity_collision"


def test_fingerprint_algorithms_match_all_normative_golden_vectors() -> None:
    locator_digests = (
        "059770ac09e092a30dde1e1c379286cfc81371f34879d1b63b90e8091b65964d",
        "276b03458116c2de1ebdd1884617009f64d1059a4ba1b70a4afe6c5a0b66c920",
        "27de318834dcd32dcc3d205ae697b270904ed7afdb0ca762e73324e2c0dfd6ef",
        "b27b5fe308bdb591a4b6243f87c0dd0183717ecadc0c02a263385f55e7f01559",
        "c46ba5390429ff0fe0d5a1ab2e0d8cb480fb3afd112096f0236a9d7ee4b88505",
        "6e52a5520cac735d3e1a3e9a6bd0b99b2ace59741cfafff135e40dbefdabe951",
    )
    all_ids = (*TRAIN_IDS, *HELDOUT_IDS)
    dataset_payload: JsonObject = {
        "schema_version": 1,
        "source_tree_kind": "processed",
        "dataset_config_sha256": "0123456789abcdef" * 4,
        "samples": [
            {"sample_id": identifier, "locator_sha256": digest}
            for identifier, digest in zip(all_ids, locator_digests, strict=True)
        ],
    }
    witness = _golden_witness()
    split_payload: JsonObject = {
        "schema_version": 1,
        "dataset_fingerprint": DATASET_DIGEST,
        "seed": 42,
        "holdout": {"fraction": 0.2, "mode": "stratified_group"},
        "oof": {"folds": 5, "mode": "stratified_group"},
        "class_labels": list(CLASS_LABELS),
        "training_ids": list(TRAIN_IDS),
        "heldout_ids": list(HELDOUT_IDS),
        "fold_assignments": [
            {
                "fold_index": fold.fold_index,
                "training_ids": list(fold.training_ids),
                "validation_ids": list(fold.validation_ids),
            }
            for fold in witness.folds
        ],
    }
    mapping: list[JsonValue] = [
        {"label": label, "column": label} for label in CLASS_LABELS
    ]
    base: JsonObject = {
        "schema_version": 1,
        "dataset_fingerprint": DATASET_DIGEST,
        "split_fingerprint": SPLIT_DIGEST,
        "class_labels": list(CLASS_LABELS),
        "label_to_column": mapping,
    }
    oof: JsonObject = {
        **base,
        "partition": "oof",
        "rows": [
            {"sample_id": identifier, "target": target}
            for identifier, target in zip(TRAIN_IDS, range(5), strict=True)
        ],
    }
    test: JsonObject = {
        **base,
        "partition": "test",
        "rows": [{"sample_id": HELDOUT_IDS[0], "target": 5}],
    }
    assert dataset_fingerprint_from_payload(dataset_payload) == DATASET_DIGEST
    assert split_fingerprint_from_payload(split_payload) == SPLIT_DIGEST
    assert partition_alignment_from_payload(oof) == (
        "0bf6557a39ac6aeb565db610ebb3f333d4fabf0fc84c23dee68ec561ee86ba2c"
    )
    assert partition_alignment_from_payload(test) == (
        "f386ae296cc97626884d625c926fb9283995a2ec593fb00abfc5a8b77e8a864b"
    )


def test_route_owned_split_has_exact_oof_coverage_and_prediction_only_view() -> None:
    dataset = _TinyIdentityDataset()
    prepared = build_three_w_split_authority(
        dataset,
        load_three_w_protocol(),
        "a" * 64,
    )
    plan = prepared.producer
    validation_counts = Counter(
        index for fold in plan.folds for index in fold.validation_indices
    )
    assert set(plan.training_indices).isdisjoint(plan.heldout_indices)
    assert validation_counts == Counter({index: 1 for index in plan.training_indices})
    assert tuple(sorted(plan.witness.training_ids)) == plan.witness.training_ids
    assert tuple(sorted(plan.witness.heldout_ids)) == plan.witness.heldout_ids
    assert dataset.target_reads == list(range(len(dataset)))

    dataset.target_reads.clear()
    view = ThreeWPredictionOnlyView(
        dataset,
        plan.heldout_indices,
        plan.sample_ids_by_index,
    )
    observed = tuple(view[offset][1] for offset in range(len(view)))
    assert tuple(sorted(observed)) == plan.witness.heldout_ids
    assert dataset.target_reads == []


def test_feature_dataset_prediction_only_delays_and_caches_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingDataset:
        source_tree_kind: SourceTreeKind = "processed"
        n_vars: int = 2
        sensor_columns: tuple[str, ...] = ("a", "b")
        cfg: DictConfig = OmegaConf.create({})
        window_size: int = 2
        target_reads: list[int] = []

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            type(self).target_reads = []

        def __len__(self) -> int:
            return 2

        def prediction_item(self, index: int) -> tuple[torch.Tensor, dict[str, int]]:
            return torch.ones((2, 2)) * index, {"index": index}

        def target_item(self, index: int) -> int:
            type(self).target_reads.append(index)
            return index

        def sample_locator(self, index: int) -> ThreeWPrivateLocator:
            return ThreeWPrivateLocator(
                "processed", f"0/{index}.csv", "real", str(index), 0, 2
            )

        def get_metadata(self) -> dict[str, str]:
            return {"class": "RecordingDataset"}

    monkeypatch.setattr(datasets, "ThreeWDataset", RecordingDataset)
    def extract_features(
        values: NDArray[np.float64],
    ) -> NDArray[np.float32]:
        return np.asarray(values, dtype=np.float32)

    monkeypatch.setattr(
        "offshore_dl.data.feature_extractor.extract_window_features",
        extract_features,
    )
    dataset = datasets.ThreeWFeatureDataset("unused", prediction_only=True)
    _features, metadata = dataset.prediction_item(1)
    assert metadata == {"index": 1}
    assert RecordingDataset.target_reads == []
    assert dataset.target_item(1) == 1
    assert dataset.target_item(1) == 1
    assert RecordingDataset.target_reads == [1]


def test_registry_owns_exact_actual_classes_configs_and_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    specs = campaign_member_specs()
    assert tuple(spec.name for spec in specs) == (
        "random_forest",
        "convtimenet",
        "fkmad",
        "mambasl",
    )
    assert tuple(spec.model_identity for spec in specs) == (
        "sklearn.ensemble.RandomForestClassifier",
        "offshore_dl.models.convtimenet.ConvTimeNetModel",
        "offshore_dl.models.fkmad.FKMADModel",
        "offshore_dl.models.mambasl.MambaSLModel",
    )
    assert tuple(spec.source_identity for spec in specs) == (
        "sklearn.ensemble._forest.RandomForestClassifier",
        "offshore_dl.models.convtimenet.ConvTimeNetModel",
        "offshore_dl.models.fkmad.FKMADModel",
        "offshore_dl.models.mambasl.MambaSLModel",
    )
    random_forest_class = load_registered_model_class("random_forest")
    assert (
        f"{random_forest_class.__module__}.{random_forest_class.__qualname__}"
        == specs[0].source_identity
    )
    for spec in specs:
        first = executed_config_identity(spec)
        monkeypatch.chdir(tmp_path)
        second = executed_config_identity(spec)
        assert first == second
        assert tuple(item.relative_path for item in first.source_files) == (
            "configs/base.yaml",
            "configs/data/3w.yaml",
            spec.config_relative_path,
        )
        assert all(len(item.sha256) == 64 for item in first.source_files)
        assert len(first.effective_config_sha256) == 64

    protocol = load_three_w_protocol()
    assert tuple(member.name for member in protocol.members) == tuple(
        spec.name for spec in specs
    )
    assert tuple(member.artifact_path for member in protocol.members) == tuple(
        f"prediction_artifacts/{spec.name}.prediction.v2.json" for spec in specs
    )


def test_registered_members_are_exact_or_fail_closed() -> None:
    for spec in campaign_member_specs():
        try:
            model_class = load_registered_model_class(spec.name)
        except CampaignModelUnavailable as error:
            assert error.member_name == spec.name
        else:
            assert (
                f"{model_class.__module__}.{model_class.__qualname__}"
                == spec.source_identity
            )


def test_checked_in_hpo_search_spaces_and_architectures_are_cwd_independent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    before = {}
    for spec in campaign_member_specs():
        path = REPOSITORY_ROOT / spec.config_relative_path
        before[spec.name] = (
            run_optuna_hpo.model_search_space(str(path)),
            run_optuna_hpo.model_architecture(str(path)),
        )
    monkeypatch.chdir(tmp_path)
    after = {
        spec.name: (
            run_optuna_hpo.model_search_space(
                str(REPOSITORY_ROOT / spec.config_relative_path)
            ),
            run_optuna_hpo.model_architecture(
                str(REPOSITORY_ROOT / spec.config_relative_path)
            ),
        )
        for spec in campaign_member_specs()
    }
    assert after == before
    assert before["convtimenet"][1]["dropout"] == 0.1234
    assert before["random_forest"][0]["n_estimators"] == {
        "type": "int",
        "low": 100,
        "high": 1000,
    }
    for spec in campaign_member_specs()[1:]:
        config = load_merged_config(
            REPOSITORY_ROOT / "configs/base.yaml",
            REPOSITORY_ROOT / "configs/data/3w.yaml",
            REPOSITORY_ROOT / spec.config_relative_path,
        )
        kwargs = run_optuna_hpo.claim_three_w_model_kwargs(
            config,
            n_vars=27,
            window_size=14,
        )
        assert {
            key: kwargs[key]
            for key in before[spec.name][1]
        } == before[spec.name][1]
        assert kwargs["lr"] == config.model.training.lr
        assert kwargs["weight_decay"] == config.model.training.weight_decay
        assert config.model.training.scheduler == "cosine"


def test_rf_absent_classes_expand_to_exact_declared_columns() -> None:
    expanded = expand_probability_columns(
        ((0.75, 0.25), (0.1, 0.9)),
        (0, 2),
    )
    assert expanded[0] == (0.75, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert expanded[1] == (0.1, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_deep_prediction_export_rejects_missing_class_columns() -> None:
    plan = _golden_plan()
    fold_results = [
        {
            "validation_indices": np.asarray(
                fold.validation_indices,
                dtype=np.int64,
            ),
            "validation_targets": np.asarray((fold.fold_index,), dtype=np.int64),
            "validation_probabilities": np.full((1, 9), 1.0 / 9),
        }
        for fold in plan.folds
    ]
    with pytest.raises(PredictionContractError) as raised:
        _ = ExperimentRunner._three_w_prediction_material(
            plan,
            fold_results,
            [len(TRAIN_IDS)],
            np.full((1, 10), 0.1),
            np.asarray((5,), dtype=np.int64),
        )
    assert raised.value.code == "probability_width"


def test_unregistered_model_override_cannot_create_promotable_draft() -> None:
    assert load_registered_model_class("random_forest") is not None
    assert not hasattr(three_w_hpo_publication, "route_prediction_draft")
    assert not hasattr(three_w_hpo_publication, "publish_prediction_sidecar")


def test_synthetic_recording_draft_cannot_publish_claim_output(
    tmp_path: Path,
) -> None:
    witness = _golden_witness()
    folds = tuple(
        sorted_fold_prediction(
            fold.fold_index,
            fold.validation_ids,
            (fold.fold_index,),
            (_one_hot(fold.fold_index),),
            CLASS_LABELS,
        )
        for fold in witness.folds
    )
    heldout, targets = sorted_heldout_prediction_with_targets(
        witness.heldout_ids,
        (5,),
        (_one_hot(5),),
        CLASS_LABELS,
    )
    source_path = tmp_path / "random_forest.json"
    source_payload = _arbitrary_claim_source()
    _ = source_path.write_text(
        json.dumps(source_payload, allow_nan=False),
        encoding="utf-8",
    )
    snapshot = parse_effective_execution(source_payload.get("effective_execution"))
    draft = build_synthetic_prediction_draft(
        "random_forest",
        "recording.synthetic.RandomForest",
        witness,
        snapshot,
        folds,
        heldout,
        targets,
    )
    protocol = load_three_w_protocol()
    witness_sha256 = write_benchmark_witness(
        tmp_path,
        protocol.witness_path,
        witness,
    )
    selection = build_selection_receipt(
        SummaryArtifact(
            "random_forest",
            "3w",
            tmp_path / protocol.receipt_path,
            source_path,
        )
    )
    evidence = finalize_synthetic_prediction_evidence(
        draft,
        selection,
        selection.source_commit,
        witness_sha256,
    )
    _ = write_prediction_artifact(
        tmp_path,
        protocol.members[0].artifact_path,
        evidence,
    )
    observed, _sha256 = load_prediction_artifact(
        tmp_path / protocol.members[0].artifact_path
    )
    assert observed.execution_kind == "synthetic_qa"
    assert observed.claim_grade is False
    assert observed.promotable is False
    assert not hasattr(three_w_hpo_publication, "publish_prediction_sidecar")


def test_unavailable_member_fails_before_dataset_read_or_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    reads: list[str] = []

    def unavailable(name: str) -> type[object]:
        reads.append(f"registry:{name}")
        raise CampaignModelUnavailable(name, "forced unavailable")

    def forbidden_dataset(*_args: object, **_kwargs: object) -> object:
        reads.append("dataset")
        raise AssertionError("dataset must not open before complete preflight")

    output_root = tmp_path / "out"
    monkeypatch.setattr(run_optuna_hpo, "load_registered_model_class", unavailable)
    monkeypatch.setattr(run_optuna_hpo, "ThreeWDataset", forbidden_dataset)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "fkmad",
            "--campaign-id",
            "r14-preflight",
            "--output-dir",
            str(output_root),
            "--n-trials",
            "1",
            "--device",
            "cpu",
        ],
    )
    with pytest.raises(CampaignModelUnavailable):
        run_optuna_hpo.main()
    assert reads == ["registry:fkmad"]
    assert not output_root.exists()
