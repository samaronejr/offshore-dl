from __future__ import annotations

from pathlib import Path

from offshore_dl.evaluation import ensemble_runtime, three_w_delayed_targets
from offshore_dl.evaluation.prediction_artifact_io import write_ensemble_evaluation
from offshore_dl.evaluation.three_w_campaign_registry import load_three_w_protocol
from offshore_dl.evaluation.three_w_ensemble_loader import load_claim_ensemble
from offshore_dl.evaluation.three_w_prediction_contract import (
    DelayedTargets,
    EnsembleEvaluation,
    EnsembleInputs,
    LoadedEnsembleClaim,
    ThreeWEnsembleProtocol,
    fail_contract,
)
from offshore_dl.evaluation.three_w_split_authority import PreparedThreeWSplit


def _load_canonical_three_w_authority(
    protocol: ThreeWEnsembleProtocol,
) -> PreparedThreeWSplit:
    from offshore_dl.data.datasets import ThreeWDataset
    from offshore_dl.evaluation.three_w_campaign_registry import (
        canonical_repository_root,
        dataset_config_sha256,
    )
    from offshore_dl.evaluation.three_w_split_authority import (
        build_three_w_split_authority,
    )

    root = canonical_repository_root()
    dataset = ThreeWDataset(
        root / "configs/data/3w.yaml",
        base_config=root / "configs/base.yaml",
        cache_in_memory=False,
    )
    return build_three_w_split_authority(
        dataset,
        protocol,
        dataset_config_sha256(root),
    )


def run_loaded_claim_pipeline(
    loaded: LoadedEnsembleClaim,
    manifest_path: Path,
    output_path: Path,
) -> EnsembleEvaluation:
    prediction_run = ensemble_runtime.compute_ensemble_probabilities(loaded.inputs)
    targets = three_w_delayed_targets.decode_delayed_targets(loaded.delayed_targets)
    protocol = load_three_w_protocol(manifest_path)
    canonical = _load_canonical_three_w_authority(protocol)
    if canonical.producer.witness != loaded.witness:
        fail_contract("canonical_witness", "witness", "canonical data differs")
    if (
        canonical.evaluator.identities != loaded.inputs.heldout_ids
        or canonical.evaluator.targets != targets
    ):
        fail_contract("canonical_targets", "targets", "canonical data differs")
    evaluation = ensemble_runtime.evaluate_ensemble_probabilities(
        loaded.inputs,
        prediction_run,
        targets,
        "actual",
        loaded.witness_sha256,
    )
    _ = write_ensemble_evaluation(output_path, evaluation)
    return evaluation


def run_claim_pipeline(
    manifest_path: Path,
    result_root: Path,
    witness_path: Path,
    output_path: Path,
) -> EnsembleEvaluation:
    loaded = load_claim_ensemble(manifest_path, result_root, witness_path)
    return run_loaded_claim_pipeline(loaded, manifest_path, output_path)


def run_nonclaim_pipeline(
    inputs: EnsembleInputs,
    delayed_targets: DelayedTargets,
    witness_sha256: str,
) -> EnsembleEvaluation:
    prediction_run = ensemble_runtime.compute_ensemble_probabilities(inputs)
    targets = three_w_delayed_targets.decode_delayed_targets(delayed_targets)
    return ensemble_runtime.evaluate_ensemble_probabilities(
        inputs,
        prediction_run,
        targets,
        "synthetic_qa",
        witness_sha256,
    )
