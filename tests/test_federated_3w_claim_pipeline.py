from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest

from offshore_dl.campaigns.stage1_federated_claim import load_federated_claim
from offshore_dl.campaigns.stage1_hpo_authority import load_federated_campaign
from offshore_dl.evaluation import three_w_claim_pipeline, three_w_delayed_targets
from offshore_dl.evaluation.three_w_prediction_contract import (
    PredictionContractError,
    ThreeWEnsembleProtocol,
)
from offshore_dl.evaluation.three_w_split_authority import (
    PreparedThreeWSplit,
    ThreeWEvaluationAuthority,
    ThreeWProducerPlan,
)
from tests.stage1_hpo_federation_fixtures import (
    build_federated_fixture,
    rewrite_manifest,
)

PROTOCOL = Path(__file__).resolve().parents[1] / "configs/ensembles/3w_stacking.yaml"
ClaimDrift = Literal["witness", "target", "member"]


def test_multi_root_claim_resolves_four_sidecars_without_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: four immutable prediction sidecars under four distinct source roots.
    manifest_path, _ = build_federated_fixture(tmp_path)
    campaign = load_federated_campaign(manifest_path)
    source_bytes = {
        path: path.read_bytes()
        for path in tmp_path.glob("source-*/**/*")
        if path.is_file()
    }
    loaded = load_federated_claim(campaign, PROTOCOL)
    canonical = PreparedThreeWSplit(
        ThreeWProducerPlan(loaded.witness, (), (), (), (), (), ()),
        ThreeWEvaluationAuthority(
            loaded.inputs.heldout_ids,
            three_w_delayed_targets.decode_delayed_targets(loaded.delayed_targets),
        ),
    )

    def canonical_authority(_protocol: ThreeWEnsembleProtocol) -> PreparedThreeWSplit:
        return canonical

    monkeypatch.setattr(
        three_w_claim_pipeline,
        "_load_canonical_three_w_authority",
        canonical_authority,
    )
    output = tmp_path / "derived/ensemble.json"

    # When: the existing claim evaluation sequence consumes the loaded claim.
    evaluation = three_w_claim_pipeline.run_loaded_claim_pipeline(
        loaded,
        PROTOCOL,
        output,
    )

    # Then: exactly four roots were consumed and none was copied or changed.
    assert evaluation.execution_kind == "actual"
    assert tuple(member.name for member in evaluation.members) == (
        "random_forest",
        "convtimenet",
        "fkmad",
        "mambasl",
    )
    assert output.is_file()
    assert {path: path.read_bytes() for path in source_bytes} == source_bytes


@pytest.mark.parametrize("drift", ("witness", "target", "member"))
def test_multi_root_claim_rejects_witness_target_or_member_drift_before_output(
    tmp_path: Path,
    drift: ClaimDrift,
) -> None:
    # Given: a validated manifest whose prediction evidence is changed afterward.
    manifest_path, manifest = build_federated_fixture(tmp_path)
    campaign = load_federated_campaign(manifest_path)
    reference = next(ref for ref in campaign.artifacts if ref.model == "mambasl")
    assert reference.prediction is not None
    sidecar = reference.prediction.sidecar.path
    content = sidecar.read_bytes()
    old, new = {
        "witness": (b'"witness_sha256":"', b'"witness_sha256":"0'),
        "target": (b'"targets_sha256":"', b'"targets_sha256":"0'),
        "member": (b'"member_name":"mambasl"', b'"member_name":"fkmad"'),
    }[drift]
    _ = sidecar.write_bytes(content.replace(old, new))
    output = tmp_path / "derived/ensemble.json"

    # When/Then: live hash revalidation fails before publication.
    with pytest.raises(PredictionContractError):
        _ = load_federated_claim(campaign, PROTOCOL)
    assert not output.exists()
    rewrite_manifest(manifest_path, manifest)


def test_multi_root_claim_rejects_missing_sidecar_before_output(tmp_path: Path) -> None:
    # Given: a sidecar disappears after campaign validation.
    manifest_path, _ = build_federated_fixture(tmp_path)
    campaign = load_federated_campaign(manifest_path)
    reference = next(ref for ref in campaign.artifacts if ref.model == "fkmad")
    assert reference.prediction is not None
    reference.prediction.sidecar.path.unlink()
    output = tmp_path / "derived/ensemble.json"

    # When/Then: publication never starts.
    with pytest.raises(PredictionContractError):
        _ = load_federated_claim(campaign, PROTOCOL)
    assert not output.exists()
