"""Feature-variant dataset dimension for the 3W HPO driver (stage2 task 5).

The ``--feature-variant`` CLI option selects the 3W data config and the
matching dataset class. ``standard`` must reproduce the pre-flag behaviour
byte-for-byte at the resolved-config digest; the selected data-config SHA-256
is scientific identity and enters the run's identity payload exactly as the
grant's ``config_sha256.3w`` pin does today.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TypedDict

import pytest
from omegaconf import OmegaConf

from offshore_dl.campaigns.pin_conventions import digest_of_text
from offshore_dl.data import datasets as datasets_module
from offshore_dl.data.feature_cache import FeatureCacheError
from offshore_dl.evaluation.three_w_effective_execution import config_source_identity
from offshore_dl.training.hpo_summary_publication import _OPERATIONAL_FIELDS
from offshore_dl.training.stage1_claim_contract import Stage1ClaimError
from offshore_dl.training.stage1_final_phase import FinalEvaluationInput
from scripts import run_optuna_hpo as cli
from tests.stage1_final_resume_support import final_input, seed
from tests.stage1_fixture.fixture import SCIENTIFIC_PROJECTION_EXCLUDED_KEYS
from tests.subprocess_isolation import isolated_in_subprocess

ROOT = Path(__file__).resolve().parents[1]

# Non-regression anchor: resolved-config digest the unmodified driver produces
# for `--models lstm` (non-governed recipe) WITHOUT --feature-variant, captured
# on the pre-change tree via _load_3w_trial_config + digest_of_text.
BASELINE_RESOLVED_CONFIG_SHA256 = (
    "sha256:d9b4f76242c78bf62dbca930561e2de3c72e49907059f4be2201d646bb2ecf4e"
)
STANDARD_DATA_CONFIG_SHA256 = (
    "450666eabb03c2ccb091efbf7292d927ff834d84fd828635a9ad84511d52bb34"
)
WAVELET_DATA_CONFIG_SHA256 = (
    "c93bfeefb8459dfe73b11013a966c8a7e43ee8e669d6b82cdc1bdd31fd4e217b"
)


def _segment_arguments(root: Path, *extra: str) -> list[str]:
    return [
        "run_optuna_hpo.py", "--dataset", "3w", "--models", "lstm",
        "--stage1-segmented", "--campaign-root", str(root),
        "--segment-walltime-seconds", "86400", "--max-segments", "2",
        "--device", "cpu", "--final-eval", "--no-summary", *extra,
    ]


class _CapturedSegment(TypedDict):
    paths: tuple[str, ...]
    governed: bool
    segment: object
    kwargs: dict[str, object]


def _capture_segment(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> _CapturedSegment:
    captured: dict[str, object] = {}
    real_load = cli._load_3w_trial_config

    def recording_load(paths: tuple[str, ...], device: str, *, governed: bool):
        captured["paths"] = tuple(paths)
        captured["governed"] = governed
        return real_load(paths, device, governed=governed)

    def dispatch(*args: object, segment: object = None, **kwargs: object) -> None:
        captured["segment"] = segment
        captured["kwargs"] = kwargs
        raise Stage1ClaimError("checkpoint_identity", "stop before training")

    monkeypatch.setattr(cli, "_load_3w_trial_config", recording_load)
    monkeypatch.setattr(cli, "run_3w_hpo", dispatch)
    monkeypatch.setattr(cli, "REQUIRED_MEMBER_NAMES", ())
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        cli.main()
    paths, governed, kwargs = captured["paths"], captured["governed"], captured["kwargs"]
    assert isinstance(paths, tuple) and all(isinstance(path, str) for path in paths)
    assert isinstance(governed, bool)
    assert isinstance(kwargs, dict) and all(isinstance(key, str) for key in kwargs)
    return {
        "paths": paths,
        "governed": governed,
        "segment": captured["segment"],
        "kwargs": kwargs,
    }


def _resolved_digest(paths: tuple[str, ...], governed: bool) -> str:
    cfg = cli._load_3w_trial_config(paths, "cpu", governed=governed)
    return digest_of_text(OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True))


def test_standard_flag_resolved_digest_matches_no_flag_and_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    flagged = _capture_segment(
        monkeypatch,
        _segment_arguments(tmp_path / "flagged", "--feature-variant", "standard"),
    )
    plain = _capture_segment(
        monkeypatch, _segment_arguments(tmp_path / "plain")
    )
    assert flagged["paths"] == plain["paths"] == (
        "configs/base.yaml",
        "configs/data/3w.yaml",
        "configs/models/lstm.yaml",
    )
    flagged_digest = _resolved_digest(flagged["paths"], flagged["governed"])
    plain_digest = _resolved_digest(plain["paths"], plain["governed"])
    assert flagged_digest == plain_digest == BASELINE_RESOLVED_CONFIG_SHA256
    assert flagged["kwargs"].get("feature_variant", "standard") == "standard"


@pytest.mark.parametrize(
    ("variant", "config_rel", "dataset_name"),
    [
        ("standard", "configs/data/3w.yaml", "ThreeWFeatureDataset"),
        ("wavelet", "configs/data/3w_wavelet.yaml", "ThreeWWaveletDataset"),
        ("physics", "configs/data/3w_physics.yaml", "ThreeWPhysicsDataset"),
    ],
)
def test_variant_resolves_config_and_dataset(
    variant: str, config_rel: str, dataset_name: str
) -> None:
    dataset_cls, resolved_rel = cli._resolve_3w_feature_variant(variant)
    assert resolved_rel == config_rel
    assert dataset_cls is getattr(datasets_module, dataset_name)
    assert (ROOT / resolved_rel).is_file()


def test_wavelet_and_physics_digests_differ_from_standard_and_each_other(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    expected_config = {
        "standard": "configs/data/3w.yaml",
        "wavelet": "configs/data/3w_wavelet.yaml",
        "physics": "configs/data/3w_physics.yaml",
    }
    digests: dict[str, str] = {}
    for variant in ("standard", "wavelet", "physics"):
        captured = _capture_segment(
            monkeypatch,
            _segment_arguments(
                tmp_path / variant, "--feature-variant", variant
            ),
        )
        assert captured["paths"][1] == expected_config[variant]
        # The standard variant keeps the pre-flag call signature: no kwarg.
        assert captured["kwargs"].get("feature_variant", "standard") == variant
        digests[variant] = _resolved_digest(captured["paths"], captured["governed"])
    assert digests["standard"] == BASELINE_RESOLVED_CONFIG_SHA256
    assert len(set(digests.values())) == 3


# run_stage1_final_phase performs real model work (torch CUDA/autograd init);
# isolate so forked children (m4 smoke) stay clean. See tests/subprocess_isolation.py.
@isolated_in_subprocess
def test_data_config_sha256_enters_run_identity_payload(tmp_path: Path) -> None:
    seed()
    base = final_input(tmp_path / "run")
    evaluation = base.evaluation
    assert isinstance(evaluation, FinalEvaluationInput)
    source = config_source_identity(ROOT, "configs/data/3w_wavelet.yaml")
    evaluation = replace(
        evaluation,
        feature_variant="wavelet",
        data_config_sha256=source.sha256,
    )
    result = cli.run_stage1_final_phase(replace(base, evaluation=evaluation))
    payload = result.result
    assert payload["feature_variant"] == "wavelet"
    assert payload["data_config_sha256"] == source.sha256
    assert source.sha256 == WAVELET_DATA_CONFIG_SHA256


@isolated_in_subprocess
def test_identity_fields_absent_when_variant_not_supplied(tmp_path: Path) -> None:
    seed()
    result = cli.run_stage1_final_phase(final_input(tmp_path / "run"))
    assert "feature_variant" not in result.result
    assert "data_config_sha256" not in result.result


def test_multiscale_refuses_with_typed_error_when_config_absent() -> None:
    assert not (ROOT / "configs/data/3w_multiscale.yaml").exists()
    with pytest.raises(FeatureCacheError, match="multiscale"):
        cli._resolve_3w_feature_variant("multiscale")


def test_multiscale_cli_refusal_records_failed_receipt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        _segment_arguments(tmp_path, "--feature-variant", "multiscale"),
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code != 0
    (receipt,) = (tmp_path / "receipts").glob("segment-*.json")
    payload = json.loads(receipt.read_text())
    assert payload["disposition"] == "FAILED"
    assert "multiscale" in payload["error"]


def test_invalid_variant_rejected_by_argparse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        sys, "argv", _segment_arguments(tmp_path, "--feature-variant", "bogus")
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_feature_variant_rejected_for_non_3w_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py", "--dataset", "ganymede", "--models", "lstm",
            "--feature-variant", "wavelet", "--output-dir", str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_governed_member_refuses_nonstandard_variant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The split authority binds configs/data/3w.yaml; a governed member on a
    # non-standard feature set would record a standard dataset fingerprint.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py", "--dataset", "3w", "--models", "fkmad",
            "--feature-variant", "wavelet", "--device", "cpu",
            "--output-dir", str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


# cli.run_3w_hpo initializes torch runtime state even when the dataset loader
# is stubbed; isolate so forked children (m4 smoke) stay clean.
@isolated_in_subprocess
def test_run_3w_hpo_threads_variant_to_dataset_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    def loader(**kwargs: object) -> None:
        captured.update(kwargs)
        raise Stage1ClaimError("checkpoint_identity", "stop at dataset load")

    monkeypatch.setattr(cli, "_load_3w_feature_dataset_for_hpo", loader)
    monkeypatch.setattr(
        cli,
        "_get_3w_models",
        lambda: {
            "convtran": {
                "class": object,
                "config": "configs/models/convtran.yaml",
                "kwargs": {},
            }
        },
    )
    with pytest.raises(Stage1ClaimError):
        cli.run_3w_hpo(
            "convtran",
            1,
            "cpu",
            storage_dir=tmp_path / "optuna",
            feature_variant="wavelet",
        )
    assert captured == {"feature_variant": "wavelet"}


@isolated_in_subprocess
def test_run_3w_hpo_standard_variant_calls_loader_identically(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    def loader(**kwargs: object) -> None:
        captured.update(kwargs)
        raise Stage1ClaimError("checkpoint_identity", "stop at dataset load")

    monkeypatch.setattr(cli, "_load_3w_feature_dataset_for_hpo", loader)
    monkeypatch.setattr(
        cli,
        "_get_3w_models",
        lambda: {
            "convtran": {
                "class": object,
                "config": "configs/models/convtran.yaml",
                "kwargs": {},
            }
        },
    )
    with pytest.raises(Stage1ClaimError):
        cli.run_3w_hpo("convtran", 1, "cpu", storage_dir=tmp_path / "optuna")
    assert captured == {}
    with pytest.raises(Stage1ClaimError):
        cli.run_3w_hpo(
            "convtran",
            1,
            "cpu",
            storage_dir=tmp_path / "optuna2",
            feature_variant="standard",
        )
    assert captured == {}


def test_data_config_pin_binds_content_not_path(tmp_path: Path) -> None:
    rel = "configs/data/3w_wavelet.yaml"
    original = config_source_identity(ROOT, rel)
    swapped_root = tmp_path / "repo"
    (swapped_root / "configs/data").mkdir(parents=True)
    (swapped_root / rel).write_bytes(
        (ROOT / rel).read_bytes() + b"\n# content swap probe\n"
    )
    swapped = config_source_identity(swapped_root, rel)
    assert swapped.relative_path == original.relative_path
    assert swapped.sha256 != original.sha256
    assert swapped.sha256 == hashlib.sha256(
        (swapped_root / rel).read_bytes()
    ).hexdigest()


def test_feature_variant_is_scientific_not_operational() -> None:
    assert "feature_variant" not in _OPERATIONAL_FIELDS
    assert not any(
        fnmatchcase("feature_variant", pattern)
        for pattern in SCIENTIFIC_PROJECTION_EXCLUDED_KEYS
    )
    assert not any(
        fnmatchcase("data_config_sha256", pattern)
        for pattern in SCIENTIFIC_PROJECTION_EXCLUDED_KEYS
    )
