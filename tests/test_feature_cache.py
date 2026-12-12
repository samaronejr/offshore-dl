"""Acceptance tests for the verified one-time 3W feature cache.

Two cache outcomes are exercised side by side and must stay distinguishable:

- integrity failure -> ``load_cached`` returns ``None`` (recoverable MISS; the
  caller recomputes and proceeds);
- authorization mismatch -> ``assert_cache_authorized`` raises
  ``FeatureCacheAuthorizationError`` (fatal REFUSAL before any science).

The synthetic cases run on a small CPU-deterministic parquet tree written under
``tmp_path``; they make no real-data claim. The bit-identity cases run against
the wired, read-only real 3W tree on a bounded subset (``instance_limit=1``).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Event, current_thread

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from offshore_dl.data.feature_cache import (
    FeatureCacheAuthorizationError,
    FeatureCacheError,
    FeatureCacheIntegrityError,
    assert_cache_authorized,
    authorized_key,
    build_cache,
    compute_variant_arrays,
    load_cached,
    variant_spec,
)
from offshore_dl.data.missingness import add_missingness_indicators
from offshore_dl.evaluation.scalar_metric import JsonObject, is_json_object
from offshore_dl.utils.config import load_merged_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = PROJECT_ROOT / "configs/base.yaml"

# Synthetic fixture: CPU-deterministic, no real-data claim. Two sensor columns
# and a 24-step window keep every case fast while exercising the real
# ThreeWDataset -> profiled features -> descriptor extraction path.
SYNTHETIC_SENSORS = ("P-PDG", "T-TPT")
SYNTHETIC_ROWS = 480
SYNTHETIC_WINDOW = 24
SYNTHETIC_STRIDE = 12

_FORBIDDEN_ARTIFACT = re.compile(
    r"imput|scal|class.?weight|normaliz|\.pkl|\.pickle|\.joblib",
    re.IGNORECASE,
)


def _synthetic_tree(tmp_path: Path) -> Path:
    """Write a deterministic 2-class synthetic processed tree."""
    processed = tmp_path / "processed" / "3w"
    rng = np.random.RandomState(42)
    for class_id in (0, 1):
        for instance in range(2):
            values = rng.normal(
                loc=class_id * 5.0,
                scale=1.0 + 0.1 * instance,
                size=(SYNTHETIC_ROWS, len(SYNTHETIC_SENSORS)),
            )
            frame = pd.DataFrame(values, columns=pd.Index(SYNTHETIC_SENSORS))
            frame["class"] = float(class_id)
            frame = add_missingness_indicators(
                frame, expected_columns=list(SYNTHETIC_SENSORS)
            )
            path = processed / str(class_id) / f"SIMULATED_{instance:05d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)
    return processed


def _synthetic_config(tmp_path: Path, *, data_config: str = "3w.yaml"):
    """Merged DictConfig bound to the synthetic tree (absolute paths)."""
    _synthetic_tree(tmp_path)
    cfg = load_merged_config(BASE_CONFIG, PROJECT_ROOT / "configs/data" / data_config)
    OmegaConf.update(cfg, "data.paths.raw", str(tmp_path / "raw" / "3w"))
    OmegaConf.update(cfg, "data.paths.processed", str(tmp_path / "processed" / "3w"))
    OmegaConf.update(cfg, "data.sensor_columns", list(SYNTHETIC_SENSORS))
    OmegaConf.update(cfg, "data.n_classes", 2)
    OmegaConf.update(cfg, "data.preprocessing.window_size", SYNTHETIC_WINDOW)
    OmegaConf.update(cfg, "data.preprocessing.window_stride", SYNTHETIC_STRIDE)
    OmegaConf.update(cfg, "data.preprocessing.cache_in_memory", False)
    if data_config == "3w_wavelet.yaml":
        OmegaConf.update(cfg, "data.preprocessing.wavelet_scales", [2, 4])
    return cfg


def _fresh_arrays(variant: str, cfg) -> tuple[np.ndarray, np.ndarray, list[JsonObject]]:
    """Recompute the per-window arrays through the real dataset classes."""
    arrays = compute_variant_arrays(variant, config=cfg)
    return arrays.features, arrays.labels, list(arrays.metadata)


def _dataset_for(variant: str, config, instance_limit: int | None = None):
    """Instantiate the variant's real dataset class the way the driver does."""
    from offshore_dl.data import datasets

    spec = variant_spec(variant)
    factory = getattr(datasets, spec.dataset)
    kwargs = dict(spec.dataset_kwargs)
    kwargs["cache_in_memory"] = False
    if instance_limit is not None:
        kwargs["max_instances_per_class"] = instance_limit
    if isinstance(config, Path):
        return factory(config, base_config=BASE_CONFIG, **kwargs)
    return factory(config, **kwargs)


def _build_synthetic(
    tmp_path: Path,
    variant: str = "standard",
    *,
    data_config: str = "3w.yaml",
    cache_name: str = "cache",
    config=None,
):
    cfg = config if config is not None else _synthetic_config(
        tmp_path, data_config=data_config
    )
    root = tmp_path / cache_name
    result = build_cache(variant, root, config=cfg)
    return cfg, root, result


def _tamper_manifest(cache_dir: Path, mutate) -> None:
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    mutate(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2))


def _flip_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))


def _tree_snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {
        p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _run_build_subprocess(
    cfg_path: Path,
    root: Path,
    variant: str,
    *,
    stop_after: str,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    env["OFFSHORE_DL_FEATURE_CACHE_STOP_AFTER"] = stop_after
    code = (
        "from pathlib import Path;"
        "from omegaconf import OmegaConf;"
        "from offshore_dl.data.feature_cache import build_cache;"
        "build_cache("
        f"{variant!r}, Path({str(root)!r}), config=OmegaConf.load({str(cfg_path)!r}))"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )


class TestSyntheticRoundTrip:
    """Round-trip and integrity behaviour on the synthetic fixture."""

    def test_round_trip_bit_identical(self, tmp_path: Path) -> None:
        cfg, root, result = _build_synthetic(tmp_path)
        fresh_features, fresh_labels, fresh_meta = _fresh_arrays("standard", cfg)

        loaded = load_cached("standard", root)

        assert loaded is not None
        assert loaded.key == result.key
        assert np.array_equal(loaded.features, fresh_features)
        assert np.array_equal(loaded.labels, fresh_labels)
        assert loaded.metadata == tuple(fresh_meta)
        # Raw-byte identity, not just value equality.
        assert hashlib.sha256(loaded.features.tobytes()).hexdigest() == (
            hashlib.sha256(fresh_features.tobytes()).hexdigest()
        )
        assert hashlib.sha256(loaded.labels.tobytes()).hexdigest() == (
            hashlib.sha256(fresh_labels.tobytes()).hexdigest()
        )

    def test_manifest_records_components_and_key_inputs(self, tmp_path: Path) -> None:
        cfg, _root, result = _build_synthetic(tmp_path)
        manifest = json.loads((result.cache_dir / "manifest.json").read_text())

        assert manifest["schema"] == "offshore_dl.feature_cache"
        assert manifest["schema_version"] == 1
        assert manifest["cache_key"] == result.key
        assert manifest["feature_variant"] == "standard"
        inputs = manifest["key_inputs"]
        for field in (
            "dataset_config_sha256",
            "source_tree",
            "software_identity",
            "feature_variant",
            "instance_limit",
        ):
            assert field in inputs
        assert inputs["feature_variant"] == "standard"
        assert re.fullmatch(r"[0-9a-f]{64}", inputs["dataset_config_sha256"])
        assert re.fullmatch(r"[0-9a-f]{64}", inputs["source_tree"])
        assert re.fullmatch(r"[0-9a-f]{64}", inputs["software_identity"])

        components = manifest["components"]
        assert set(components) == {"features", "labels", "metadata"}
        n = len(_fresh_arrays("standard", cfg)[0])
        assert components["features"]["rows"] == n
        assert components["features"]["dtype"] == "float32"
        assert components["features"]["shape"][0] == n
        assert components["labels"]["rows"] == n
        assert components["metadata"]["rows"] == n
        for entry in components.values():
            filename = entry["file"]
            payload = (result.cache_dir / filename).read_bytes()
            assert entry["size"] == len(payload)
            assert entry["sha256"] == hashlib.sha256(payload).hexdigest()
            assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])

    def test_latest_pointer_names_key(self, tmp_path: Path) -> None:
        _cfg, root, result = _build_synthetic(tmp_path)
        latest = json.loads((root / "standard" / "LATEST.json").read_text())
        assert latest["cache_key"] == result.key
        assert latest["feature_variant"] == "standard"
        assert (root / "standard" / result.key).is_dir()


class TestIntegrityPath:
    """Case (b)/(c): integrity failures are recoverable MISSes, never partial."""

    @pytest.mark.parametrize(
        "component_file", ["features.npy", "labels.npy", "metadata.json"]
    )
    def test_flipped_byte_returns_none_and_recomputes(
        self, tmp_path: Path, component_file: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        cfg, root, result = _build_synthetic(tmp_path)
        _flip_byte(result.cache_dir / component_file)

        failures: list[str] = []
        with caplog.at_level("WARNING"):
            loaded = load_cached("standard", root, on_integrity_failure=failures.append)

        assert loaded is None
        assert failures == [component_file]
        assert component_file in caplog.text
        # The caller recomputes and proceeds to a correct result, end to end.
        fresh_features, fresh_labels, _meta = _fresh_arrays("standard", cfg)
        recomputed = compute_variant_arrays("standard", config=cfg)
        assert np.array_equal(recomputed.features, fresh_features)
        assert np.array_equal(recomputed.labels, fresh_labels)

    def test_missing_component_returns_none(self, tmp_path: Path) -> None:
        cfg, root, result = _build_synthetic(tmp_path)
        (result.cache_dir / "features.npy").unlink()
        assert load_cached("standard", root) is None
        recomputed = compute_variant_arrays("standard", config=cfg)
        assert recomputed.features.shape[0] > 0

    @pytest.mark.parametrize('payload', [b'{not json', b'\xff', b'[]'])
    def test_malformed_manifest_returns_none(self, tmp_path: Path, payload: bytes) -> None:
        _cfg, root, result = _build_synthetic(tmp_path)
        result.manifest_path.write_bytes(payload)
        assert_cache_authorized('standard', root, {'feature_cache_keys': {'standard': result.key}})
        failures: list[str] = []
        assert load_cached('standard', root, expected_key=result.key,
                           on_integrity_failure=failures.append) is None
        assert failures == ['manifest.json']
        with pytest.raises(FeatureCacheAuthorizationError):
            assert_cache_authorized('standard', root, {'feature_cache_keys': {'standard': '0' * 64}})

    @pytest.mark.parametrize('field', ['dataset_config_sha256', 'source_tree',
        'software_identity', 'feature_variant', 'instance_limit'])
    def test_missing_key_input_returns_none(self, tmp_path: Path, field: str) -> None:
        _cfg, root, result = _build_synthetic(tmp_path)
        _tamper_manifest(result.cache_dir, lambda manifest: manifest['key_inputs'].pop(field))
        failures: list[str] = []
        assert load_cached('standard', root, on_integrity_failure=failures.append) is None
        assert failures == ['manifest.json']
        with pytest.raises(FeatureCacheIntegrityError):
            build_cache('standard', root, config=_cfg)

    @pytest.mark.parametrize('value', [float('nan'), '\ud800'])
    def test_unencodable_key_input_returns_none(self, tmp_path: Path, value) -> None:
        _cfg, root, result = _build_synthetic(tmp_path)
        def mutate(manifest):
            manifest['key_inputs']['software_identity'] = value
        _tamper_manifest(result.cache_dir, mutate)
        assert load_cached('standard', root) is None

    @pytest.mark.parametrize('component', ['features', 'labels', 'metadata'])
    @pytest.mark.parametrize('encoding', ['invalid', 'truncated', 'scalar'])
    def test_invalid_component_encoding_returns_none(
        self, tmp_path: Path, component: str, encoding: str,
    ) -> None:
        cfg, root, result = _build_synthetic(tmp_path)
        suffix = '.json' if component == 'metadata' else '.npy'
        path = result.cache_dir / (component + suffix)
        if encoding == 'invalid':
            payload = b'\xff'
        elif encoding == 'truncated':
            payload = path.read_bytes()[:10]
        elif component == 'metadata':
            payload = b'0'
        else:
            stream = BytesIO()
            np.save(stream, np.array(0), allow_pickle=False)
            payload = stream.getvalue()
        path.write_bytes(payload)
        def mutate(manifest):
            entry = manifest['components'][component]
            entry['size'] = len(payload)
            entry['sha256'] = hashlib.sha256(payload).hexdigest()
        _tamper_manifest(result.cache_dir, mutate)
        assert load_cached('standard', root) is None
        with pytest.raises(FeatureCacheIntegrityError):
            build_cache('standard', root, config=cfg)

    def test_invalid_latest_encoding_returns_none(self, tmp_path: Path) -> None:
        _cfg, root, result = _build_synthetic(tmp_path)
        (result.cache_dir.parent / 'LATEST.json').write_bytes(b'\xff')
        assert load_cached('standard', root) is None

    def test_missing_manifest_returns_none(self, tmp_path: Path) -> None:
        _cfg, root, result = _build_synthetic(tmp_path)
        (result.cache_dir / "manifest.json").unlink()
        assert load_cached("standard", root) is None

    def test_unexpected_file_returns_none(self, tmp_path: Path) -> None:
        _cfg, root, result = _build_synthetic(tmp_path)
        (result.cache_dir / "imputer.pkl").write_bytes(b"smuggled")
        assert load_cached("standard", root) is None

    def test_manifest_key_inputs_mismatch_not_adopted(self, tmp_path: Path) -> None:
        """Case (c): a manifest whose key inputs differ is never adopted."""
        _cfg, root, result = _build_synthetic(tmp_path)

        def mutate(manifest: JsonObject) -> None:
            inputs = manifest["key_inputs"]
            assert is_json_object(inputs)
            inputs["dataset_config_sha256"] = "0" * 64

        _tamper_manifest(result.cache_dir, mutate)
        assert load_cached("standard", root) is None

    def test_manifest_cache_key_field_mismatch_not_adopted(
        self, tmp_path: Path
    ) -> None:
        _cfg, root, result = _build_synthetic(tmp_path)

        def mutate(manifest: JsonObject) -> None:
            manifest["cache_key"] = "f" * 64

        _tamper_manifest(result.cache_dir, mutate)
        assert load_cached("standard", root) is None

    def test_expected_key_mismatch_returns_none_not_raise(
        self, tmp_path: Path
    ) -> None:
        """A caller-pinned key mismatch is a MISS here; refusal lives in the
        authorization gate, never in load_cached."""
        _cfg, root, result = _build_synthetic(tmp_path)
        assert result.key != "0" * 64
        assert load_cached("standard", root, expected_key="0" * 64) is None
        # And the pinned key still loads when it matches.
        assert load_cached("standard", root, expected_key=result.key) is not None

    def test_integrity_miss_is_not_an_authorization_refusal(
        self, tmp_path: Path
    ) -> None:
        """Case (b) vs (d), side by side: the same corrupted cache is a
        recoverable MISS under load_cached and is NOT refused by the
        authorization gate, while a wrong-key cache is refused and never
        reaches recomputation."""
        cfg, root, result = _build_synthetic(tmp_path)
        grant = {"feature_cache_keys": {"standard": result.key}}

        # Integrity failure: authorized (key matches) yet load_cached misses.
        _flip_byte(result.cache_dir / "features.npy")
        assert_cache_authorized("standard", root, grant)  # does NOT raise
        assert load_cached("standard", root) is None  # recoverable MISS

        # Authorization failure: a different key at the root refuses fatally.
        other_cfg = _synthetic_config(
            tmp_path / "other", data_config="3w_wavelet.yaml"
        )
        other_root = tmp_path / "other_cache"
        other = build_cache("standard", other_root, config=other_cfg)
        assert other.key != result.key
        with pytest.raises(FeatureCacheAuthorizationError):
            assert_cache_authorized("standard", other_root, grant)
        # The two paths are provably distinct: the refused cache never
        # recomputes, the missed cache does.
        recomputed = compute_variant_arrays("standard", config=cfg)
        assert recomputed.features.shape[0] > 0


class TestAuthorizationPath:
    """Case (d): key/authorization mismatch is a fatal typed REFUSAL."""

    def test_matching_key_does_not_raise(self, tmp_path: Path) -> None:
        _cfg, root, result = _build_synthetic(tmp_path)
        grant = {"feature_cache_keys": {"standard": result.key}}
        assert_cache_authorized("standard", root, grant)
        assert authorized_key("standard", grant) == result.key

    def test_canonical_prefixed_grant_key_accepted(self, tmp_path: Path) -> None:
        _cfg, root, result = _build_synthetic(tmp_path)
        grant = {"feature_cache_keys": {"standard": f"sha256:{result.key}"}}
        assert_cache_authorized("standard", root, grant)
        assert authorized_key("standard", grant) == result.key

    def test_mismatched_key_raises_typed_error(self, tmp_path: Path) -> None:
        _cfg, root, result = _build_synthetic(tmp_path)
        grant = {"feature_cache_keys": {"standard": "0" * 64}}
        with pytest.raises(FeatureCacheAuthorizationError) as exc_info:
            assert_cache_authorized("standard", root, grant)
        assert exc_info.value.expected_key == "0" * 64
        assert exc_info.value.observed_key == result.key
        assert exc_info.value.variant == "standard"

    def test_missing_grant_entry_raises(self, tmp_path: Path) -> None:
        _cfg, root, _result = _build_synthetic(tmp_path)
        grant = {"feature_cache_keys": {"wavelet": "a" * 64}}
        with pytest.raises(FeatureCacheAuthorizationError):
            assert_cache_authorized("standard", root, grant)

    def test_scalar_grant_key_raises(self, tmp_path: Path) -> None:
        """A scalar feature_cache_key is a schema error, never a match."""
        _cfg, root, result = _build_synthetic(tmp_path)
        grant = {"feature_cache_keys": result.key}
        with pytest.raises(FeatureCacheAuthorizationError):
            assert_cache_authorized("standard", root, grant)

    def test_absent_cache_does_not_raise(self, tmp_path: Path) -> None:
        """No cache present -> nothing to refuse; the MISS path recomputes."""
        grant = {"feature_cache_keys": {"standard": "0" * 64}}
        assert_cache_authorized("standard", tmp_path / "empty", grant)

    def test_latest_pointing_elsewhere_refuses_even_with_granted_dir(
        self, tmp_path: Path
    ) -> None:
        """The granted key's directory may sit beside a LATEST that names a
        different key: discovery-mode consumption would serve the wrong cache,
        so the gate must refuse."""
        _cfg, root, result = _build_synthetic(tmp_path)
        other_cfg = _synthetic_config(
            tmp_path / "other", data_config="3w_wavelet.yaml"
        )
        other = build_cache("standard", root, config=other_cfg)
        assert other.key != result.key
        # LATEST now names `other`; the granted dir still exists.
        grant = {"feature_cache_keys": {"standard": result.key}}
        with pytest.raises(FeatureCacheAuthorizationError):
            assert_cache_authorized("standard", root, grant)
        # And a grant pinning the live key passes.
        assert_cache_authorized(
            "standard",
            root,
            {"feature_cache_keys": {"standard": other.key}},
        )

    def test_grant_key_alias_for_campaign_names(self, tmp_path: Path) -> None:
        """Grants key the mapping by variant/campaign name; grant_key binds it."""
        _cfg, root, result = _build_synthetic(tmp_path)
        grant = {"feature_cache_keys": {"standard_rf": result.key}}
        assert_cache_authorized(
            "standard", root, grant, grant_key="standard_rf"
        )
        with pytest.raises(FeatureCacheAuthorizationError):
            assert_cache_authorized("standard", root, grant)


class TestLeakageBoundary:
    """Case (f): no fold-fitted state may enter the cache."""

    def test_no_fold_fitted_artifacts(self, tmp_path: Path) -> None:
        _cfg, _root, result = _build_synthetic(tmp_path)
        files = sorted(p for p in result.cache_dir.rglob("*") if p.is_file())
        names = [p.name for p in files]
        assert names == [
            "features.npy",
            "labels.npy",
            "manifest.json",
            "metadata.json",
        ]
        for path in files:
            assert not _FORBIDDEN_ARTIFACT.search(path.name), path.name
            assert not _FORBIDDEN_ARTIFACT.search(
                path.read_bytes().decode("latin-1")
            ), path.name


class TestNoOpRebuild:
    """Case (g): a second build_cache on a verified key is a no-op."""

    def test_second_build_is_noop(self, tmp_path: Path) -> None:
        cfg, root, first = _build_synthetic(tmp_path)
        before = _tree_snapshot(root)

        second = build_cache("standard", root, config=cfg)

        assert second.reused is True
        assert first.reused is False
        assert second.key == first.key
        assert _tree_snapshot(root) == before

    def test_corrupt_keyed_dir_refuses_overwrite(self, tmp_path: Path) -> None:
        """A corrupt published dir is never pruned or rewritten; it raises."""
        cfg, root, result = _build_synthetic(tmp_path)
        _flip_byte(result.cache_dir / "features.npy")
        with pytest.raises(FeatureCacheIntegrityError):
            build_cache("standard", root, config=cfg)
        # The corrupt bytes are still there - nothing was pruned or adopted.
        assert (result.cache_dir / "features.npy").exists()


def test_concurrent_builders_cannot_replace_live_staging(tmp_path: Path, monkeypatch) -> None:
    from offshore_dl.data import feature_cache as cache

    cfg = _synthetic_config(tmp_path)
    root = tmp_path / 'cache'
    key = cache.cache_key(cache.cache_key_inputs('standard', config=cfg))
    staging = root / 'standard' / (key + '.tmp')
    first_fsynced, second_contended, release_first = Event(), Event(), Event()
    real_fsync, real_flock = cache._fsync_directory, fcntl.flock
    real_compute = cache.compute_variant_arrays
    computations = []

    def compute(*args, **kwargs):
        computations.append(current_thread().name)
        return real_compute(*args, **kwargs)

    def fsync_barrier(path):
        real_fsync(path)
        if current_thread().name == 'first' and path == staging:
            first_fsynced.set()
            assert release_first.wait(10), 'first writer was not released'

    def observe_contention(descriptor, operation):
        if current_thread().name == 'second':
            # A real nonblocking lock attempt proves that writer A owns the
            # same inode. Then writer B uses the production blocking acquire.
            with pytest.raises(BlockingIOError):
                real_flock(descriptor, operation | fcntl.LOCK_NB)
            second_contended.set()
        return real_flock(descriptor, operation)

    def build(name):
        current_thread().name = name
        return cache.build_cache('standard', root, config=cfg)

    monkeypatch.setattr(cache, 'compute_variant_arrays', compute)
    monkeypatch.setattr(cache, '_fsync_directory', fsync_barrier)
    monkeypatch.setattr(cache.fcntl, 'flock', observe_contention)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(build, 'first')
        try:
            assert first_fsynced.wait(10), 'first writer did not finish staging'
            before = _tree_snapshot(staging)
            second = pool.submit(build, 'second')
            assert second_contended.wait(10), 'second writer did not contend for ownership'
            assert _tree_snapshot(staging) == before
            assert not (root / 'standard' / key).exists()
            assert not (root / 'standard' / 'LATEST.json').exists()
        finally:
            release_first.set()
        first_result, second_result = first.result(timeout=10), second.result(timeout=10)
    assert not first_result.reused and second_result.reused
    assert computations == ['first']
    assert first_result.key == second_result.key == key
    assert _tree_snapshot(first_result.cache_dir) == before
    assert not staging.exists()
    loaded = cache.load_cached('standard', root)
    assert loaded is not None and loaded.key == key


class TestVariantSeparation:
    """Case (h): each variant owns its key and directory."""

    def test_two_variants_two_keys_two_dirs(self, tmp_path: Path) -> None:
        standard_cfg = _synthetic_config(tmp_path / "std")
        wavelet_cfg = _synthetic_config(tmp_path / "wav", data_config="3w_wavelet.yaml")
        root = tmp_path / "cache"

        standard = build_cache("standard", root, config=standard_cfg)
        wavelet = build_cache("wavelet", root, config=wavelet_cfg)

        assert standard.key != wavelet.key
        assert standard.cache_dir != wavelet.cache_dir
        assert standard.cache_dir.is_dir() and wavelet.cache_dir.is_dir()
        assert standard.cache_dir.parent.name == "standard"
        assert wavelet.cache_dir.parent.name == "wavelet"

        grant = {
            "feature_cache_keys": {
                "standard": standard.key,
                "wavelet": wavelet.key,
            }
        }
        assert_cache_authorized("standard", root, grant)
        assert_cache_authorized("wavelet", root, grant)
        # Neither variant's gate accepts the other's key.
        with pytest.raises(FeatureCacheAuthorizationError):
            assert_cache_authorized(
                "standard",
                root,
                {"feature_cache_keys": {"standard": wavelet.key}},
            )
        with pytest.raises(FeatureCacheAuthorizationError):
            assert_cache_authorized(
                "wavelet",
                root,
                {"feature_cache_keys": {"wavelet": standard.key}},
            )

        loaded_standard = load_cached("standard", root)
        loaded_wavelet = load_cached("wavelet", root)
        assert loaded_standard is not None and loaded_wavelet is not None
        assert loaded_standard.features.shape != loaded_wavelet.features.shape

    def test_unknown_variant_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FeatureCacheError):
            build_cache("not_a_variant", tmp_path / "cache")
        with pytest.raises(FeatureCacheError):
            load_cached("not_a_variant", tmp_path / "cache")
        with pytest.raises(FeatureCacheError):
            variant_spec("not_a_variant")


class TestCrashConsistency:
    """Case (e): crash injection at each publication stage."""

    @pytest.mark.parametrize(
        "stop_after", ["after_temp_write", "after_fsync", "after_rename"]
    )
    def test_crash_during_rebuild_preserves_previous_cache(
        self, tmp_path: Path, stop_after: str
    ) -> None:
        # Previous cache A is live.
        cfg_a = _synthetic_config(tmp_path / "a")
        root = tmp_path / "cache"
        first = build_cache("standard", root, config=cfg_a)
        baseline = _tree_snapshot(first.cache_dir)

        # A second build under different key inputs crashes mid-publication.
        cfg_b = _synthetic_config(tmp_path / "b", data_config="3w_wavelet.yaml")
        cfg_b_path = tmp_path / "cfg_b.yaml"
        OmegaConf.save(cfg_b, cfg_b_path)
        completed = _run_build_subprocess(
            cfg_b_path, root, "standard", stop_after=stop_after
        )
        assert completed.returncode != 0

        # The previous cache is intact and still verifies byte-for-byte.
        loaded = load_cached("standard", root)
        assert loaded is not None
        assert loaded.key == first.key
        assert _tree_snapshot(first.cache_dir) == baseline
        # No partial array is ever returned for the crashed key: before the
        # rename the keyed dir does not exist (MISS); after it, the renamed
        # dir is complete and verifies in full - never a torn read.
        crashed_key_dir = root / "standard"
        partials = [
            p
            for p in crashed_key_dir.iterdir()
            if p.is_dir()
            and p.name != first.key
            and not p.name.endswith(".tmp")
        ]
        stale_tmps = [
            p for p in crashed_key_dir.iterdir() if p.name.endswith(".tmp")
        ]
        if stop_after == "after_rename":
            assert len(partials) == 1
            completed_load = load_cached(
                "standard", root, expected_key=partials[0].name
            )
            assert completed_load is not None
            fresh_b = compute_variant_arrays("standard", config=cfg_b)
            assert np.array_equal(completed_load.features, fresh_b.features)
        else:
            # The crashed build never reached the rename: only a stale tmp
            # remains, and it is never consumable.
            assert partials == []
            assert len(stale_tmps) == 1
            assert load_cached(
                "standard", root, expected_key=stale_tmps[0].name[:-4]
            ) is None

        # A clean retry completes and publishes the new key.
        retry = build_cache("standard", root, config=cfg_b)
        assert retry.key != first.key
        loaded_retry = load_cached("standard", root)
        assert loaded_retry is not None
        assert loaded_retry.key == retry.key

    @pytest.mark.parametrize(
        "stop_after", ["after_temp_write", "after_fsync", "after_rename"]
    )
    def test_crash_on_first_build_never_returns_partial(
        self, tmp_path: Path, stop_after: str
    ) -> None:
        cfg = _synthetic_config(tmp_path / "fresh")
        cfg_path = tmp_path / "cfg.yaml"
        OmegaConf.save(cfg, cfg_path)
        root = tmp_path / "cache"

        completed = _run_build_subprocess(
            cfg_path, root, "standard", stop_after=stop_after
        )
        assert completed.returncode != 0
        assert load_cached("standard", root) is None
        # Retry succeeds and the result verifies.
        result = build_cache("standard", root, config=cfg)
        loaded_retry = load_cached("standard", root)
        assert loaded_retry is not None
        assert loaded_retry.key == result.key


def _real_variants() -> list[str]:
    """Variants whose data config exists in this worktree."""
    available = []
    for name in ("standard", "wavelet", "physics", "window360", "window1440"):
        try:
            spec = variant_spec(name)
        except FeatureCacheError:
            continue
        if (PROJECT_ROOT / spec.config).is_file():
            available.append(name)
    return available


REAL_VARIANTS = _real_variants()


@pytest.mark.parametrize("variant", REAL_VARIANTS)
class TestRealDataBitIdentity:
    """Case (a): bit-identity on a bounded real subset per available variant."""

    def test_cached_features_bit_identical_to_fresh(
        self, tmp_path: Path, variant: str
    ) -> None:
        spec = variant_spec(variant)
        config = PROJECT_ROOT / spec.config
        result = build_cache(
            variant, tmp_path / "cache", config=config, instance_limit=1
        )
        fresh = compute_variant_arrays(variant, config=config, instance_limit=1)

        loaded = load_cached(variant, tmp_path / "cache")
        assert loaded is not None
        assert loaded.key == result.key
        assert loaded.features.shape == fresh.features.shape
        assert np.array_equal(loaded.features, fresh.features)
        assert np.array_equal(loaded.labels, fresh.labels)
        assert loaded.metadata == fresh.metadata
        assert hashlib.sha256(loaded.features.tobytes()).hexdigest() == (
            hashlib.sha256(fresh.features.tobytes()).hexdigest()
        )
        assert hashlib.sha256(loaded.labels.tobytes()).hexdigest() == (
            hashlib.sha256(fresh.labels.tobytes()).hexdigest()
        )

        # Independent cross-check against the dataset's own accessors.
        dataset = _dataset_for(variant, config, instance_limit=1)
        assert len(dataset) == loaded.features.shape[0]
        if spec.combine == "item":
            # dataset[i] is the defined computation for every window.
            for i in range(len(dataset)):
                feature_tensor, label, meta = dataset[i]
                assert np.array_equal(
                    np.asarray(feature_tensor, dtype=np.float32),
                    loaded.features[i],
                ), f"window {i} differs from dataset[i]"
                assert int(label) == int(loaded.labels[i])
                assert dict(meta) == dict(loaded.metadata[i])
        else:
            # Raw-consuming variants route the raw window through the
            # finite-only model-input boundary in __getitem__, which is
            # undefined on windows carrying ordinary missingness (real 3W
            # preserves leading-gap NaN). The defined computation is the
            # descriptor path: stat rows are the dataset's own init-time
            # features (prediction_item), the extra block is the variant
            # extractor over descriptor_item, and labels/metadata come from
            # target_item/prediction_item - all asserted for EVERY window.
            inner = dataset._inner
            assert spec.extractor_attr is not None
            extractor = getattr(dataset, spec.extractor_attr)
            stat_rows = dataset.n_stat_features if spec.combine != "replace" else 0
            for i in range(len(dataset)):
                raw_window, meta = inner.descriptor_item(i)
                extra = extractor.extract(raw_window)
                stat: np.ndarray | None = None
                if spec.combine == "replace":
                    expected = extra
                else:
                    stat = np.asarray(
                        dataset.prediction_item(i)[0], dtype=np.float32
                    )
                    axis = 0 if spec.combine == "concat_rows" else 1
                    expected = np.concatenate([stat, extra], axis=axis).astype(
                        np.float32, copy=False
                    )
                assert np.array_equal(expected, loaded.features[i]), (
                    f"window {i} differs from the descriptor-path computation"
                )
                assert int(inner.target_item(i)) == int(loaded.labels[i])
                assert dict(meta) == dict(loaded.metadata[i])
                if spec.combine == "concat_rows":
                    assert stat is not None
                    assert np.array_equal(
                        loaded.features[i][:stat_rows], stat
                    )
