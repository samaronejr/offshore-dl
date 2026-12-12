"""Verified one-time feature cache for the deterministic 3W feature variants.

3W feature pre-computation is deterministic per ``(dataset config, source
tree, software identity, feature variant)`` and costs ~4,300 s at every job
start. This module materialises the per-window feature/label/metadata arrays
ONCE into a content-addressed cache so that cost is paid once per variant.

Cache key::

    sha256(canonical_json({
        dataset_config_sha256, source_tree, software_identity,
        feature_variant, instance_limit,
    }))

where ``source_tree`` is the sorted ``relpath size`` manifest SHA-256 of the
resolved 3W source tree (the same convention as the dataset wiring pin) and
``software_identity`` hashes the interpreter, the numeric stack versions and
the ``src/offshore_dl`` code tree.

Layout under ``root``::

    <variant>/<key>/manifest.json     per-component SHA-256, size, rows, dtype,
                                    shape and the key inputs
    <variant>/<key>/features.npy      (n_windows, n_features, n_vars) float32
    <variant>/<key>/labels.npy        (n_windows,) int64
    <variant>/<key>/metadata.json     per-window prediction metadata
    <variant>/LATEST.json             atomic pointer to the live key

Publication is atomic: an exclusive ``<variant>/<key>.lock`` flock owns staging
cleanup and publication. Components are written under ``<variant>/<key>.tmp``,
fsynced, renamed to ``<variant>/<key>``, then ``LATEST.json`` is replaced via
the ``hpo_atomic_writer`` temp+fsync+replace+dir-fsync pattern. Lock files remain
in place; process exit releases ownership so crashed builds can be retried.

Two outcomes are deliberately distinct and never merged:

- **Integrity miss** - absent/unreadable manifest, a component whose bytes do
  not match its recorded SHA-256, an unexpected file, or a manifest whose key
  inputs do not reproduce the directory key. ``load_cached`` returns ``None``
  (never a partial or unverified array) so the caller recomputes and proceeds.
- **Authorization mismatch** - the cache present at the mounted root carries a
  key the grant did not pin for that variant. ``assert_cache_authorized``
  raises ``FeatureCacheAuthorizationError`` BEFORE any science.

Leakage boundary: only per-window deterministic features, labels and metadata
are cached. No imputer, scaler, class weights or normalisation statistics may
enter the cache - fold-fitted state stays fold-scoped. Science jobs mount the
cache read-only; only the dedicated build step writes it. Existing cache
directories are never pruned or garbage-collected.

``OFFSHORE_DL_FEATURE_CACHE_STOP_AFTER`` is a test-only crash-injection hook:
when set to ``after_temp_write``, ``after_fsync`` or ``after_rename`` the
build exits the process immediately after that publication stage. It is never
set in production.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import platform
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Final

import numpy as np
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

CACHE_SCHEMA: Final = "offshore_dl.feature_cache"
CACHE_SCHEMA_VERSION: Final = 1
LATEST_FILENAME: Final = "LATEST.json"
MANIFEST_FILENAME: Final = "manifest.json"
CRASH_ENV: Final = "OFFSHORE_DL_FEATURE_CACHE_STOP_AFTER"

_HEX64: Final = frozenset("0123456789abcdef")


class FeatureCacheError(Exception):
    """Base error for feature-cache contract violations."""


class FeatureCacheIntegrityError(FeatureCacheError):
    """A published cache directory failed verification and cannot be adopted.

    Raised by ``build_cache`` when the keyed directory already exists but does
    not verify: the cache is never pruned or overwritten, so the build refuses
    rather than destroying evidence.
    """


class FeatureCacheAuthorizationError(FeatureCacheError):
    """Fatal refusal: the mounted cache key is not the grant-pinned key."""

    def __init__(
        self,
        variant: str,
        expected_key: str | None,
        observed_key: str | None,
        detail: str,
    ) -> None:
        self.variant = variant
        self.expected_key = expected_key
        self.observed_key = observed_key
        super().__init__(
            f"feature cache authorization failed for variant {variant!r}: " + detail + f" (expected={expected_key}, observed={observed_key})"
        )


@dataclass(frozen=True, slots=True)
class FeatureCacheArrays:
    """Per-window arrays, either freshly computed or verified from cache."""

    variant: str
    key: str | None
    features: np.ndarray
    labels: np.ndarray
    metadata: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class FeatureCacheBuild:
    """Result of a ``build_cache`` call."""

    variant: str
    key: str
    cache_dir: Path
    manifest_path: Path
    rows: int
    reused: bool
    build_seconds: float


@dataclass(frozen=True, slots=True)
class _VariantSpec:
    name: str
    config: str
    dataset: str
    # How the per-window feature row is assembled:
    #   "item"        - dataset[i][0] already is the final feature matrix
    #   "concat_rows" - stat features concatenated with extractor(raw), axis 0
    #   "concat_cols" - stat features concatenated with extractor(raw), axis 1
    #   "replace"     - extractor(raw) alone is the feature matrix
    combine: str
    extractor_attr: str | None
    dataset_kwargs: tuple[tuple[str, Any], ...]


def _spec(
    name: str,
    config: str,
    dataset: str,
    *,
    combine: str = "item",
    extractor_attr: str | None = None,
    **kwargs: Any,
) -> _VariantSpec:
    return _VariantSpec(
        name, config, dataset, combine, extractor_attr, tuple(sorted(kwargs.items()))
    )


_VARIANTS: Final = {
    "standard": _spec(
        "standard", "configs/data/3w.yaml", "ThreeWFeatureDataset"
    ),
    "wavelet": _spec(
        "wavelet",
        "configs/data/3w_wavelet.yaml",
        "ThreeWWaveletDataset",
        combine="concat_rows",
        extractor_attr="wavelet_extractor",
    ),
    "physics": _spec(
        "physics",
        "configs/data/3w_physics.yaml",
        "ThreeWPhysicsDataset",
        combine="concat_cols",
        extractor_attr="physics_extractor",
    ),
    "multiscale": _spec(
        "multiscale",
        "configs/data/3w_multiscale.yaml",
        "ThreeWMultiScaleDataset",
        combine="replace",
        extractor_attr="extractor",
    ),
    "window360": _spec(
        "window360",
        "configs/data/3w_window_360.yaml",
        "ThreeWWindowDataset",
        window_size=360,
    ),
    "window1440": _spec(
        "window1440",
        "configs/data/3w_window_1440.yaml",
        "ThreeWWindowDataset",
        window_size=1440,
    ),
}


def variant_spec(variant: str) -> _VariantSpec:
    """Return the registered spec for a feature variant."""
    spec = _VARIANTS.get(variant)
    if spec is None:
        raise FeatureCacheError(
            f"unknown feature variant {variant!r}; " + f"registered: {sorted(_VARIANTS)}"
        )
    return spec


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _crash_point(name: str) -> None:
    """Test-only crash injection; never armed in production."""
    if os.environ.get(CRASH_ENV) == name:
        os._exit(86)


def _resolve_source_root(
    cfg: DictConfig, config_path: Path | None
) -> tuple[Path, str]:
    """Mirror ``ThreeWDataset._build_index`` source-root resolution exactly."""
    canonical_root: Path | None = None
    if config_path is not None:
        canonical_config = (
            _repository_root() / "configs/data/3w.yaml"
        ).resolve()
        if config_path.is_absolute() and config_path.resolve() == canonical_config:
            canonical_root = _repository_root()

    processed_dir = Path(str(cfg.data.paths.processed))
    if canonical_root is not None and not processed_dir.is_absolute():
        processed_dir = canonical_root / processed_dir
    processed_dir = processed_dir.resolve()
    if processed_dir.exists():
        return processed_dir, "processed"

    raw_dir = Path(str(cfg.data.paths.raw))
    if canonical_root is not None and not raw_dir.is_absolute():
        raw_dir = canonical_root / raw_dir
    return raw_dir.resolve(), "raw_fallback"


def _source_tree_sha256(root: Path) -> str:
    """Sorted ``relpath size`` manifest SHA-256 (dataset-wiring convention)."""
    rows = [
        f"{p.relative_to(root).as_posix()} {p.stat().st_size}\n"
        for p in root.rglob("*")
        if p.is_file()
    ]
    return hashlib.sha256("".join(sorted(rows)).encode()).hexdigest()


def _code_tree_sha256() -> str:
    package_root = _repository_root() / "src" / "offshore_dl"
    rows = []
    for path in sorted(package_root.rglob("*.py")):
        if path.is_file():
            rows.append(
                f"{path.relative_to(package_root).as_posix()} " + f"{_sha256_file(path)}\n"
            )
    return hashlib.sha256("".join(rows).encode()).hexdigest()


@lru_cache(maxsize=1)
def _software_identity() -> str:
    import pandas
    import scipy
    import torch

    payload: dict[str, Any] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "code_tree_sha256": _code_tree_sha256(),
    }
    try:
        import pywt
    except ImportError:
        payload["pywt"] = None
    else:
        payload["pywt"] = pywt.__version__
    return hashlib.sha256(_canonical_json(payload).encode()).hexdigest()


def _dataset_config_sha256(cfg: DictConfig, config_path: Path | None) -> str:
    if config_path is not None:
        return _sha256_file(config_path)
    container = OmegaConf.to_container(cfg.data, resolve=True)
    return hashlib.sha256(_canonical_json(container).encode()).hexdigest()


def _load_config(
    spec: _VariantSpec,
    config: str | Path | DictConfig | None,
    base_config: str | Path | None,
) -> tuple[DictConfig, Path | None]:
    if isinstance(config, DictConfig):
        return config, None
    from offshore_dl.utils.config import load_merged_config

    config_path = (
        Path(config) if config is not None else _repository_root() / spec.config
    )
    if not config_path.is_file():
        raise FeatureCacheError(
            f"data config for variant {spec.name!r} not found: {config_path}"
        )
    base_path = (
        Path(base_config)
        if base_config is not None
        else _repository_root() / "configs/base.yaml"
    )
    return load_merged_config(base_path, config_path), config_path


def cache_key_inputs(
    variant: str,
    *,
    config: str | Path | DictConfig | None = None,
    base_config: str | Path | None = None,
    instance_limit: int | None = None,
) -> dict[str, Any]:
    """Compute the key inputs for a variant without building the dataset."""
    spec = variant_spec(variant)
    cfg, config_path = _load_config(spec, config, base_config)
    source_root, source_tree_kind = _resolve_source_root(cfg, config_path)
    return {
        "dataset_config_sha256": _dataset_config_sha256(cfg, config_path),
        "source_tree": _source_tree_sha256(source_root),
        "source_tree_kind": source_tree_kind,
        "software_identity": _software_identity(),
        "feature_variant": spec.name,
        "instance_limit": instance_limit,
    }


def cache_key(inputs: dict[str, Any]) -> str:
    """sha256(dataset_config_sha256 || source_tree || software_identity ||
    feature_variant || instance_limit) over canonical JSON."""
    keyed = {
        "dataset_config_sha256": inputs["dataset_config_sha256"],
        "source_tree": inputs["source_tree"],
        "software_identity": inputs["software_identity"],
        "feature_variant": inputs["feature_variant"],
        "instance_limit": inputs["instance_limit"],
    }
    return hashlib.sha256(_canonical_json(keyed).encode()).hexdigest()


def _dataset_factory(spec: _VariantSpec) -> Callable[..., Any]:
    from offshore_dl.data import datasets

    factory = getattr(datasets, spec.dataset, None)
    if factory is None:
        raise FeatureCacheError(
            f"dataset class {spec.dataset!r} for variant {spec.name!r} " + "is not available"
        )
    return factory


def compute_variant_arrays(
    variant: str,
    *,
    config: str | Path | DictConfig | None = None,
    base_config: str | Path | None = None,
    instance_limit: int | None = None,
) -> FeatureCacheArrays:
    """Compute the deterministic per-window arrays through the real dataset.

    This is the recomputation path a caller runs after an integrity MISS. It
    performs no fold-local fitting: only per-window features, labels and
    prediction metadata are produced.
    """
    spec = variant_spec(variant)
    cfg, config_path = _load_config(spec, config, base_config)
    factory = _dataset_factory(spec)
    kwargs: dict[str, Any] = dict(spec.dataset_kwargs)
    if config_path is not None:
        dataset = factory(
            config_path,
            base_config=(
                Path(base_config)
                if base_config is not None
                else _repository_root() / "configs/base.yaml"
            ),
            cache_in_memory=False,
            max_instances_per_class=instance_limit,
            **kwargs,
        )
    else:
        dataset = factory(
            cfg,
            cache_in_memory=False,
            max_instances_per_class=instance_limit,
            **kwargs,
        )
    n = len(dataset)
    if n == 0:
        raise FeatureCacheError(
            f"variant {spec.name!r} produced zero windows; refusing to cache"
        )
    feature_rows: list[np.ndarray] = []
    label_rows: list[int] = []
    metadata_rows: list[dict[str, Any]] = []
    if spec.combine == "item":
        for i in range(n):
            feature_tensor, label, meta = dataset[i]
            feature_rows.append(np.asarray(feature_tensor, dtype=np.float32))
            label_rows.append(int(label))
            metadata_rows.append(dict(meta))
    else:
        # Raw-consuming variants (wavelet/physics/multiscale) read the raw
        # window through the dataset's descriptor path, which is the same
        # NaN-tolerant boundary the datasets themselves use to precompute
        # descriptors before any fold-local imputer exists. ``dataset[i]``
        # routes the raw window through the finite-only model-input boundary
        # and is undefined on windows carrying ordinary missingness; the
        # descriptor path is bit-identical wherever ``dataset[i]`` is defined.
        inner = dataset._inner
        extractor = (
            getattr(dataset, spec.extractor_attr)
            if spec.extractor_attr is not None
            else None
        )
        assert extractor is not None, spec.name
        for i in range(n):
            raw_window, meta = inner.descriptor_item(i)
            label = inner.target_item(i)
            if spec.combine == "replace":
                row = extractor.extract(raw_window)
            else:
                stat = np.asarray(
                    dataset.prediction_item(i)[0], dtype=np.float32
                )
                extra = extractor.extract(raw_window)
                axis = 0 if spec.combine == "concat_rows" else 1
                row = np.concatenate([stat, extra], axis=axis).astype(
                    np.float32, copy=False
                )
            feature_rows.append(np.asarray(row, dtype=np.float32))
            label_rows.append(int(label))
            metadata_rows.append(dict(meta))
    features = np.stack(feature_rows)
    labels = np.asarray(label_rows, dtype=np.int64)
    metadata = tuple(metadata_rows)
    return FeatureCacheArrays(
        variant=spec.name,
        key=None,
        features=features,
        labels=labels,
        metadata=metadata,
    )


def _write_npy(path: Path, array: np.ndarray) -> None:
    with path.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())


def _write_bytes(path: Path, payload: bytes) -> None:
    with path.open("wb") as stream:
        _ = stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _component_entry(
    path: Path,
    *,
    rows: int,
    dtype: str,
    shape: list[int],
) -> dict[str, Any]:
    return {
        "file": path.name,
        "sha256": _sha256_file(path),
        "size": path.stat().st_size,
        "rows": rows,
        "dtype": dtype,
        "shape": shape,
    }


def _publish_latest(variant_dir: Path, variant: str, key: str) -> None:
    from offshore_dl.training.hpo_atomic_writer import atomic_write_json

    atomic_write_json(
        variant_dir / LATEST_FILENAME,
        {
            "schema": CACHE_SCHEMA,
            "schema_version": CACHE_SCHEMA_VERSION,
            "feature_variant": variant,
            "cache_key": key,
        },
    )


def _read_latest_key(variant_dir: Path) -> str | None:
    latest = variant_dir / LATEST_FILENAME
    try:
        payload = json.loads(latest.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    key = payload.get("cache_key")
    if not isinstance(key, str) or len(key) != 64 or set(key) - _HEX64:
        return None
    return key


def _keyed_dirs(variant_dir: Path) -> set[str]:
    return {
        p.name
        for p in variant_dir.iterdir()
        if p.is_dir() and len(p.name) == 64 and not set(p.name) - _HEX64
    }


def _verify_cache_dir(
    cache_dir: Path,
    variant: str,
    key: str,
    *,
    load_arrays: bool,
) -> tuple[FeatureCacheArrays | None, str | None]:
    """Verify a keyed cache dir; returns (arrays_or_none, failing_component).

    ``arrays_or_none`` is a ``FeatureCacheArrays`` when ``load_arrays`` and the
    directory verifies, else ``None``. ``failing_component`` names the first
    failed check for the MISS log line.
    """
    manifest_path = cache_dir / MANIFEST_FILENAME
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None, MANIFEST_FILENAME
    if not isinstance(manifest, dict):
        return None, MANIFEST_FILENAME
    if (
        manifest.get("schema") != CACHE_SCHEMA
        or manifest.get("schema_version") != CACHE_SCHEMA_VERSION
    ):
        return None, MANIFEST_FILENAME
    if manifest.get("cache_key") != key or manifest.get("feature_variant") != variant:
        return None, MANIFEST_FILENAME
    inputs = manifest.get("key_inputs")
    required_inputs = {'dataset_config_sha256', 'source_tree', 'software_identity',
                       'feature_variant', 'instance_limit'}
    if not isinstance(inputs, dict) or not required_inputs <= inputs.keys():
        return None, MANIFEST_FILENAME
    try:
        if cache_key(inputs) != key:
            return None, MANIFEST_FILENAME
    except (ValueError, UnicodeError):
        return None, MANIFEST_FILENAME
    components = manifest.get("components")
    if not isinstance(components, dict):
        return None, MANIFEST_FILENAME

    expected_files = {MANIFEST_FILENAME}
    verified: dict[str, dict[str, Any]] = {}
    for name, entry in components.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
            return None, str(name)
        filename = entry["file"]
        if Path(filename).name != filename or Path(filename).is_absolute():
            return None, str(name)
        component_path = cache_dir / filename
        expected_files.add(filename)
        try:
            payload = component_path.read_bytes()
        except (OSError, ValueError):
            return None, entry["file"]
        if len(payload) != entry.get("size"):
            return None, entry["file"]
        if hashlib.sha256(payload).hexdigest() != entry.get("sha256"):
            return None, entry["file"]
        verified[name] = {**entry, "_payload": payload}

    actual_files = {p.name for p in cache_dir.iterdir() if p.is_file()}
    unexpected = actual_files - expected_files
    if unexpected:
        return None, min(unexpected)
    stray_dirs = [p.name for p in cache_dir.iterdir() if p.is_dir()]
    if stray_dirs:
        return None, min(stray_dirs)
    if actual_files != expected_files:
        missing = expected_files - actual_files
        return None, min(missing)

    try:
        features_entry = verified["features"]
        labels_entry = verified["labels"]
        metadata_entry = verified["metadata"]
    except KeyError as error:
        return None, str(error)

    decoded: list[np.ndarray] = []
    for entry in (features_entry, labels_entry):
        if not entry["_payload"].startswith(b"\x93NUMPY"):
            return None, entry["file"]
        try:
            array = np.load(BytesIO(entry["_payload"]), allow_pickle=False)
        except (ValueError, TypeError, EOFError, OSError):
            return None, entry["file"]
        if array.ndim == 0:
            return None, entry["file"]
        decoded.append(array)
    features, labels = decoded
    if list(features.shape) != features_entry.get("shape"):
        return None, features_entry["file"]
    if str(features.dtype) != features_entry.get("dtype"):
        return None, features_entry["file"]
    if list(labels.shape) != labels_entry.get("shape"):
        return None, labels_entry["file"]
    if str(labels.dtype) != labels_entry.get("dtype"):
        return None, labels_entry["file"]
    if features.shape[0] != features_entry.get("rows"):
        return None, features_entry["file"]
    if labels.shape[0] != labels_entry.get("rows"):
        return None, labels_entry["file"]
    try:
        metadata = json.loads(metadata_entry["_payload"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, metadata_entry["file"]
    if (not isinstance(metadata, list) or len(metadata) != metadata_entry.get("rows")
            or not all(isinstance(row, dict) for row in metadata)):
        return None, metadata_entry["file"]
    if features.shape[0] != labels.shape[0] or features.shape[0] != len(metadata):
        return None, "row_count"
    if not load_arrays:
        return None, None

    return (
        FeatureCacheArrays(
            variant=variant,
            key=key,
            features=features,
            labels=labels,
            metadata=tuple(metadata),
        ),
        None,
    )


def build_cache(
    variant: str,
    dest_root: str | Path,
    *,
    config: str | Path | DictConfig | None = None,
    base_config: str | Path | None = None,
    instance_limit: int | None = None,
) -> FeatureCacheBuild:
    """Compute the per-window arrays once and publish them atomically.

    A second call on an already-published, verified key is a no-op that does
    not rewrite a single byte. A crashed earlier attempt is resumed: a stale
    ``<key>.tmp`` is discarded and a fully published ``<key>`` is adopted after
    verification. A corrupt published ``<key>`` raises
    ``FeatureCacheIntegrityError`` - existing caches are never pruned.
    """
    spec = variant_spec(variant)
    root = Path(dest_root)
    variant_dir = root / spec.name
    variant_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    inputs = cache_key_inputs(
        spec.name,
        config=config,
        base_config=base_config,
        instance_limit=instance_limit,
    )
    key = cache_key(inputs)
    key_dir = variant_dir / key
    tmp_dir = variant_dir / f"{key}.tmp"

    # Keep the lock inode permanently: unlinking it could split ownership
    # between a waiting writer and one opening a replacement lock file.
    with (variant_dir / f"{key}.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if key_dir.is_dir():
            _, failure = _verify_cache_dir(
                key_dir, spec.name, key, load_arrays=False
            )
            if failure is not None:
                raise FeatureCacheIntegrityError(
                    f"published cache {key_dir} failed verification at " + f"{failure!r}; refusing to prune or overwrite it"
                )
            if _read_latest_key(variant_dir) != key:
                _publish_latest(variant_dir, spec.name, key)
            return FeatureCacheBuild(
                variant=spec.name,
                key=key,
                cache_dir=key_dir,
                manifest_path=key_dir / MANIFEST_FILENAME,
                rows=int(
                    json.loads((key_dir / MANIFEST_FILENAME).read_text())["components"][
                        "features"
                    ]["rows"]
                ),
                reused=True,
                build_seconds=time.monotonic() - started,
            )

        if tmp_dir.exists():
            # Exclusive ownership proves this staging directory is stale.
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)

        arrays = compute_variant_arrays(
            spec.name,
            config=config,
            base_config=base_config,
            instance_limit=instance_limit,
        )
        n = int(arrays.features.shape[0])

        features_path = tmp_dir / "features.npy"
        labels_path = tmp_dir / "labels.npy"
        metadata_path = tmp_dir / "metadata.json"
        _write_npy(features_path, arrays.features)
        _write_npy(labels_path, arrays.labels)
        metadata_payload = json.dumps(
            list(arrays.metadata), indent=2, allow_nan=False
        ).encode("utf-8")
        _write_bytes(metadata_path, metadata_payload)

        manifest = {
            "schema": CACHE_SCHEMA,
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_key": key,
            "feature_variant": spec.name,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "key_inputs": inputs,
            "components": {
                "features": _component_entry(
                    features_path,
                    rows=n,
                    dtype=str(arrays.features.dtype),
                    shape=list(arrays.features.shape),
                ),
                "labels": _component_entry(
                    labels_path,
                    rows=n,
                    dtype=str(arrays.labels.dtype),
                    shape=list(arrays.labels.shape),
                ),
                "metadata": _component_entry(
                    metadata_path,
                    rows=len(arrays.metadata),
                    dtype="utf8-json",
                    shape=[len(arrays.metadata)],
                ),
            },
        }
        _write_bytes(
            tmp_dir / MANIFEST_FILENAME,
            json.dumps(manifest, indent=2, allow_nan=False).encode("utf-8"),
        )
        _crash_point("after_temp_write")

        _fsync_directory(tmp_dir)
        _crash_point("after_fsync")

        os.rename(tmp_dir, key_dir)
        _fsync_directory(variant_dir)
        _crash_point("after_rename")

        _publish_latest(variant_dir, spec.name, key)
        return FeatureCacheBuild(
            variant=spec.name,
            key=key,
            cache_dir=key_dir,
            manifest_path=key_dir / MANIFEST_FILENAME,
            rows=n,
            reused=False,
            build_seconds=time.monotonic() - started,
        )


def load_cached(
    variant: str,
    root: str | Path,
    *,
    expected_key: str | None = None,
    on_integrity_failure: Callable[[str], None] | None = None,
) -> FeatureCacheArrays | None:
    """Load the verified cache for a variant, or ``None`` on any MISS.

    Every component hash is verified against the manifest and the manifest
    against the directory key before any array is returned. A MISS is
    recoverable: the caller recomputes and proceeds. Authorization is a
    separate, fatal gate - see ``assert_cache_authorized``. The optional callback
    receives the failing component directly for receipt provenance, not log parsing.
    """
    spec = variant_spec(variant)
    variant_dir = Path(root) / spec.name
    if expected_key is not None:
        if len(expected_key) != 64 or set(expected_key) - _HEX64:
            logger.info(
                "feature cache MISS(%s): malformed expected key", spec.name
            )
            if on_integrity_failure is not None:
                on_integrity_failure("expected_key")
            return None
        key = expected_key
    else:
        key = _read_latest_key(variant_dir)
        if key is None:
            logger.info("feature cache MISS(%s): no LATEST pointer", spec.name)
            if on_integrity_failure is not None:
                on_integrity_failure(LATEST_FILENAME)
            return None
    cache_dir = variant_dir / key
    if not cache_dir.is_dir():
        logger.info("feature cache MISS(%s): %s absent", spec.name, cache_dir)
        if on_integrity_failure is not None:
            on_integrity_failure(MANIFEST_FILENAME)
        return None
    arrays, failure = _verify_cache_dir(
        cache_dir, spec.name, key, load_arrays=True
    )
    if failure is not None:
        logger.warning(
            "feature cache MISS(integrity) variant=%s key=%s component=%s",
            spec.name,
            key,
            failure,
        )
        if on_integrity_failure is not None:
            on_integrity_failure(failure)
        return None
    logger.info("feature cache HIT variant=%s key=%s", spec.name, key)
    return arrays


def authorized_key(
    variant: str,
    grant: dict[str, Any],
    *,
    grant_key: str | None = None,
) -> str:
    """Return the bare 64-hex key the grant pins for this variant.

    Grants carry a ``feature_cache_keys`` MAPPING (variant/campaign -> key);
    a scalar is a schema error and is refused. ``grant_key`` names the mapping
    entry when it differs from the feature-variant name (e.g. a campaign name
    such as ``wavelet_rf``).
    """
    spec = variant_spec(variant)
    if not isinstance(grant, dict):
        raise FeatureCacheAuthorizationError(
            spec.name, None, None, "grant must be a mapping"
        )
    mapping = grant.get("feature_cache_keys")
    if not isinstance(mapping, dict):
        raise FeatureCacheAuthorizationError(
            spec.name,
            None,
            None,
            "grant feature_cache_keys must be a mapping, never a scalar",
        )
    entry_name = grant_key or spec.name
    value = mapping.get(entry_name)
    if not isinstance(value, str):
        raise FeatureCacheAuthorizationError(
            spec.name,
            None,
            None,
            f"grant feature_cache_keys has no entry for {entry_name!r}",
        )
    value = value.removeprefix("sha256:")
    if len(value) != 64 or set(value) - _HEX64:
        raise FeatureCacheAuthorizationError(
            spec.name,
            None,
            value,
            f"grant feature_cache_keys[{entry_name!r}] is not a 64-hex key",
        )
    return value


def assert_cache_authorized(
    variant: str,
    root: str | Path,
    grant: dict[str, Any],
    *,
    grant_key: str | None = None,
) -> None:
    """Refuse fatally when the mounted cache key is not the grant-pinned key.

    "The cache present at the mounted path" means the keyed directories under
    ``<root>/<variant>/`` plus the ``LATEST`` pointer. No cache present means
    nothing to refuse - the integrity path then decides MISS vs HIT. A present
    cache whose key differs from the grant's pin raises
    ``FeatureCacheAuthorizationError`` before any science. A ``LATEST``
    pointer naming a different key refuses even when the granted key's
    directory also exists, because discovery-mode consumption would serve the
    unauthorized cache.
    """
    spec = variant_spec(variant)
    expected = authorized_key(spec.name, grant, grant_key=grant_key)
    variant_dir = Path(root) / spec.name
    if not variant_dir.is_dir():
        return
    # The live pointer must name the granted key: a LATEST pointing elsewhere
    # means discovery-mode consumption would serve an unauthorized cache.
    latest = _read_latest_key(variant_dir)
    if latest is not None and latest != expected:
        raise FeatureCacheAuthorizationError(
            spec.name,
            expected,
            latest,
            "mounted cache LATEST key is not the grant-pinned key",
        )
    present = _keyed_dirs(variant_dir) | ({latest} if latest is not None else set())
    if present and expected not in present:
        raise FeatureCacheAuthorizationError(
            spec.name,
            expected,
            min(present),
            "mounted cache key is not the grant-pinned key",
        )
