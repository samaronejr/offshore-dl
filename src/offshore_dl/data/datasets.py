"""PyTorch Dataset implementations for all experimental tracks.

- ``ThreeWDataset`` — 3W v2.0.0 anomaly classification (T02)
- ``ThreeWFeatureDataset`` — 3W with statistical feature extraction (T02-v2)
- ``CDFDataset`` — CDF unsupervised anomaly discovery (T03)
- ``GanymedeDataset`` — NSTA Ganymede gas production forecasting (T04)
- ``SPEBergDataset`` — SPE Bergen Eagle Ford shale gas production forecasting (T05)
- ``VolveDataset`` — Volve Norwegian North Sea oil production forecasting (T06)
- ``InnerMongoliaDataset`` — Inner Mongolia gas production forecasting (T07)
"""

from __future__ import annotations

import logging
from copy import deepcopy
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.base import BaseDataset
from offshore_dl.data.forecasting_target_scale import (
    ForecastingTargetContractError,
    ForecastWindowSpec,
    complete_target_samples,
    non_shutdown_target_samples,
    snapshot_dataset_raw_targets,
)
from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ForecastingSplitIdentity,
    ForecastingWellSelection,
    RequestedWells,
    build_forecasting_dataset_split_identity,
    resolve_forecasting_well_selection,
    selected_well_paths,
)
from offshore_dl.data.feature_schema import (
    IMPUTATION_POLICY,
    FeatureSchema,
    FeatureSchemaSpec,
    FittedInputImputer,
    build_feature_schema,
)
from offshore_dl.data.missingness import (
    MissingnessLayout,
    align_missingness_frame,
    align_well_missingness,
    fit_profiled_input_imputer,
    profiled_imputation_batch,
    transform_profiled_values,
)
from offshore_dl.data.profiled_features import (
    Float32Matrix,
    ProfiledFeatureBlock,
    ProfiledFeatureRange,
    fit_profiled_feature_ranges,
    profiled_feature_block,
    transform_profiled_feature_block,
)
from offshore_dl.data.preprocess_3w import SENSOR_COLUMNS
from offshore_dl.data.preprocessing_schema import (
    PreprocessingContractError,
    validate_preprocessing_config,
)
from offshore_dl.data.transforms import sliding_window_segmentation
from offshore_dl.evaluation.three_w_identity import (
    ThreeWPrivateLocator,
    normalize_source_relative_path,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    PredictionContractError,
    SourceTreeKind,
    ThreeWPredictionMetadata,
)
from offshore_dl.utils.config import load_merged_config

logger = logging.getLogger(__name__)


class _ThreeWWindow(TypedDict):
    start: int
    end: int
    file: str
    class_id: int
    label: int
    well_id: str
    source_type: str
    instance_id: str
    source_relative_path: str
    source_tree_kind: SourceTreeKind


class _ProfiledForecastingDataset:
    cfg: DictConfig
    selection: ForecastingWellSelection
    split_identity: ForecastingSplitIdentity
    _samples: list[tuple[int, int]] = []
    input_window: int = 0
    _profiled_arrays: list[np.ndarray] = []
    _arrays: list[np.ndarray] = []
    missingness_layout: MissingnessLayout = MissingnessLayout(("pending",))
    feature_columns: list[str] = []
    imputation_metadata: list[dict[str, ContractValue]] = []

    def production_state_metadata(
        self,
        *,
        well_name: str,
        start: int,
        target_start: int,
        target_data: np.ndarray,
    ) -> dict[str, object]:
        if not hasattr(self, "cfg"):
            return {}
        raw_policy = OmegaConf.to_container(
            self.cfg.data.production_state_policy,
            resolve=True,
        )
        if not isinstance(raw_policy, dict):
            raise PreprocessingContractError(
                "invalid_policy",
                "data.production_state_policy",
                "expected object",
            )
        comparison = raw_policy.get("comparison")
        if not isinstance(comparison, dict):
            raise PreprocessingContractError(
                "invalid_policy",
                "data.production_state_policy.comparison",
                "expected object",
            )
        operator = comparison.get("operator")
        threshold = comparison.get("threshold")
        if (
            operator != "greater_than"
            or isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or raw_policy.get("temporal_rule") != "pointwise"
            or raw_policy.get("equality_rule") != "nonproductive"
            or raw_policy.get("below_threshold_rule") != "nonproductive"
            or raw_policy.get("nonfinite_rule") != "unknown"
        ):
            raise PreprocessingContractError(
                "invalid_policy",
                "data.production_state_policy",
                "unsupported production-state rule",
            )
        states = np.full(target_data.shape, "unknown", dtype=object)
        finite = np.isfinite(target_data)
        states[finite & (target_data > float(threshold))] = "productive"
        states[finite & (target_data <= float(threshold))] = "nonproductive"
        origin_id = f"{self.selection.dataset_name}:{well_name}:origin:{target_start}"
        logical_sample_id = f"{self.selection.dataset_name}:{well_name}:sample:{start}"
        point_identity = [
            {
                "logical_sample_id": logical_sample_id,
                "forecast_origin_id": origin_id,
                "horizon_offset": offset,
            }
            for offset in range(target_data.size)
        ]
        target_policy = raw_policy.get("target")
        if not isinstance(target_policy, dict):
            raise PreprocessingContractError(
                "invalid_policy",
                "data.production_state_policy.target",
                "expected object",
            )
        return {
            "production_state": list(states),
            "forecast_point_identity": point_identity,
            "production_state_policy": raw_policy,
            "production_state_source": (
                f"configs/data/{self.selection.dataset_name}.yaml:"
                "data.production_state_policy"
            ),
            "raw_target_identity": target_policy.get("identity"),
            "raw_target_unit": target_policy.get("unit"),
        }

    def fit_input_imputer(self, training_rows: list[tuple[int, int]]) -> None:
        if not training_rows:
            raise PreprocessingContractError(
                "empty_training_rows",
                "train_input_imputation.fit_scope",
                "expected training rows only",
            )
        values = np.stack(
            [self._profiled_arrays[well_idx][row_idx] for well_idx, row_idx in training_rows]
        )
        imputer = fit_profiled_input_imputer(values, self.missingness_layout)
        self._arrays = [
            transform_profiled_values(values, self.missingness_layout, imputer).astype(
                np.float32, copy=False
            )
            for values in self._profiled_arrays
        ]
        self.imputation_metadata = [
            {
                "feature_name": channel.feature_name,
                "fill_value": channel.fill_value,
                "training_observation_count": channel.training_observation_count,
                "reason": channel.reason,
            }
            for channel in imputer.channels
        ]

    def fit_input_imputer_for_samples(self, sample_indices: list[int]) -> None:
        rows: set[tuple[int, int]] = set()
        for sample_index in sample_indices:
            well_idx, start = self._samples[sample_index]
            rows.update(
                (well_idx, row_idx)
                for row_idx in range(start, start + self.input_window)
            )
        self.fit_input_imputer(sorted(rows))


def _cfg_get(node, key: str, default=None):
    if node is None:
        return default
    if isinstance(node, dict):
        return node.get(key, default)
    try:
        if key in node:
            return node[key]
    except (TypeError, KeyError, AttributeError):
        pass
    return getattr(node, key, default)


def _resolve_target_col_idx(
    *,
    dataset_name: str,
    target_col: str,
    common_columns: list[str],
) -> int:
    """Resolve a forecasting target column without silently changing target."""
    if target_col in common_columns:
        return common_columns.index(target_col)

    raise ForecastingTargetContractError(
        dataset_name,
        "<aligned schema>",
        target_col,
        tuple(common_columns),
    )


def _validated_shutdown_threshold(cfg: DictConfig) -> float:
    policy = validate_preprocessing_config(cfg).forecasting_policy
    if policy is None:
        raise PreprocessingContractError(
            "missing_policy",
            "data.preprocessing_contract",
            "forecasting dataset requires a forecasting preprocessing policy",
        )
    return policy.shutdown_threshold


def _declared_forecasting_columns(
    cfg: DictConfig,
    well_data: list[tuple[str, pd.DataFrame]],
) -> tuple[str, ...]:
    configured = cfg.data.get("feature_columns")
    configured_columns = (
        tuple(str(column) for column in configured) if configured is not None else ()
    )
    observed_order: list[str] = []
    for _well_name, frame in well_data:
        for raw_column in frame.columns:
            column = str(raw_column)
            if column.endswith(("__was_missing", "__was_absent")):
                continue
            if column not in observed_order:
                observed_order.append(column)
    if configured_columns:
        declared = configured_columns + tuple(
            column for column in observed_order if column not in configured_columns
        )
    else:
        declared = tuple(observed_order)
    if not declared:
        raise PreprocessingContractError(
            "empty_features",
            "data.preprocessing_contract.ordered_feature_policy",
            "profile must declare at least one forecasting feature",
        )
    return declared


def _prepare_forecasting_missingness(
    cfg: DictConfig,
    well_data: list[tuple[str, pd.DataFrame]],
    input_window: int,
) -> tuple[
    MissingnessLayout,
    list[np.ndarray],
    list[np.ndarray],
    FeatureSchema,
]:
    contract = validate_preprocessing_config(cfg)
    base_columns = _declared_forecasting_columns(cfg, well_data)
    aligned = align_well_missingness(well_data, base_columns)
    arrays: list[np.ndarray] = []
    for values in aligned.profiled_arrays:
        batch = profiled_imputation_batch(values, aligned.layout)
        arrays.append(
            np.concatenate(
                (
                    np.nan_to_num(batch.values, nan=0.0, posinf=0.0, neginf=0.0),
                    batch.missing_mask.astype(np.float64),
                    batch.absent_mask.astype(np.float64),
                ),
                axis=1,
            ).astype(np.float32, copy=False)
        )
    schema = build_feature_schema(
        FeatureSchemaSpec(
            base_feature_names=aligned.layout.base_columns,
            missing_indicator_features=aligned.layout.base_columns,
            absent_indicator_features=aligned.layout.base_columns,
            target_identity=contract.target.identity,
            target_unit=contract.target.unit,
            preprocessing_schema_version=contract.preprocessing_schema_version,
            preprocessing_profile=contract.preprocessing_profile,
            preprocessing_profile_version=contract.preprocessing_profile_version,
            missingness_profile=contract.missingness_profile.name,
            missingness_profile_version=contract.missingness_profile.version,
            imputation_policy=contract.imputation_policy,
            model_input_shape=(input_window, len(aligned.layout.ordered_columns)),
        )
    )
    return aligned.layout, list(aligned.profiled_arrays), arrays, schema


def _target_observation_counts(
    samples: list[tuple[int, int]],
    raw_targets: list[np.ndarray],
    window: ForecastWindowSpec,
) -> tuple[int, int, int]:
    observed = sum(int(np.isfinite(values).sum()) for values in raw_targets)
    total = sum(int(values.size) for values in raw_targets)
    excluded_windows = sum(
        int(
            not np.isfinite(raw_targets[well_idx][window.target_slice(start)]).all()
        )
        for well_idx, start in samples
    )
    return observed, total - observed, excluded_windows


def _exclude_profiled_nonfinite_target_samples(
    samples: list[tuple[int, int]],
    well_data: list[tuple[str, pd.DataFrame]],
    raw_targets: list[np.ndarray],
    target_column: str,
    window: ForecastWindowSpec,
) -> list[tuple[int, int]]:
    missing_indicator = f"{target_column}__was_missing"
    absent_indicator = f"{target_column}__was_absent"
    if all(
        missing_indicator in frame.columns and absent_indicator in frame.columns
        for _well_name, frame in well_data
    ):
        return complete_target_samples(samples, raw_targets, window)
    return samples


def _reject_shutdown_only_population(
    selection: ForecastingWellSelection,
    raw_targets: list[np.ndarray],
    window: ForecastWindowSpec,
    shutdown_threshold: float,
) -> None:
    saw_shutdown_window = False
    for targets in raw_targets:
        total_needed = window.input_window + window.gap + window.horizon
        for start in range(0, max(0, len(targets) - total_needed + 1)):
            target = targets[window.target_slice(start)]
            if not np.isfinite(target).all():
                continue
            if not np.equal(target, shutdown_threshold).all():
                return
            saw_shutdown_window = True
    if saw_shutdown_window:
        raise PreprocessingContractError(
            "shutdown_only_population",
            f"{selection.dataset_name}.selected_wells",
            f"selected={list(selection.selected_wells)!r}; reason=shutdown-only target windows",
        )


class ThreeWDataset(BaseDataset):
    """3W v2.0.0 anomaly detection/classification dataset.

    Loads preprocessed parquet instances, applies sliding window segmentation,
    and returns ``(tensor[w, n_vars], label: int, metadata: dict)`` tuples.

    Handles variable sensor availability with explicit missing/absent indicators
    and runner-triggered, training-split input imputation.

    Args:
        config: Path to 3W YAML config or pre-loaded DictConfig.
        base_config: Path to base config (for resolving interpolations).
        window_size: Override window size from config.
        window_stride: Override window stride from config.
        cache_in_memory: Whether to cache all data in RAM.
    """

    def __init__(
        self,
        config: str | Path | DictConfig,
        base_config: str | Path = "configs/base.yaml",
        window_size: int | None = None,
        window_stride: int | None = None,
        cache_in_memory: bool | None = None,
        class_ids: list[int] | None = None,
        max_instances_per_class: int | None = None,
    ) -> None:
        self._canonical_data_root: Path | None = None
        if isinstance(config, (str, Path)):
            config_path = Path(config)
            repository_root = Path(__file__).resolve().parents[3]
            canonical_config = (
                repository_root / "configs/data/3w.yaml"
            ).resolve()
            if config_path.is_absolute() and config_path.resolve() == canonical_config:
                self._canonical_data_root = repository_root
            self.cfg = load_merged_config(base_config, config)
        else:
            self.cfg = config

        self.window_size = window_size or self.cfg.data.preprocessing.window_size
        self.window_stride = window_stride or self.cfg.data.preprocessing.window_stride

        # Use sensor columns from config or default
        base_sensor_columns = tuple(
            self.cfg.data.get("sensor_columns", SENSOR_COLUMNS)
        )
        self.base_sensor_columns = list(base_sensor_columns)
        self.missingness_layout = MissingnessLayout(base_sensor_columns)
        self.sensor_columns = list(self.missingness_layout.ordered_columns)
        self.feature_columns = list(self.sensor_columns)
        contract = (
            validate_preprocessing_config(self.cfg)
            if self.cfg.data.get("preprocessing_contract") is not None
            else None
        )
        self.feature_schema = build_feature_schema(
            FeatureSchemaSpec(
                base_feature_names=base_sensor_columns,
                missing_indicator_features=base_sensor_columns,
                absent_indicator_features=base_sensor_columns,
                target_identity=(
                    contract.target.identity
                    if contract is not None
                    else "nonclaim_3w_folder_class"
                ),
                target_unit=None,
                preprocessing_schema_version=(
                    contract.preprocessing_schema_version
                    if contract is not None
                    else 1
                ),
                preprocessing_profile=(
                    contract.preprocessing_profile
                    if contract is not None
                    else "nonclaim_runtime_profile"
                ),
                preprocessing_profile_version=(
                    contract.preprocessing_profile_version
                    if contract is not None
                    else 1
                ),
                missingness_profile=(
                    contract.missingness_profile.name
                    if contract is not None
                    else "runtime_missingness_indicators"
                ),
                missingness_profile_version=(
                    contract.missingness_profile.version
                    if contract is not None
                    else 1
                ),
                imputation_policy=(
                    contract.imputation_policy
                    if contract is not None
                    else IMPUTATION_POLICY
                ),
                model_input_shape=(
                    self.window_size,
                    len(self.missingness_layout.ordered_columns),
                ),
            )
        )
        self.n_vars = len(self.sensor_columns)

        should_cache = cache_in_memory
        if should_cache is None:
            should_cache = self.cfg.data.preprocessing.get("cache_in_memory", True)
        self._cache_in_memory = should_cache
        self._class_ids = class_ids
        self._max_instances_per_class = max_instances_per_class

        # Build instance index
        self._instances: list[dict[str, object]] = []
        self._windows: list[_ThreeWWindow] = []
        self._data_cache: dict[str, pd.DataFrame] = {}
        self._profiled_feature_cache: dict[str, ProfiledFeatureBlock] = {}
        self._input_imputer: FittedInputImputer | None = None
        self.overflow_imputed_count = 0
        self.imputation_metadata: list[dict[str, ContractValue]] = []
        self.source_tree_kind: SourceTreeKind = "processed"
        self._source_root = Path()

        self._build_index()

    def _build_index(self) -> None:
        """Scan processed parquet directory and build window index."""
        processed_dir = Path(self.cfg.data.paths.processed)
        if self._canonical_data_root is not None and not processed_dir.is_absolute():
            processed_dir = self._canonical_data_root / processed_dir
        processed_dir = processed_dir.resolve()

        if not processed_dir.exists():
            raw_dir = Path(self.cfg.data.paths.raw)
            if self._canonical_data_root is not None and not raw_dir.is_absolute():
                raw_dir = self._canonical_data_root / raw_dir
            processed_dir = raw_dir.resolve()
            self.source_tree_kind = "raw_fallback"
            logger.info("Processed dir not found, using raw: %s", processed_dir)
        self._source_root = processed_dir

        class_range = (
            self._class_ids if self._class_ids else range(self.cfg.data.n_classes)
        )

        for class_id in class_range:
            class_dir = processed_dir / str(class_id)
            if not class_dir.exists():
                continue

            parquet_files_all = sorted(class_dir.glob("*.parquet"))
            if self._max_instances_per_class is not None:
                parquet_files_all = parquet_files_all[: self._max_instances_per_class]

            for pf in parquet_files_all:
                resolved_source = pf.resolve()
                try:
                    source_relative_path = normalize_source_relative_path(
                        resolved_source.relative_to(self._source_root).as_posix()
                    )
                except (ValueError, PredictionContractError) as error:
                    raise ValueError(
                        f"3W source escapes selected root: {resolved_source}"
                    ) from error
                instance_id = pf.stem
                well_id = (
                    instance_id.split("_")[0] if "_" in instance_id else instance_id
                )
                source_type = (
                    "simulated"
                    if instance_id.startswith("SIMULATED")
                    else "drawn"
                    if instance_id.startswith("DRAWN")
                    else "real"
                )

                # Read to compute window count
                df = self._load_instance(pf)
                if df is None:
                    continue

                profiled = self._extract_profiled_features(df)
                self._profiled_feature_cache[str(pf)] = profiled
                self.overflow_imputed_count += profiled.overflow_imputed_count

                # Use folder-level class_id as the window label, including
                # pre-fault prefixes. Do not switch to per-timestep class
                # columns, which include transient states like 101+.
                windows = sliding_window_segmentation(
                    profiled.values,
                    self.window_size,
                    self.window_stride,
                    labels=None,
                )

                for raw_window in windows:
                    start = raw_window.get("start")
                    end = raw_window.get("end")
                    if (
                        isinstance(start, bool)
                        or not isinstance(start, int)
                        or isinstance(end, bool)
                        or not isinstance(end, int)
                    ):
                        raise ValueError("3W window boundaries must be integers")
                    self._windows.append(
                        {
                            "start": start,
                            "end": end,
                            "file": str(pf),
                            "class_id": class_id,
                            "label": class_id,
                            "well_id": well_id,
                            "source_type": source_type,
                            "instance_id": instance_id,
                            "source_relative_path": source_relative_path,
                            "source_tree_kind": self.source_tree_kind,
                        }
                    )

                if self._cache_in_memory:
                    self._data_cache[str(pf)] = df

        logger.info(
            "ThreeWDataset: %d windows from %d class directories, w=%d, s=%d",
            len(self._windows),
            self.cfg.data.n_classes,
            self.window_size,
            self.window_stride,
        )

    def _load_instance(self, path: Path) -> pd.DataFrame | None:
        """Load a single parquet instance."""
        try:
            df = pd.read_parquet(path)
            if "timestamp" in df.columns:
                df = df.set_index("timestamp")
            return df
        except Exception as e:
            logger.error("Failed to load %s: %s", path, e)
            return None

    def _extract_profiled_features(self, df: pd.DataFrame) -> ProfiledFeatureBlock:
        expected = frozenset(self.missingness_layout.ordered_columns)
        feature_columns = [column for column in df.columns if column in expected]
        aligned = align_missingness_frame(
            df.loc[:, feature_columns],
            self.base_sensor_columns,
        )
        return profiled_feature_block(aligned, self.missingness_layout)

    def _unimputed_feature_array(
        self,
        block: ProfiledFeatureBlock,
    ) -> Float32Matrix:
        width = len(self.missingness_layout.base_columns)
        assembled = np.empty((block.values.shape[0], width * 3), dtype=np.float32)
        assembled[:, :width] = block.values
        assembled[:, width : 2 * width] = block.missing_mask
        assembled[:, 2 * width :] = block.absent_mask
        if np.any(np.isinf(assembled)):
            raise PreprocessingContractError(
                "nonfinite_model_input",
                "assembled",
                "overflow must be governed before float32 assembly",
            )
        return assembled

    def fit_input_imputer_for_samples(self, sample_indices: list[int]) -> None:
        ranges: list[ProfiledFeatureRange] = []
        for sample_index in sample_indices:
            window = self._windows[sample_index]
            profiled = self._profiled_feature_cache[window["file"]]
            ranges.append((profiled, window["start"], window["end"]))
        if not ranges:
            raise PreprocessingContractError(
                "empty_training_rows",
                "train_input_imputation.fit_scope",
                "expected training windows only",
            )
        imputer = fit_profiled_feature_ranges(
            ranges,
            self.missingness_layout,
        )
        self._input_imputer = imputer
        self.imputation_metadata = [
            {
                "feature_name": channel.feature_name,
                "fill_value": channel.fill_value,
                "training_observation_count": channel.training_observation_count,
                "reason": channel.reason,
            }
            for channel in imputer.channels
        ]

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, int, dict[str, object]]:
        """Return a single windowed sample.

        Returns:
            Tuple of (features[w, n_vars], label, metadata).
        """
        tensor, metadata = self.prediction_item(index)
        return tensor, self.target_item(index), dict(metadata)

    def prediction_item(
        self,
        index: int,
    ) -> tuple[torch.Tensor, ThreeWPredictionMetadata]:
        window_block, metadata = self._profiled_window_item(index)
        if self._input_imputer is None:
            window_data = self._unimputed_feature_array(window_block)
        else:
            window_data = transform_profiled_feature_block(
                window_block,
                self.missingness_layout,
                self._input_imputer,
            )
        if np.any(~np.isfinite(window_data)):
            raise PreprocessingContractError(
                "nonfinite_model_input",
                "prediction_item",
                "assembled model input must contain only finite values",
            )

        return torch.from_numpy(window_data), metadata

    def descriptor_item(
        self,
        index: int,
    ) -> tuple[Float32Matrix, ThreeWPredictionMetadata]:
        """Return the descriptor-extraction input for one window.

        Descriptors are precomputed before any fold-local imputer exists, so no
        imputer is consulted and unobserved base values stay NaN. That is the
        historical policy: ``extract_window_features`` propagates NaN through
        every statistic and zeroes the resulting descriptors in its own output
        guard, so an unobserved channel contributes an all-zero descriptor
        column. Filling the input instead would silently rewrite descriptors for
        every window carrying ordinary missingness.

        This is deliberately not the model-input boundary. ``prediction_item``
        keeps that role and still rejects NaN or infinity.
        """
        window_block, metadata = self._profiled_window_item(index)
        return self._unimputed_feature_array(window_block), metadata

    def _profiled_window_item(
        self,
        index: int,
    ) -> tuple[ProfiledFeatureBlock, ThreeWPredictionMetadata]:
        w = self._windows[index]
        profiled = self._profiled_feature_cache[w["file"]]
        window_block = ProfiledFeatureBlock(
            profiled.values[w["start"] : w["end"]],
            profiled.missing_mask[w["start"] : w["end"]],
            profiled.absent_mask[w["start"] : w["end"]],
            0,
        )
        metadata: ThreeWPredictionMetadata = {
            "well_id": w["well_id"],
            "class_id": w["class_id"],
            "source_type": w["source_type"],
            "instance_id": w["instance_id"],
            "window_start": w["start"],
            "window_end": w["end"],
            "source_tree_kind": self.source_tree_kind,
            "source_relative_path": w["source_relative_path"],
        }
        return window_block, metadata

    def target_item(self, index: int) -> int:
        window = self._windows[index]
        return int(window.get("label", window["class_id"]))

    def sample_locator(self, index: int) -> ThreeWPrivateLocator:
        window = self._windows[index]
        return ThreeWPrivateLocator(
            source_tree_kind=window["source_tree_kind"],
            source_relative_path=window["source_relative_path"],
            source_type=window["source_type"],
            instance_id=window["instance_id"],
            window_start=int(window["start"]),
            window_end=int(window["end"]),
        )

    def __len__(self) -> int:
        return len(self._windows)

    def get_metadata(self) -> dict:
        """Return dataset-level metadata."""
        class_counts = {}
        for w in self._windows:
            cls = w["class_id"]
            class_counts[cls] = class_counts.get(cls, 0) + 1
        profiled_cache_nbytes = sum(
            block.values.nbytes
            + block.missing_mask.nbytes
            + block.absent_mask.nbytes
            for block in self._profiled_feature_cache.values()
        )

        return {
            "class": "ThreeWDataset",
            "length": len(self),
            "n_vars": self.n_vars,
            "window_size": self.window_size,
            "window_stride": self.window_stride,
            "class_counts": class_counts,
            "sensor_columns": self.sensor_columns,
            "feature_columns": list(self.feature_columns),
            "feature_schema_hash": self.feature_schema.feature_schema_hash,
            "profiled_cache_entry_count": len(self._profiled_feature_cache),
            "profiled_cache_nbytes": profiled_cache_nbytes,
            "descriptor_cache_entry_count": 0,
            "descriptor_cache_sample_shape": [],
            "descriptor_cache_dtype": None,
            "descriptor_cache_nbytes": 0,
            "transformed_window_cache_nbytes": 0,
            "overflow_imputed_count": self.overflow_imputed_count,
        }


class ThreeWFeatureDataset(BaseDataset):
    """3W dataset with statistical feature extraction.

    Wraps ``ThreeWDataset`` and replaces each ``(720, 27)`` raw window
    with a ``(14, 27)`` statistical feature matrix.  Each of the 14 rows
    is a statistical descriptor (mean, std, slope, …) computed per-sensor,
    compressing 720 timesteps into 14 features while keeping the
    ``(seq, n_vars)`` layout that LSTM / DeepONet / PatchTST expect.

    The feature extraction follows published 3W literature (Fernandes
    Junior et al., 2024) which achieved F1 ≈ 0.95 with statistical
    features + classical ML.

    Args:
        config: Forwarded to ``ThreeWDataset``.
        base_config: Forwarded to ``ThreeWDataset``.
        **kwargs: Extra keyword arguments forwarded to ``ThreeWDataset``.
    """

    def __init__(
        self,
        config: str | Path | DictConfig,
        base_config: str | Path = "configs/base.yaml",
        prediction_only: bool = False,
        **kwargs,
    ) -> None:
        from offshore_dl.data.feature_extractor import (
            N_FEATURES,
            extract_window_features,
        )

        self._inner = ThreeWDataset(config, base_config=base_config, **kwargs)
        self.n_features = N_FEATURES  # 14
        self.n_vars = self._inner.n_vars
        self.sensor_columns = self._inner.sensor_columns
        self.cfg = self._inner.cfg

        # Override window_size so models use n_features as sequence length
        self.window_size = N_FEATURES

        # Pre-compute ALL features at init — avoids per-getitem scipy calls
        n = len(self._inner)
        logger.info(
            "ThreeWFeatureDataset: pre-computing features for %d windows "
            "(720, %d) → (%d, %d) …",
            n,
            self.n_vars,
            self.n_features,
            self.n_vars,
        )
        self._feature_cache: list[np.ndarray] = [None] * n
        self._labels: list[int | None] = [None] * n
        self._metadata: list[ThreeWPredictionMetadata] = []

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i in range(n):
                descriptor_input, meta = self._inner.descriptor_item(i)
                self._feature_cache[i] = extract_window_features(descriptor_input)
                if not prediction_only:
                    self._labels[i] = self._inner.target_item(i)
                self._metadata.append(meta)
                if (i + 1) % 50000 == 0:
                    logger.info(
                        "  … extracted %d / %d (%.0f%%)", i + 1, n, 100 * (i + 1) / n
                    )

        logger.info(
            "ThreeWFeatureDataset: %d windows pre-computed",
            n,
        )

    def release_inner_cache(self) -> None:
        """Clear only wrapped DataFrames after descriptor precomputation.

        Compact profiled blocks and the window index remain intact because
        every later fold-local imputer fit requires them. Incomplete compact
        state is rejected before any cache is cleared.
        """
        if any(
            window["file"] not in self._inner._profiled_feature_cache
            for window in self._inner._windows
        ):
            raise PreprocessingContractError(
                "required_profiled_cache",
                "release_inner_cache",
                "compact profiled state is required for fold-local fitting",
            )
        self._inner._data_cache.clear()

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, int, dict[str, object]]:
        features, metadata = self.prediction_item(index)
        return features, self.target_item(index), dict(metadata)

    def prediction_item(
        self,
        index: int,
    ) -> tuple[torch.Tensor, ThreeWPredictionMetadata]:
        features = self._feature_cache[index]
        return torch.from_numpy(features), self._metadata[index]

    def target_item(self, index: int) -> int:
        target = self._labels[index]
        if target is None:
            target = self._inner.target_item(index)
            self._labels[index] = target
        return target

    def sample_locator(self, index: int) -> ThreeWPrivateLocator:
        return self._inner.sample_locator(index)

    @property
    def source_tree_kind(self) -> SourceTreeKind:
        return self._inner.source_tree_kind

    def __len__(self) -> int:
        return len(self._inner)

    def get_metadata(self) -> dict:
        meta = self._inner.get_metadata()
        descriptor_cache_nbytes = sum(array.nbytes for array in self._feature_cache)
        descriptor_shape = (
            list(self._feature_cache[0].shape) if self._feature_cache else []
        )
        descriptor_dtype = (
            str(self._feature_cache[0].dtype) if self._feature_cache else None
        )
        meta["class"] = "ThreeWFeatureDataset"
        meta["n_features"] = self.n_features
        meta["original_window_size"] = self._inner.window_size
        meta["descriptor_cache_entry_count"] = len(self._feature_cache)
        meta["descriptor_cache_sample_shape"] = descriptor_shape
        meta["descriptor_cache_dtype"] = descriptor_dtype
        meta["descriptor_cache_nbytes"] = descriptor_cache_nbytes
        return meta


class ThreeWWindowDataset(ThreeWFeatureDataset):
    """3W feature dataset with a configurable raw window size."""

    def __init__(
        self,
        config: str | Path | DictConfig,
        base_config: str | Path = "configs/base.yaml",
        window_size: int | None = None,
        **kwargs,
    ) -> None:
        if window_size is not None:
            kwargs["window_size"] = window_size
        super().__init__(config, base_config=base_config, **kwargs)
        self.raw_window_size = self._inner.window_size

    def get_metadata(self) -> dict:
        meta = super().get_metadata()
        meta["class"] = "ThreeWWindowDataset"
        return meta


class ThreeWMultiScaleDataset(BaseDataset):
    """3W dataset with stacked multi-scale statistical descriptors."""

    def __init__(
        self,
        config: str | Path | DictConfig,
        base_config: str | Path = "configs/base.yaml",
        **kwargs,
    ) -> None:
        from offshore_dl.data.feature_extractor import (
            MultiScaleFeatureExtractor,
            N_FEATURES,
        )

        self._inner = ThreeWDataset(config, base_config=base_config, **kwargs)
        self.cfg = self._inner.cfg
        self.n_vars = self._inner.n_vars
        self.sensor_columns = self._inner.sensor_columns
        self.scales = list(
            self.cfg.data.preprocessing.get("feature_scales", [360, 720])
        )
        self.extractor = MultiScaleFeatureExtractor(scales=self.scales)
        self.n_features = N_FEATURES * len(self.scales)
        self.window_size = self.n_features

        n = len(self._inner)
        logger.info(
            "ThreeWMultiScaleDataset: pre-computing features for %d windows %s → (%d, %d) …",
            n,
            self.scales,
            self.n_features,
            self.n_vars,
        )
        self._feature_cache: list[np.ndarray] = [None] * n
        self._labels: list[int] = [0] * n
        self._metadata: list[dict] = [{}] * n

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i in range(n):
                raw_tensor, label, meta = self._inner[i]
                self._feature_cache[i] = self.extractor.extract(raw_tensor.numpy())
                self._labels[i] = label
                self._metadata[i] = meta
                if (i + 1) % 50000 == 0:
                    logger.info(
                        "  … extracted %d / %d (%.0f%%)", i + 1, n, 100 * (i + 1) / n
                    )

        logger.info("ThreeWMultiScaleDataset: %d windows pre-computed", n)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict]:
        features = self._feature_cache[index]
        return torch.from_numpy(features), self._labels[index], self._metadata[index]

    def __len__(self) -> int:
        return len(self._inner)

    def get_metadata(self) -> dict:
        meta = self._inner.get_metadata()
        meta["class"] = "ThreeWMultiScaleDataset"
        meta["n_features"] = self.n_features
        meta["feature_scales"] = list(self.scales)
        meta["original_window_size"] = self._inner.window_size
        return meta


class ThreeWWaveletDataset(ThreeWFeatureDataset):
    """3W dataset with statistical + wavelet energy features."""

    def __init__(
        self,
        config: str | Path | DictConfig,
        base_config: str | Path = "configs/base.yaml",
        **kwargs,
    ) -> None:
        from offshore_dl.data.feature_extractor import WaveletFeatureExtractor

        super().__init__(config, base_config=base_config, **kwargs)
        self.wavelet_scales = list(
            self.cfg.data.preprocessing.get("wavelet_scales", [30, 90, 180, 360])
        )
        self.wavelet_extractor = WaveletFeatureExtractor(scales=self.wavelet_scales)
        self.n_wavelet_features = len(self.wavelet_scales)
        self.n_stat_features = self.n_features
        self.n_features = self.n_stat_features + self.n_wavelet_features
        self.window_size = self.n_features
        self._wavelet_cache: list[np.ndarray | None] = [None] * len(self._inner)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict]:
        stat_features, label, metadata = super().__getitem__(index)
        wavelet_features = self._wavelet_cache[index]
        if wavelet_features is None:
            raw_tensor, _raw_label, _raw_meta = self._inner[index]
            wavelet_features = self.wavelet_extractor.extract(raw_tensor.numpy())
            self._wavelet_cache[index] = wavelet_features

        combined = np.concatenate(
            [stat_features.numpy(), wavelet_features],
            axis=0,
        ).astype(np.float32, copy=False)
        return torch.from_numpy(combined), label, metadata

    def get_metadata(self) -> dict:
        meta = super().get_metadata()
        meta["class"] = "ThreeWWaveletDataset"
        meta["n_features"] = self.n_features
        meta["n_stat_features"] = self.n_stat_features
        meta["n_wavelet_features"] = self.n_wavelet_features
        meta["wavelet_scales"] = list(self.wavelet_scales)
        meta.update(self.wavelet_extractor.metadata())
        return meta


class ThreeWPhysicsDataset(ThreeWFeatureDataset):
    """3W dataset with statistical + physics-informed cross-sensor features."""

    def __init__(
        self,
        config: str | Path | DictConfig,
        base_config: str | Path = "configs/base.yaml",
        **kwargs,
    ) -> None:
        from offshore_dl.data.feature_extractor import PhysicsFeatureExtractor

        super().__init__(config, base_config=base_config, **kwargs)
        self.physics_extractor = PhysicsFeatureExtractor(
            sensor_columns=self.sensor_columns
        )
        self.n_physics_features = 4
        self.n_stat_features = self.n_features
        self.n_features = self.n_stat_features
        self.n_vars = self.n_vars + self.n_physics_features
        self.window_size = self.n_features
        self._physics_cache: list[np.ndarray | None] = [None] * len(self._inner)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict]:
        stat_features, label, metadata = super().__getitem__(index)
        physics_features = self._physics_cache[index]
        if physics_features is None:
            raw_tensor, _raw_label, _raw_meta = self._inner[index]
            physics_features = self.physics_extractor.extract(raw_tensor.numpy())
            self._physics_cache[index] = physics_features

        combined = np.concatenate(
            [stat_features.numpy(), physics_features],
            axis=1,
        ).astype(np.float32, copy=False)
        return torch.from_numpy(combined), label, metadata

    def get_metadata(self) -> dict:
        meta = super().get_metadata()
        meta["class"] = "ThreeWPhysicsDataset"
        meta["n_features"] = self.n_features
        meta["n_stat_features"] = self.n_stat_features
        meta["n_physics_features"] = self.n_physics_features
        return meta


class CDFDataset(BaseDataset):
    """CDF unsupervised anomaly discovery dataset.

    Single compressor sensor data with no labels. Supports two modes:

    - **reconstruction**: input and target are the same window (autoencoder).
    - **prediction**: input is a window, target is the next ``h`` timesteps.

    Returns ``(input_tensor, target_tensor, metadata)`` — no label int.

    Args:
        config: Path to CDF YAML config or pre-loaded DictConfig.
        base_config: Path to base config.
        mode: ``"reconstruction"`` or ``"prediction"``. Overrides config.
        window_size: Override window size from config.
        window_stride: Override window stride from config.
    """

    def __init__(
        self,
        config: str | Path | DictConfig,
        base_config: str | Path = "configs/base.yaml",
        mode: str | None = None,
        window_size: int | None = None,
        window_stride: int | None = None,
    ) -> None:
        if isinstance(config, (str, Path)):
            self.cfg = load_merged_config(base_config, config)
        else:
            self.cfg = config

        self.mode = mode or self.cfg.data.preprocessing.get("mode", "reconstruction")
        self.window_size = window_size or self.cfg.data.preprocessing.window_size
        self.window_stride = window_stride or self.cfg.data.preprocessing.window_stride
        self.prediction_horizon = self.cfg.data.preprocessing.get(
            "prediction_horizon", 12
        )

        self._load_data()

    def _load_data(self) -> None:
        """Load the processed CDF parquet and build window index."""
        processed_dir = Path(self.cfg.data.paths.processed)
        processed_path = processed_dir / "cdf_processed.parquet"

        if not processed_path.exists():
            # Run preprocessing if not done yet
            from offshore_dl.data.preprocess_cdf import preprocess_cdf

            preprocess_cdf(self.cfg)

        self._df = pd.read_parquet(processed_path)
        self._values = self._df.values.astype(np.float32)
        self.n_vars = self._values.shape[1]
        self.columns = list(self._df.columns)

        # Replace any remaining NaN with 0
        np.nan_to_num(self._values, copy=False, nan=0.0)

        # Build window index
        n = len(self._values)
        if self.mode == "prediction":
            max_start = n - self.window_size - self.prediction_horizon
        else:
            max_start = n - self.window_size

        self._starts = list(range(0, max(0, max_start) + 1, self.window_stride))

        logger.info(
            "CDFDataset (%s): %d windows, w=%d, stride=%d, n_vars=%d",
            self.mode,
            len(self._starts),
            self.window_size,
            self.window_stride,
            self.n_vars,
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Return a single sample as ``(input, target, metadata)``."""
        start = self._starts[index]
        end = start + self.window_size

        input_data = self._values[start:end]
        input_tensor = torch.from_numpy(input_data.copy())

        if self.mode == "reconstruction":
            target_tensor = input_tensor.clone()
        else:  # prediction
            target_end = end + self.prediction_horizon
            target_data = self._values[end:target_end]
            target_tensor = torch.from_numpy(target_data.copy())

        metadata = {
            "well_id": "23-KA-9101",
            "window_start": start,
            "window_end": end,
            "mode": self.mode,
            "timestamp_start": str(self._df.index[start]),
            "timestamp_end": str(self._df.index[end - 1]),
        }

        return input_tensor, target_tensor, metadata

    def __len__(self) -> int:
        return len(self._starts)

    def get_metadata(self) -> dict:
        return {
            "class": "CDFDataset",
            "length": len(self),
            "n_vars": self.n_vars,
            "window_size": self.window_size,
            "window_stride": self.window_stride,
            "mode": self.mode,
            "columns": self.columns,
            "prediction_horizon": self.prediction_horizon
            if self.mode == "prediction"
            else None,
        }


class GanymedeDataset(_ProfiledForecastingDataset, BaseDataset):
    """NSTA Ganymede gas production forecasting dataset.

    Supports per-well and multi-well modes with configurable forecast horizons.

    Returns ``(input_tensor[w, n_vars], target_tensor[h], metadata)`` where
    the target is the gas production column over the forecast horizon.

    Args:
        config: Path to Ganymede YAML config or pre-loaded DictConfig.
        base_config: Path to base config.
        mode: ``"per_well"`` or ``"multi_well"``. Overrides config.
        well_name: Specific well to load (per_well mode only).
        horizon: Override forecast horizon from config.
        input_window: Override input window size from config.
    """

    def __init__(
        self,
        config: str | Path | DictConfig,
        base_config: str | Path = "configs/base.yaml",
        mode: str = "multi_well",
        well_name: RequestedWells = None,
        horizon: int | None = None,
        input_window: int | None = None,
        filter_shutdowns: bool = False,
    ) -> None:
        if isinstance(config, (str, Path)):
            self.cfg = load_merged_config(base_config, config)
        else:
            self.cfg = deepcopy(config)

        self.selection: ForecastingWellSelection = resolve_forecasting_well_selection(
            self.cfg, mode, well_name
        )
        self.mode = self.selection.well_mode
        self.well_name = (
            self.selection.selected_wells[0] if self.mode == "per_well" else None
        )
        OmegaConf.update(
            self.cfg,
            "data.preprocessing_contract.well_policy.mode",
            self.mode,
        )
        OmegaConf.update(
            self.cfg,
            "data.preprocessing_contract.well_policy.selected_wells",
            list(self.selection.selected_wells),
        )
        self.horizon = horizon or self.cfg.data.forecasting.default_horizon
        self.input_window = input_window or self.cfg.data.forecasting.input_window
        self.gap: int = self.cfg.data.forecasting.get("gap", 0)
        self.target_col = self.cfg.data.target_column
        self.shutdown_threshold = _validated_shutdown_threshold(self.cfg)
        self.filter_shutdowns = filter_shutdowns

        self._load_data()

    def _load_data(self) -> None:
        """Load processed Ganymede parquets and build sample index."""
        processed_dir = Path(self.cfg.data.paths.processed)

        if not processed_dir.exists() or not any(processed_dir.glob("*.parquet")):
            from offshore_dl.data.preprocess_ganymede import preprocess_ganymede

            preprocess_ganymede(self.cfg)

        # Load wells
        self._well_data: list[tuple[str, pd.DataFrame]] = []

        well_paths = selected_well_paths(processed_dir, self.selection)
        self.split_identity: ForecastingSplitIdentity = build_forecasting_dataset_split_identity(
            self.cfg,
            processed_dir,
            self.selection,
            input_window=self.input_window,
            horizon=self.horizon,
            gap=self.gap,
            filter_shutdowns=self.filter_shutdowns,
        )
        for name, path in well_paths:
            self._well_data.append((name, pd.read_parquet(path)))

        self._raw_targets = snapshot_dataset_raw_targets(
            self.__class__.__name__,
            self._well_data,
            self.target_col,
        )
        target_window = ForecastWindowSpec(self.input_window, self.gap, self.horizon)
        if self.filter_shutdowns:
            _reject_shutdown_only_population(
                self.selection,
                self._raw_targets,
                target_window,
                self.shutdown_threshold,
            )

        # Build sample index: (well_idx, start_idx)
        self._samples: list[tuple[int, int]] = []

        for well_idx, (name, df) in enumerate(self._well_data):
            n = len(df)
            total_needed = self.input_window + self.gap + self.horizon

            for start in range(0, max(0, n - total_needed + 1)):
                self._samples.append((well_idx, start))

        layout, self._profiled_arrays, self._arrays, self.feature_schema = _prepare_forecasting_missingness(
            self.cfg,
            self._well_data,
            self.input_window,
        )
        self.feature_columns = list(layout.ordered_columns)
        self.missingness_layout = layout
        self.imputation_metadata = []
        self._common_columns = list(layout.base_columns)
        (
            self.target_observation_count,
            self.target_unobserved_count,
            self.excluded_unobserved_target_windows,
        ) = _target_observation_counts(self._samples, self._raw_targets, target_window)
        self._samples = _exclude_profiled_nonfinite_target_samples(
            self._samples,
            self._well_data,
            self._raw_targets,
            self.target_col,
            target_window,
        )

        # Compute target column index in the ALIGNED column order.
        self._target_col_idx = _resolve_target_col_idx(
            dataset_name=self.__class__.__name__,
            target_col=self.target_col,
            common_columns=self._common_columns,
        )

        self.n_vars = len(self.feature_columns)

        # ── Filter shutdown windows ──
        if self.filter_shutdowns and self._arrays:
            original_n = len(self._samples)
            self._samples = non_shutdown_target_samples(
                self._samples,
                self._raw_targets,
                target_window,
                self.shutdown_threshold,
            )
            logger.info(
                "  Filtered shutdowns: %d → %d samples (%.0f%% removed)",
                original_n,
                len(self._samples),
                100 * (1 - len(self._samples) / original_n) if original_n > 0 else 0,
            )

        logger.info(
            "GanymedeDataset (%s): %d samples, %d wells, input=%d, horizon=%d, n_vars=%d",
            self.mode,
            len(self._samples),
            len(self._well_data),
            self.input_window,
            self.horizon,
            self.n_vars,
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Return a single forecasting sample."""
        well_idx, start = self._samples[index]
        well_name, _ = self._well_data[well_idx]
        arr = self._arrays[well_idx]
        input_end = start + self.input_window
        target_start = input_end + self.gap
        target_end = target_start + self.horizon

        # Input: all features over the input window
        input_data = arr[start:input_end]
        input_tensor = torch.from_numpy(input_data.copy())

        # Target: only the gas production column over the horizon
        target_data = self._raw_targets[well_idx][target_start:target_end]
        target_tensor = torch.from_numpy(target_data.copy())
        observed_target_mask = torch.isfinite(target_tensor)

        metadata = {
            "well_name": well_name,
            "well_idx": well_idx,
            "start_idx": start,
            "input_end": input_end,
            "target_start": target_start,
            "target_end": target_end,
            "gap": self.gap,
            "horizon": self.horizon,
            "mode": self.mode,
            "observed_target_mask": observed_target_mask,
            **_ProfiledForecastingDataset.production_state_metadata(
                self,
                well_name=well_name,
                start=start,
                target_start=target_start,
                target_data=target_data,
            ),
            **self.selection.metadata(),
            **self.split_identity.metadata(),
        }

        return input_tensor, target_tensor, metadata

    def __len__(self) -> int:
        return len(self._samples)

    def get_metadata(self) -> dict[str, ContractValue]:
        well_counts: dict[str, int] = {}
        for well_idx, _ in self._samples:
            name = self._well_data[well_idx][0]
            well_counts[name] = well_counts.get(name, 0) + 1

        well_count_metadata: dict[str, ContractValue] = dict(well_counts)
        return {
            "class": "GanymedeDataset",
            "length": len(self),
            "n_vars": self.n_vars,
            "feature_columns": list(self.feature_columns),
            "feature_schema_hash": self.feature_schema.feature_schema_hash,
            "target_observation_count": self.target_observation_count,
            "target_unobserved_count": self.target_unobserved_count,
            "excluded_unobserved_target_windows": self.excluded_unobserved_target_windows,
            "input_window": self.input_window,
            "horizon": self.horizon,
            "mode": self.mode,
            **self.selection.metadata(),
            **self.split_identity.metadata(),
            "well_counts": well_count_metadata,
        }


class SPEBergDataset(_ProfiledForecastingDataset, BaseDataset):
    """SPE Bergen Eagle Ford shale gas production forecasting dataset.

    Supports per-well and multi-well modes with configurable forecast horizons.
    Reads preprocessed per-well parquets from ``data/processed/spe_berg/``
    (produced by ``preprocess_spe_berg``).

    Returns ``(input_tensor[w, n_vars], target_tensor[h], metadata)`` where
    the target is the ``Gas_Volume_MMscf`` column over the forecast horizon.

    If the preprocessed parquets are missing, preprocessing is run automatically.

    Args:
        config: Path to SPE BERG YAML config or pre-loaded DictConfig.
        base_config: Path to base config.
        mode: ``"per_well"`` or ``"multi_well"``. Overrides config default.
        well_name: Specific well filename stem to load (per_well mode only,
            e.g. ``"well_1"``).
        horizon: Override forecast horizon from config.
        input_window: Override input window size from config.
        filter_shutdowns: If True, drop samples whose target window entirely
            equals the configured shutdown threshold.
    """

    def __init__(
        self,
        config: str | Path | DictConfig,
        base_config: str | Path = "configs/base.yaml",
        mode: str = "multi_well",
        well_name: RequestedWells = None,
        horizon: int | None = None,
        input_window: int | None = None,
        filter_shutdowns: bool = False,
    ) -> None:
        if isinstance(config, (str, Path)):
            self.cfg = load_merged_config(base_config, config)
        else:
            self.cfg = deepcopy(config)

        self.selection: ForecastingWellSelection = resolve_forecasting_well_selection(
            self.cfg, mode, well_name
        )
        self.mode = self.selection.well_mode
        self.well_name = (
            self.selection.selected_wells[0] if self.mode == "per_well" else None
        )
        OmegaConf.update(
            self.cfg,
            "data.preprocessing_contract.well_policy.mode",
            self.mode,
        )
        OmegaConf.update(
            self.cfg,
            "data.preprocessing_contract.well_policy.selected_wells",
            list(self.selection.selected_wells),
        )
        self.horizon = horizon or self.cfg.data.forecasting.default_horizon
        self.input_window = input_window or self.cfg.data.forecasting.input_window
        self.gap: int = self.cfg.data.forecasting.get("gap", 0)
        self.target_col = self.cfg.data.target_column
        self.shutdown_threshold = _validated_shutdown_threshold(self.cfg)
        self.filter_shutdowns = filter_shutdowns

        self._load_data()

    def _load_data(self) -> None:
        """Load processed SPE BERG parquets and build sample index."""
        processed_dir = Path(self.cfg.data.paths.processed)

        if not processed_dir.exists() or not any(processed_dir.glob("*.parquet")):
            from offshore_dl.data.preprocess_spe_berg import preprocess_spe_berg

            preprocess_spe_berg(self.cfg)

        # Load wells
        self._well_data: list[tuple[str, pd.DataFrame]] = []

        well_paths = selected_well_paths(processed_dir, self.selection)
        self.split_identity: ForecastingSplitIdentity = build_forecasting_dataset_split_identity(
            self.cfg,
            processed_dir,
            self.selection,
            input_window=self.input_window,
            horizon=self.horizon,
            gap=self.gap,
            filter_shutdowns=self.filter_shutdowns,
        )
        for name, path in well_paths:
            self._well_data.append((name, pd.read_parquet(path)))

        self._raw_targets = snapshot_dataset_raw_targets(
            self.__class__.__name__,
            self._well_data,
            self.target_col,
        )
        target_window = ForecastWindowSpec(self.input_window, self.gap, self.horizon)
        if self.filter_shutdowns:
            _reject_shutdown_only_population(
                self.selection, self._raw_targets,
                target_window, self.shutdown_threshold,
            )

        # Build sample index: (well_idx, start_idx)
        self._samples: list[tuple[int, int]] = []
        total_needed = self.input_window + self.gap + self.horizon

        for well_idx, (name, df) in enumerate(self._well_data):
            n = len(df)
            for start in range(0, max(0, n - total_needed + 1)):
                self._samples.append((well_idx, start))

        layout, self._profiled_arrays, self._arrays, self.feature_schema = _prepare_forecasting_missingness(
            self.cfg,
            self._well_data,
            self.input_window,
        )
        self.feature_columns = list(layout.ordered_columns)
        self.missingness_layout = layout
        self.imputation_metadata = []
        self._common_columns = list(layout.base_columns)
        (
            self.target_observation_count,
            self.target_unobserved_count,
            self.excluded_unobserved_target_windows,
        ) = _target_observation_counts(self._samples, self._raw_targets, target_window)
        self._samples = _exclude_profiled_nonfinite_target_samples(
            self._samples,
            self._well_data,
            self._raw_targets,
            self.target_col,
            target_window,
        )

        # Compute target column index in the ALIGNED column order.
        self._target_col_idx = _resolve_target_col_idx(
            dataset_name=self.__class__.__name__,
            target_col=self.target_col,
            common_columns=self._common_columns,
        )

        self.n_vars = len(self.feature_columns)

        # ── Filter shutdown windows ──
        if self.filter_shutdowns and self._arrays:
            original_n = len(self._samples)
            self._samples = non_shutdown_target_samples(
                self._samples,
                self._raw_targets,
                target_window,
                self.shutdown_threshold,
            )
            logger.info(
                "  Filtered shutdowns: %d → %d samples (%.0f%% removed)",
                original_n,
                len(self._samples),
                100 * (1 - len(self._samples) / original_n) if original_n > 0 else 0,
            )

        logger.info(
            "SPEBergDataset (%s): %d samples, %d wells, input=%d, horizon=%d, n_vars=%d",
            self.mode,
            len(self._samples),
            len(self._well_data),
            self.input_window,
            self.horizon,
            self.n_vars,
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Return a single forecasting sample.

        Returns:
            Tuple of ``(input_tensor[input_window, n_vars], target_tensor[horizon], metadata)``.
        """
        well_idx, start = self._samples[index]
        well_name, _ = self._well_data[well_idx]
        arr = self._arrays[well_idx]
        input_end = start + self.input_window
        target_start = input_end + self.gap
        target_end = target_start + self.horizon

        # Input: all features over the input window
        input_data = arr[start:input_end]
        input_tensor = torch.from_numpy(input_data.copy())

        # Target: only Gas_Volume_MMscf over the forecast horizon
        target_data = self._raw_targets[well_idx][target_start:target_end]
        target_tensor = torch.from_numpy(target_data.copy())
        observed_target_mask = torch.isfinite(target_tensor)

        metadata = {
            "well_name": well_name,
            "well_idx": well_idx,
            "start_idx": start,
            "input_end": input_end,
            "target_start": target_start,
            "target_end": target_end,
            "gap": self.gap,
            "horizon": self.horizon,
            "mode": self.mode,
            "observed_target_mask": observed_target_mask,
            **_ProfiledForecastingDataset.production_state_metadata(
                self,
                well_name=well_name,
                start=start,
                target_start=target_start,
                target_data=target_data,
            ),
            **self.selection.metadata(),
            **self.split_identity.metadata(),
        }

        return input_tensor, target_tensor, metadata

    def __len__(self) -> int:
        return len(self._samples)

    def get_metadata(self) -> dict[str, ContractValue]:
        """Return dataset-level metadata."""
        well_counts: dict[str, int] = {}
        for well_idx, _ in self._samples:
            name = self._well_data[well_idx][0]
            well_counts[name] = well_counts.get(name, 0) + 1

        well_count_metadata: dict[str, ContractValue] = dict(well_counts)
        return {
            "class": "SPEBergDataset",
            "length": len(self),
            "n_vars": self.n_vars,
            "feature_columns": list(self.feature_columns),
            "feature_schema_hash": self.feature_schema.feature_schema_hash,
            "target_observation_count": self.target_observation_count,
            "target_unobserved_count": self.target_unobserved_count,
            "excluded_unobserved_target_windows": self.excluded_unobserved_target_windows,
            "input_window": self.input_window,
            "horizon": self.horizon,
            "mode": self.mode,
            **self.selection.metadata(),
            **self.split_identity.metadata(),
            "well_counts": well_count_metadata,
            "target_col": self.target_col,
            "target_col_idx": self._target_col_idx,
        }


class VolveDataset(_ProfiledForecastingDataset, BaseDataset):
    """Volve Norwegian North Sea oil production forecasting dataset.

    Supports per-well and multi-well modes with configurable forecast horizons.
    Reads preprocessed per-well parquets from ``data/processed/volve/``
    (produced by ``preprocess_volve``).

    Returns ``(input_tensor[w, n_vars], target_tensor[h], metadata)`` where
    the target is the ``BORE_OIL_VOL`` column over the forecast horizon.

    If the preprocessed parquets are missing, preprocessing is run automatically.

    6 production wells from the Equinor Volve field (F-4 AH excluded —
    injection-only well with zero oil production).

    Args:
        config: Path to Volve YAML config or pre-loaded DictConfig.
        base_config: Path to base config.
        mode: ``"per_well"`` or ``"multi_well"``. Overrides config default.
        well_name: Specific well filename stem to load (per_well mode only,
            e.g. ``"NO_15_9-F-1_C"``).
        horizon: Override forecast horizon from config.
        input_window: Override input window size from config.
        filter_shutdowns: If True, drop samples whose target window entirely
            equals the configured shutdown threshold.
    """

    def __init__(
        self,
        config: str | Path | DictConfig,
        base_config: str | Path = "configs/base.yaml",
        mode: str = "multi_well",
        well_name: RequestedWells = None,
        horizon: int | None = None,
        input_window: int | None = None,
        filter_shutdowns: bool = False,
    ) -> None:
        if isinstance(config, (str, Path)):
            self.cfg = load_merged_config(base_config, config)
        else:
            self.cfg = deepcopy(config)

        self.selection: ForecastingWellSelection = resolve_forecasting_well_selection(
            self.cfg, mode, well_name
        )
        self.mode = self.selection.well_mode
        self.well_name = (
            self.selection.selected_wells[0] if self.mode == "per_well" else None
        )
        OmegaConf.update(
            self.cfg,
            "data.preprocessing_contract.well_policy.mode",
            self.mode,
        )
        OmegaConf.update(
            self.cfg,
            "data.preprocessing_contract.well_policy.selected_wells",
            list(self.selection.selected_wells),
        )
        self.horizon = horizon or self.cfg.data.forecasting.default_horizon
        self.input_window = input_window or self.cfg.data.forecasting.input_window
        self.gap: int = self.cfg.data.forecasting.get("gap", 0)
        self.target_col = self.cfg.data.target_column
        self.shutdown_threshold = _validated_shutdown_threshold(self.cfg)
        self.filter_shutdowns = filter_shutdowns

        self._load_data()

    def _load_data(self) -> None:
        """Load processed Volve parquets and build sample index."""
        processed_dir = Path(self.cfg.data.paths.processed)

        if not processed_dir.exists() or not any(processed_dir.glob("*.parquet")):
            from offshore_dl.data.preprocess_volve import preprocess_volve

            preprocess_volve(self.cfg)

        # Load wells
        self._well_data: list[tuple[str, pd.DataFrame]] = []

        well_paths = selected_well_paths(processed_dir, self.selection)
        self.split_identity: ForecastingSplitIdentity = build_forecasting_dataset_split_identity(
            self.cfg,
            processed_dir,
            self.selection,
            input_window=self.input_window,
            horizon=self.horizon,
            gap=self.gap,
            filter_shutdowns=self.filter_shutdowns,
        )
        for name, path in well_paths:
            self._well_data.append((name, pd.read_parquet(path)))

        self._raw_targets = snapshot_dataset_raw_targets(
            self.__class__.__name__,
            self._well_data,
            self.target_col,
        )
        target_window = ForecastWindowSpec(self.input_window, self.gap, self.horizon)
        if self.filter_shutdowns:
            _reject_shutdown_only_population(
                self.selection, self._raw_targets,
                target_window, self.shutdown_threshold,
            )

        # Build sample index: (well_idx, start_idx)
        self._samples: list[tuple[int, int]] = []
        total_needed = self.input_window + self.gap + self.horizon

        for well_idx, (name, df) in enumerate(self._well_data):
            n = len(df)
            for start in range(0, max(0, n - total_needed + 1)):
                self._samples.append((well_idx, start))

        layout, self._profiled_arrays, self._arrays, self.feature_schema = _prepare_forecasting_missingness(
            self.cfg,
            self._well_data,
            self.input_window,
        )
        self.feature_columns = list(layout.ordered_columns)
        self.missingness_layout = layout
        self.imputation_metadata = []
        self._common_columns = list(layout.base_columns)
        (
            self.target_observation_count,
            self.target_unobserved_count,
            self.excluded_unobserved_target_windows,
        ) = _target_observation_counts(self._samples, self._raw_targets, target_window)
        self._samples = _exclude_profiled_nonfinite_target_samples(
            self._samples,
            self._well_data,
            self._raw_targets,
            self.target_col,
            target_window,
        )

        # Compute target column index in the ALIGNED (sorted) column order.
        self._target_col_idx = _resolve_target_col_idx(
            dataset_name=self.__class__.__name__,
            target_col=self.target_col,
            common_columns=self._common_columns,
        )

        self.n_vars = len(self.feature_columns)

        # ── Filter shutdown windows ──
        if self.filter_shutdowns and self._arrays:
            original_n = len(self._samples)
            self._samples = non_shutdown_target_samples(
                self._samples,
                self._raw_targets,
                target_window,
                self.shutdown_threshold,
            )
            logger.info(
                "VolveDataset: filtered shutdowns: %d → %d samples (%.0f%% removed)",
                original_n,
                len(self._samples),
                100 * (1 - len(self._samples) / original_n) if original_n > 0 else 0,
            )

        logger.info(
            "VolveDataset (%s): %d samples, %d wells, input=%d, horizon=%d, n_vars=%d",
            self.mode,
            len(self._samples),
            len(self._well_data),
            self.input_window,
            self.horizon,
            self.n_vars,
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Return a single forecasting sample.

        Returns:
            Tuple of ``(input_tensor[input_window, n_vars], target_tensor[horizon], metadata)``.
        """
        well_idx, start = self._samples[index]
        well_name, _ = self._well_data[well_idx]
        arr = self._arrays[well_idx]
        input_end = start + self.input_window
        target_start = input_end + self.gap
        target_end = target_start + self.horizon

        # Input: all features over the input window
        input_data = arr[start:input_end]
        input_tensor = torch.from_numpy(input_data.copy())

        # Target: only BORE_OIL_VOL over the forecast horizon
        target_data = self._raw_targets[well_idx][target_start:target_end]
        target_tensor = torch.from_numpy(target_data.copy())
        observed_target_mask = torch.isfinite(target_tensor)

        metadata = {
            "well_name": well_name,
            "well_idx": well_idx,
            "start_idx": start,
            "input_end": input_end,
            "target_start": target_start,
            "target_end": target_end,
            "gap": self.gap,
            "horizon": self.horizon,
            "mode": self.mode,
            "observed_target_mask": observed_target_mask,
            **_ProfiledForecastingDataset.production_state_metadata(
                self,
                well_name=well_name,
                start=start,
                target_start=target_start,
                target_data=target_data,
            ),
            **self.selection.metadata(),
            **self.split_identity.metadata(),
        }

        return input_tensor, target_tensor, metadata

    def __len__(self) -> int:
        return len(self._samples)

    def get_metadata(self) -> dict[str, ContractValue]:
        """Return dataset-level metadata."""
        well_counts: dict[str, int] = {}
        for well_idx, _ in self._samples:
            name = self._well_data[well_idx][0]
            well_counts[name] = well_counts.get(name, 0) + 1

        well_count_metadata: dict[str, ContractValue] = dict(well_counts)
        return {
            "class": "VolveDataset",
            "length": len(self),
            "n_vars": self.n_vars,
            "feature_columns": list(self.feature_columns),
            "feature_schema_hash": self.feature_schema.feature_schema_hash,
            "target_observation_count": self.target_observation_count,
            "target_unobserved_count": self.target_unobserved_count,
            "excluded_unobserved_target_windows": self.excluded_unobserved_target_windows,
            "input_window": self.input_window,
            "horizon": self.horizon,
            "mode": self.mode,
            **self.selection.metadata(),
            **self.split_identity.metadata(),
            "well_counts": well_count_metadata,
            "target_col": self.target_col,
            "target_col_idx": self._target_col_idx,
        }


class InnerMongoliaDataset(_ProfiledForecastingDataset, BaseDataset):
    """Inner Mongolia Shanxi Formation gas production forecasting dataset.

    Supports per-well and multi-well modes with configurable forecast horizons.
    Reads preprocessed per-well parquets from ``data/processed/inner_mongolia/``
    (produced by ``preprocess_inner_mongolia``).

    Returns ``(input_tensor[w, n_vars], target_tensor[h], metadata)`` where
    the target is the ``daily_gas_volume_1e4m3`` column over the forecast horizon.

    If the preprocessed parquets are missing, preprocessing is run automatically.

    29 gas wells from the Inner Mongolia Shanxi Formation (56-14X excluded —
    only 177 production days, below the 180-day minimum).

    Args:
        config: Path to Inner Mongolia YAML config or pre-loaded DictConfig.
        base_config: Path to base config.
        mode: ``"per_well"`` or ``"multi_well"``. Overrides config default.
        well_name: Specific well filename stem to load (per_well mode only,
            e.g. ``"54-16X"``).
        horizon: Override forecast horizon from config.
        input_window: Override input window size from config.
        filter_shutdowns: If True, drop samples whose target window entirely
            equals the configured shutdown threshold.
    """

    def __init__(
        self,
        config: str | Path | DictConfig,
        base_config: str | Path = "configs/base.yaml",
        mode: str = "multi_well",
        well_name: RequestedWells = None,
        horizon: int | None = None,
        input_window: int | None = None,
        filter_shutdowns: bool = False,
    ) -> None:
        if isinstance(config, (str, Path)):
            self.cfg = load_merged_config(base_config, config)
        else:
            self.cfg = deepcopy(config)

        self.selection: ForecastingWellSelection = resolve_forecasting_well_selection(
            self.cfg, mode, well_name
        )
        self.mode = self.selection.well_mode
        self.well_name = (
            self.selection.selected_wells[0] if self.mode == "per_well" else None
        )
        OmegaConf.update(
            self.cfg,
            "data.preprocessing_contract.well_policy.mode",
            self.mode,
        )
        OmegaConf.update(
            self.cfg,
            "data.preprocessing_contract.well_policy.selected_wells",
            list(self.selection.selected_wells),
        )
        self.horizon = horizon or self.cfg.data.forecasting.default_horizon
        self.input_window = input_window or self.cfg.data.forecasting.input_window
        self.gap: int = self.cfg.data.forecasting.get("gap", 0)
        self.target_col = self.cfg.data.target_column
        self.shutdown_threshold = _validated_shutdown_threshold(self.cfg)
        self.filter_shutdowns = filter_shutdowns

        self._load_data()

    def _load_data(self) -> None:
        """Load processed Inner Mongolia parquets and build sample index."""
        processed_dir = Path(self.cfg.data.paths.processed)

        if not processed_dir.exists() or not any(processed_dir.glob("*.parquet")):
            from offshore_dl.data.preprocess_inner_mongolia import (
                preprocess_inner_mongolia,
            )

            preprocess_inner_mongolia(self.cfg)

        # Load wells
        self._well_data: list[tuple[str, pd.DataFrame]] = []

        well_paths = selected_well_paths(processed_dir, self.selection)
        self.split_identity: ForecastingSplitIdentity = build_forecasting_dataset_split_identity(
            self.cfg,
            processed_dir,
            self.selection,
            input_window=self.input_window,
            horizon=self.horizon,
            gap=self.gap,
            filter_shutdowns=self.filter_shutdowns,
        )
        for name, path in well_paths:
            self._well_data.append((name, pd.read_parquet(path)))

        self._raw_targets = snapshot_dataset_raw_targets(
            self.__class__.__name__,
            self._well_data,
            self.target_col,
        )
        target_window = ForecastWindowSpec(self.input_window, self.gap, self.horizon)
        if self.filter_shutdowns:
            _reject_shutdown_only_population(
                self.selection, self._raw_targets,
                target_window, self.shutdown_threshold,
            )

        # Build sample index: (well_idx, start_idx)
        self._samples: list[tuple[int, int]] = []
        total_needed = self.input_window + self.gap + self.horizon

        for well_idx, (name, df) in enumerate(self._well_data):
            n = len(df)
            for start in range(0, max(0, n - total_needed + 1)):
                self._samples.append((well_idx, start))

        layout, self._profiled_arrays, self._arrays, self.feature_schema = _prepare_forecasting_missingness(
            self.cfg,
            self._well_data,
            self.input_window,
        )
        self.feature_columns = list(layout.ordered_columns)
        self.missingness_layout = layout
        self.imputation_metadata = []
        self._common_columns = list(layout.base_columns)
        (
            self.target_observation_count,
            self.target_unobserved_count,
            self.excluded_unobserved_target_windows,
        ) = _target_observation_counts(self._samples, self._raw_targets, target_window)
        self._samples = _exclude_profiled_nonfinite_target_samples(
            self._samples,
            self._well_data,
            self._raw_targets,
            self.target_col,
            target_window,
        )

        # Compute target column index in the ALIGNED (sorted) column order.
        self._target_col_idx = _resolve_target_col_idx(
            dataset_name=self.__class__.__name__,
            target_col=self.target_col,
            common_columns=self._common_columns,
        )

        self.n_vars = len(self.feature_columns)

        # Filter shutdown windows
        if self.filter_shutdowns and self._arrays:
            original_n = len(self._samples)
            self._samples = non_shutdown_target_samples(
                self._samples,
                self._raw_targets,
                target_window,
                self.shutdown_threshold,
            )
            logger.info(
                "InnerMongoliaDataset: filtered shutdowns: %d → %d samples (%.0f%% removed)",
                original_n,
                len(self._samples),
                100 * (1 - len(self._samples) / original_n) if original_n > 0 else 0,
            )

        logger.info(
            "InnerMongoliaDataset (%s): %d samples, %d wells, input=%d, horizon=%d, n_vars=%d",
            self.mode,
            len(self._samples),
            len(self._well_data),
            self.input_window,
            self.horizon,
            self.n_vars,
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Return a single forecasting sample."""
        well_idx, start = self._samples[index]
        well_name, _ = self._well_data[well_idx]
        arr = self._arrays[well_idx]
        input_end = start + self.input_window
        target_start = input_end + self.gap
        target_end = target_start + self.horizon

        input_data = arr[start:input_end]
        input_tensor = torch.from_numpy(input_data.copy())

        target_data = self._raw_targets[well_idx][target_start:target_end]
        target_tensor = torch.from_numpy(target_data.copy())
        observed_target_mask = torch.isfinite(target_tensor)

        metadata = {
            "well_name": well_name,
            "well_idx": well_idx,
            "start_idx": start,
            "input_end": input_end,
            "target_start": target_start,
            "target_end": target_end,
            "gap": self.gap,
            "horizon": self.horizon,
            "mode": self.mode,
            "observed_target_mask": observed_target_mask,
            **_ProfiledForecastingDataset.production_state_metadata(
                self,
                well_name=well_name,
                start=start,
                target_start=target_start,
                target_data=target_data,
            ),
            **self.selection.metadata(),
            **self.split_identity.metadata(),
        }

        return input_tensor, target_tensor, metadata

    def __len__(self) -> int:
        return len(self._samples)

    def get_metadata(self) -> dict[str, ContractValue]:
        """Return dataset-level metadata."""
        well_counts: dict[str, int] = {}
        for well_idx, _ in self._samples:
            name = self._well_data[well_idx][0]
            well_counts[name] = well_counts.get(name, 0) + 1

        well_count_metadata: dict[str, ContractValue] = dict(well_counts)
        return {
            "class": "InnerMongoliaDataset",
            "length": len(self),
            "n_vars": self.n_vars,
            "feature_columns": list(self.feature_columns),
            "feature_schema_hash": self.feature_schema.feature_schema_hash,
            "target_observation_count": self.target_observation_count,
            "target_unobserved_count": self.target_unobserved_count,
            "excluded_unobserved_target_windows": self.excluded_unobserved_target_windows,
            "input_window": self.input_window,
            "horizon": self.horizon,
            "mode": self.mode,
            **self.selection.metadata(),
            **self.split_identity.metadata(),
            "well_counts": well_count_metadata,
            "target_col": self.target_col,
            "target_col_idx": self._target_col_idx,
        }
