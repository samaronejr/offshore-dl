from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

import offshore_dl.data.profiled_features as profiled_features_module
from offshore_dl.data.datasets import ThreeWDataset, ThreeWFeatureDataset
from offshore_dl.data.feature_extractor import FEATURE_NAMES, extract_window_features
from offshore_dl.data.feature_schema import FittedInputImputer
from offshore_dl.data.missingness import (
    MissingnessLayout,
    add_missingness_indicators,
    fit_profiled_input_imputer,
)
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from offshore_dl.data.profiled_features import (
    ProfiledFeatureBlock,
    ProfiledFeatureRange,
    fit_profiled_feature_ranges,
)
from offshore_dl.utils.config import load_merged_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_COLUMNS = ("P-PDG", "P-TPT")


def _three_w_config(tmp_path: Path, values: Sequence[float]) -> DictConfig:
    cfg: DictConfig = load_merged_config(
        PROJECT_ROOT / "configs/base.yaml",
        PROJECT_ROOT / "configs/data/3w.yaml",
    )
    OmegaConf.update(cfg, "data.paths.raw", str(tmp_path / "raw"))
    OmegaConf.update(cfg, "data.paths.processed", str(tmp_path / "processed"))
    OmegaConf.update(cfg, "data.sensor_columns", list(BASE_COLUMNS))
    OmegaConf.update(cfg, "data.n_classes", 1)
    OmegaConf.update(cfg, "data.preprocessing.window_size", 2)
    OmegaConf.update(cfg, "data.preprocessing.window_stride", 1)
    OmegaConf.update(cfg, "data.preprocessing.cache_in_memory", False)
    frame = add_missingness_indicators(
        pd.DataFrame(
            {
                BASE_COLUMNS[0]: values,
                BASE_COLUMNS[1]: np.arange(len(values), dtype=np.float64),
            }
        ),
        expected_columns=list(BASE_COLUMNS),
    )
    path = Path(cfg.data.paths.processed) / "0" / "synthetic.parquet"
    path.parent.mkdir(parents=True)
    frame.to_parquet(path, index=False)
    return cfg


def _explicit_repeated_imputer(
    ranges: Sequence[ProfiledFeatureRange],
    layout: MissingnessLayout,
) -> FittedInputImputer:
    packed_ranges = []
    for block, start, end in ranges:
        packed = np.concatenate(
            (
                block.values,
                block.missing_mask.astype(np.float64),
                block.absent_mask.astype(np.float64),
            ),
            axis=1,
        )
        packed_ranges.append(packed[start:end])
    return fit_profiled_input_imputer(
        np.concatenate(packed_ranges, axis=0),
        layout,
    )


def _profiled_block(
    values: tuple[tuple[float, ...], ...],
    absent_columns: tuple[int, ...] = (),
) -> ProfiledFeatureBlock:
    physical = np.asarray(values, dtype=np.float64)
    missing = np.isnan(physical)
    absent = np.zeros(physical.shape, dtype=np.bool_)
    for column in absent_columns:
        absent[:, column] = True
        missing[:, column] = False
    physical[missing | absent] = np.nan
    return ProfiledFeatureBlock(physical, missing, absent, 0)


def test_three_w_dataset_assembles_only_requested_window_after_fold_fit(
    tmp_path: Path,
) -> None:
    # Given: overlapping windows backed by one compact profiled block.
    dataset = ThreeWDataset(_three_w_config(tmp_path, [1.0, 3.0, np.nan, 9.0]))

    # When: only the first training window fits the current imputer.
    dataset.fit_input_imputer_for_samples([0])
    heldout, _metadata = dataset.prediction_item(1)

    # Then: no full transformed cache is retained and ordering remains canonical.
    assert not hasattr(dataset, "_feature_cache")
    assert heldout.tolist() == [
        [3.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [2.0, 2.0, 1.0, 0.0, 0.0, 0.0],
    ]


def test_streamed_descriptor_bytes_match_historical_nan_preserving_extraction(
    tmp_path: Path,
) -> None:
    # Given: ordinary missingness, which the historical path carried into extraction
    # as NaN so that extract_window_features zeroed the whole descriptor column.
    cfg = _three_w_config(tmp_path, [1.0, np.nan, 3.0, 4.0])
    historical_rows = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [np.nan, 1.0, 1.0, 0.0, 0.0, 0.0],
            [3.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            [4.0, 3.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = np.stack(
            [
                extract_window_features(historical_rows[start : start + 2])
                for start in range(3)
            ]
        )

    # When: the feature dataset streams each raw window into its descriptor cache.
    dataset = ThreeWFeatureDataset(cfg, cache_in_memory=False)
    actual = np.stack(dataset._feature_cache)

    # Then: bytes/order are unchanged without an inner full transformed cache.
    assert not hasattr(dataset._inner, "_feature_cache")
    assert actual.shape == (3, 14, 6)
    assert actual.tobytes() == expected.tobytes()


def test_descriptor_streaming_survives_overflow_marked_missing_values(
    tmp_path: Path,
) -> None:
    # Given: overflow governance marked a value NaN before any fold-local imputer exists.
    cfg = _three_w_config(tmp_path, [1.0, np.float64(-1.180116e42), 3.0, 4.0])

    # When: the feature dataset precomputes descriptors for every window.
    dataset = ThreeWFeatureDataset(cfg, cache_in_memory=False)

    # Then: no contract error is raised and every emitted descriptor stays finite.
    assert dataset._inner._input_imputer is None
    assert len(dataset._feature_cache) == 3
    assert bool(np.isfinite(np.stack(dataset._feature_cache)).all())


def test_overflow_marked_descriptors_correct_only_the_contaminated_window(
    tmp_path: Path,
) -> None:
    # Given: a sentinel that stayed finite in float64 and became -inf on the float32
    # cast, so the historical path extracted descriptors from an unmarked -inf.
    sentinel = np.float64(-1.180116e42)
    cfg = _three_w_config(tmp_path, [1.0, sentinel])
    corrected_rows = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [np.nan, 1.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    historical_rows = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-np.inf, 1.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = extract_window_features(corrected_rows)
        historical = extract_window_features(historical_rows)

    # When: descriptors are streamed twice from the overflow-governed profile.
    first = ThreeWFeatureDataset(cfg, cache_in_memory=False)._feature_cache[0]
    second = ThreeWFeatureDataset(cfg, cache_in_memory=False)._feature_cache[0]

    # Then: extraction is deterministic and matches the corrected policy exactly.
    assert first.tobytes() == expected.tobytes()
    assert second.tobytes() == first.tobytes()

    # Then: the only base-channel changes are the statistics -inf left finite.
    p_pdg, p_pdg_missing = 0, 2
    zeroed = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    changed_rows = {FEATURE_NAMES.index("max"), FEATURE_NAMES.index("count_above_mean")}
    for row, name in enumerate(FEATURE_NAMES):
        if row in changed_rows:
            continue
        assert first[row, p_pdg] == historical[row, p_pdg], name
    assert historical[FEATURE_NAMES.index("max"), p_pdg] == np.float32(1.0)
    assert historical[FEATURE_NAMES.index("count_above_mean"), p_pdg] == np.float32(0.5)
    assert first[FEATURE_NAMES.index("max"), p_pdg] == np.float32(0.0)
    assert first[FEATURE_NAMES.index("count_above_mean"), p_pdg] == np.float32(0.0)

    # Then: the overflow position is now recorded by the missing indicator channel.
    assert np.array_equal(historical[:, p_pdg_missing], zeroed)
    assert first[FEATURE_NAMES.index("max"), p_pdg_missing] == np.float32(1.0)


def test_model_input_guard_rejects_overflow_marked_nan(tmp_path: Path) -> None:
    # Given: overflow governance has marked a genuine model-input value as missing.
    dataset = ThreeWDataset(
        _three_w_config(tmp_path, [1.0, np.float64(-1.180116e42)])
    )

    # When/Then: an unfitted model-input path still rejects the resulting NaN.
    with pytest.raises(PreprocessingContractError, match="nonfinite_model_input"):
        dataset.prediction_item(0)


def test_model_input_guard_rejects_infinite_assembled_values(tmp_path: Path) -> None:
    # Given: a profiled block whose governed value is infinite rather than NaN.
    dataset = ThreeWDataset(_three_w_config(tmp_path, [1.0, 2.0]))
    (cache_key,) = dataset._profiled_feature_cache
    block = dataset._profiled_feature_cache[cache_key]
    values = np.array(block.values, copy=True)
    values[1, 0] = -np.inf
    missing = np.array(block.missing_mask, copy=True)
    missing[1, 0] = True
    dataset._profiled_feature_cache[cache_key] = ProfiledFeatureBlock(
        values,
        missing,
        np.array(block.absent_mask, copy=True),
        0,
    )

    # When/Then: assembly refuses to hand an infinite value to a model.
    with pytest.raises(PreprocessingContractError, match="nonfinite_model_input"):
        dataset.prediction_item(0)


def test_fold_fit_dtypes_stay_narrow_and_packed() -> None:
    # Given: the narrowed fold-fit storage dtypes.
    from offshore_dl.data import profiled_features as pf

    # Then: coverage is int8 and the observation record is packed to 12 bytes.
    # align=True would pad this back to 16 and silently erase the saving while
    # leaving every fitted value correct, so it is asserted explicitly.
    assert pf.COVERAGE_DTYPE == np.dtype(np.int8)
    assert pf.WEIGHT_DTYPE == np.dtype(np.int32)
    assert pf.WEIGHTED_OBSERVATION_DTYPE.itemsize == 12
    assert pf.WEIGHTED_OBSERVATION_DTYPE["value"] == np.dtype(np.float64)


def test_narrowed_fold_fit_matches_a_wide_dtype_reference(tmp_path: Path) -> None:
    # Given: overlapping windows with missingness and one float32-overflow value.
    dataset = ThreeWDataset(
        _three_w_config(tmp_path, [1.0, np.nan, 3.0, np.float64(-1.180116e42), 9.0, 4.0])
    )
    train = [0, 1, 2, 3]
    dataset.fit_input_imputer_for_samples(train)
    narrow: list[tuple[object, float, object, object]] = []
    for channel in dataset.imputation_metadata:
        fill_value = channel["fill_value"]
        assert isinstance(fill_value, float)
        narrow.append(
            (
                channel["feature_name"],
                fill_value,
                channel["training_observation_count"],
                channel["reason"],
            )
        )

    # When: the same windows are fitted through an explicit wide-dtype reference.
    layout = dataset.missingness_layout
    reference = _explicit_repeated_imputer(
        [
            (
                dataset._profiled_feature_cache[dataset._windows[i]["file"]],
                dataset._windows[i]["start"],
                dataset._windows[i]["end"],
            )
            for i in train
        ],
        layout,
    )

    # Then: narrowing the storage dtypes changed no fitted value.
    for (name, fill, _count, reason), reference_channel in zip(
        narrow, reference.channels, strict=True
    ):
        assert name == reference_channel.feature_name
        assert fill.hex() == float(reference_channel.fill_value).hex()
        assert reason == reference_channel.reason


def test_coverage_guard_rejects_overlap_beyond_the_narrow_dtype() -> None:
    # Given: far more overlapping ranges over one row than int8 coverage allows.
    from offshore_dl.data.profiled_features import (
        COVERAGE_LIMIT,
        _covered_feature_blocks,
    )

    block = _profiled_block(tuple((float(i),) for i in range(4)))
    ranges = [(block, 0, 4)] * (COVERAGE_LIMIT + 2)

    # When/Then: the guard fires instead of wrapping silently.
    with pytest.raises(PreprocessingContractError, match="coverage_overflow"):
        _covered_feature_blocks(tuple(ranges), 1)


def test_three_w_metadata_accounts_only_cache_bytes_and_counts(tmp_path: Path) -> None:
    # Given: a compact profiled dataset containing only finite values.
    dataset = ThreeWDataset(_three_w_config(tmp_path, [1.0, 2.0, 3.0, 4.0]))
    expected_profiled_bytes = sum(
        block.values.nbytes + block.missing_mask.nbytes + block.absent_mask.nbytes
        for block in dataset._profiled_feature_cache.values()
    )

    # When: dataset-level accounting metadata is requested.
    metadata = dataset.get_metadata()

    # Then: only byte totals and counts describe retained model-input state.
    assert metadata["profiled_cache_nbytes"] == expected_profiled_bytes
    assert metadata["profiled_cache_entry_count"] == 1
    assert metadata["descriptor_cache_nbytes"] == 0
    assert metadata["transformed_window_cache_nbytes"] == 0
    assert metadata["overflow_imputed_count"] == 0


def test_feature_metadata_accounts_descriptor_cache_without_raw_values(
    tmp_path: Path,
) -> None:
    # Given: statistical descriptors precomputed from compact windows.
    dataset = ThreeWFeatureDataset(
        _three_w_config(tmp_path, [1.0, 2.0, 3.0, 4.0]),
        cache_in_memory=False,
    )
    expected_descriptor_bytes = sum(array.nbytes for array in dataset._feature_cache)

    # When: feature-dataset accounting metadata is requested.
    metadata = dataset.get_metadata()

    # Then: descriptor shape, dtype, count, and bytes are exposed without values.
    assert metadata["descriptor_cache_nbytes"] == expected_descriptor_bytes
    assert metadata["descriptor_cache_entry_count"] == 3
    assert metadata["descriptor_cache_sample_shape"] == [14, 6]
    assert metadata["descriptor_cache_dtype"] == "float32"
    assert metadata["transformed_window_cache_nbytes"] == 0


def test_release_inner_cache_fails_when_fold_fit_state_is_missing(tmp_path: Path) -> None:
    # Given: a feature dataset whose required compact fold-fit state was destroyed.
    dataset = ThreeWFeatureDataset(
        _three_w_config(tmp_path, [1.0, 2.0, 3.0, 4.0]),
        cache_in_memory=False,
    )
    dataset._inner._profiled_feature_cache.clear()

    # When/Then: lifecycle release fails loudly instead of hiding invalid state.
    with pytest.raises(PreprocessingContractError, match="required_profiled_cache"):
        dataset.release_inner_cache()


def test_release_inner_cache_clears_only_owned_dataframe_state(tmp_path: Path) -> None:
    # Given: the wrapper owns descriptors while its inner dataset retains DataFrames
    # and compact profiled blocks for later fold-local fitting.
    dataset = ThreeWFeatureDataset(
        _three_w_config(tmp_path, [1.0, 2.0, 3.0, 4.0]),
        cache_in_memory=True,
    )
    profiled_entry_count = len(dataset._inner._profiled_feature_cache)
    descriptor_bytes = tuple(array.tobytes() for array in dataset._feature_cache)
    assert dataset._inner._data_cache

    # When: descriptor precomputation releases the inner cache it no longer needs.
    dataset.release_inner_cache()

    # Then: DataFrames are gone, while fold-fit state and descriptor ownership remain.
    assert not dataset._inner._data_cache
    assert len(dataset._inner._profiled_feature_cache) == profiled_entry_count
    assert tuple(array.tobytes() for array in dataset._feature_cache) == descriptor_bytes


@pytest.mark.parametrize(
    ("values", "ranges", "absent_columns"),
    [
        pytest.param(
            ((1.0,), (2.0,), (100.0,), (200.0,)),
            ((0, 3), (1, 4)),
            (),
            id="overlapping-even",
        ),
        pytest.param(
            ((1.0,), (3.0,), (7.0,), (9.0,)),
            ((0, 2), (2, 4)),
            (),
            id="non-overlapping-even",
        ),
        pytest.param(
            ((1.0,), (4.0,), (8.0,)),
            ((0, 3), (0, 3)),
            (),
            id="repeated-window-even",
        ),
        pytest.param(
            ((1.0,), (np.nan,), (5.0,), (9.0,)),
            ((0, 3), (1, 4)),
            (),
            id="missing-values-even",
        ),
        pytest.param(
            ((1.0,), (2.0,), (9.0,)),
            ((0, 3),),
            (),
            id="odd-observation-count",
        ),
        pytest.param(
            ((np.nan, np.nan), (np.nan, np.nan), (np.nan, np.nan)),
            ((0, 3),),
            (1,),
            id="all-missing-and-absent",
        ),
    ],
)
def test_coverage_weighted_imputer_exactly_matches_explicit_repetition(
    values: tuple[tuple[float, ...], ...],
    ranges: tuple[tuple[int, int], ...],
    absent_columns: tuple[int, ...],
) -> None:
    # Given: an oracle case represented by both ranges and explicit repeated rows.
    block = _profiled_block(values, absent_columns)
    layout = MissingnessLayout(tuple(f"channel_{i}" for i in range(block.values.shape[1])))
    profiled_ranges = tuple((block, start, end) for start, end in ranges)
    expected = _explicit_repeated_imputer(profiled_ranges, layout)

    # When: the compact coverage-weighted fitter sees the same selected windows.
    actual = fit_profiled_feature_ranges(profiled_ranges, layout)

    # Then: fill values, counts, and all-missing reasons are exactly identical.
    assert actual.feature_names == expected.feature_names
    assert actual.channels == expected.channels


def test_coverage_weighted_fit_does_not_concatenate_repeated_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one block whose selected training window is repeated exactly.
    block = _profiled_block(((1.0,), (4.0,), (8.0,)))
    ranges = ((block, 0, 3), (block, 0, 3))

    def reject_concatenate(*_args, **_kwargs) -> None:
        raise AssertionError("repeated observations were materialized")

    monkeypatch.setattr(profiled_features_module.np, "concatenate", reject_concatenate)

    # When: coverage-weighted fitting computes the repeated multiset median.
    imputer = fit_profiled_feature_ranges(ranges, MissingnessLayout(("channel",)))

    # Then: exact repeated semantics are preserved without repeated materialization.
    assert imputer.channels[0].fill_value == 4.0
    assert imputer.channels[0].training_observation_count == 6
