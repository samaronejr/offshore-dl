from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

import offshore_dl.data.datasets as datasets_module
from offshore_dl.data.datasets import ThreeWDataset
from offshore_dl.data.feature_schema import FittedInputImputer
from offshore_dl.data.missingness import MissingnessLayout, add_missingness_indicators
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from offshore_dl.data.profiled_features import ProfiledFeatureBlock
from offshore_dl.utils.config import load_merged_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SENTINEL = np.float64(-1.180116e42)
POSITIVE_SENTINEL = np.float64(1.180116e42)
FLOAT32_SAFE_LARGE = np.float64(3.0e38)
BASE_COLUMNS = ("P-PDG", "P-TPT")


def _three_w_dataset(
    tmp_path: Path,
    values: Sequence[float],
    *,
    window_stride: int = 1,
) -> ThreeWDataset:
    cfg: DictConfig = load_merged_config(
        PROJECT_ROOT / "configs/base.yaml",
        PROJECT_ROOT / "configs/data/3w.yaml",
    )
    OmegaConf.update(cfg, "data.paths.raw", str(tmp_path / "raw"))
    OmegaConf.update(cfg, "data.paths.processed", str(tmp_path / "processed"))
    OmegaConf.update(cfg, "data.sensor_columns", list(BASE_COLUMNS))
    OmegaConf.update(cfg, "data.n_classes", 1)
    OmegaConf.update(cfg, "data.preprocessing.window_size", 2)
    OmegaConf.update(cfg, "data.preprocessing.window_stride", window_stride)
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
    return ThreeWDataset(config=cfg)


def test_profiled_cache_separates_float64_values_from_boolean_indicators(
    tmp_path: Path,
) -> None:
    # Given: one synthetic profiled 3W instance.
    dataset = _three_w_dataset(tmp_path, [1.0, 2.0, 3.0, 4.0])

    # When: the retained profiled cache entry is inspected.
    profiled = next(iter(dataset._profiled_feature_cache.values()))

    # Then: physical values and indicator state use their natural compact dtypes.
    assert hasattr(profiled, "values")
    assert profiled.values.dtype == np.float64
    assert profiled.missing_mask.dtype == np.bool_
    assert profiled.absent_mask.dtype == np.bool_
    assert profiled.values.shape == (4, len(BASE_COLUMNS))
    assert profiled.missing_mask.shape == profiled.values.shape
    assert profiled.absent_mask.shape == profiled.values.shape
    assert not profiled.values.flags.writeable
    assert not profiled.missing_mask.flags.writeable
    assert not profiled.absent_mask.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        profiled.values[0, 0] = 0.0


def test_profiled_cache_is_the_only_retained_raw_feature_state(
    tmp_path: Path,
) -> None:
    # Given: the dataset has profiled one synthetic instance.
    dataset = _three_w_dataset(tmp_path, [1.0, 2.0, 3.0, 4.0])
    profiled = next(iter(dataset._profiled_feature_cache.values()))

    # When: retained bytes for the profiled representation are counted.
    profiled_bytes = (
        profiled.values.nbytes
        + profiled.missing_mask.nbytes
        + profiled.absent_mask.nbytes
    )
    transformed_bytes = profiled.values.size * 3 * np.dtype(np.float32).itemsize

    # Then: compact state is smaller and no transformed duplicate is retained.
    assert profiled_bytes < transformed_bytes
    assert not hasattr(dataset, "_feature_cache")


def test_three_w_imputer_does_not_concatenate_full_profiled_window_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: overlapping windows that reference the same physical rows repeatedly.
    dataset = _three_w_dataset(tmp_path, [1.0, 2.0, 3.0, 4.0])
    original_concatenate = np.concatenate
    packed_width = len(dataset.missingness_layout.ordered_columns)

    def reject_packed_window_rows(arrays, *args, **kwargs):
        candidates = tuple(arrays)
        if candidates and all(
            array.ndim == 2 and array.shape[1] == packed_width
            for array in candidates
        ):
            raise AssertionError("full profiled window rows were materialized")
        return original_concatenate(candidates, *args, **kwargs)

    monkeypatch.setattr(datasets_module.np, "concatenate", reject_packed_window_rows)

    # When: the fold-local imputer is fitted from all overlapping samples.
    dataset.fit_input_imputer_for_samples(list(range(len(dataset))))

    # Then: fitting succeeds without a repeated full-profile matrix.
    assert dataset.imputation_metadata[0]["training_observation_count"] == 6


def test_float64_sentinel_is_fold_imputed_before_float32_model_input(
    tmp_path: Path,
) -> None:
    # Given: a value that is finite in float64 but outside the float32 range.
    assert np.isfinite(SENTINEL)
    with np.errstate(over="ignore"):
        assert np.isneginf(np.asarray([SENTINEL]).astype(np.float32)[0])
    dataset = _three_w_dataset(
        tmp_path,
        [1.0, 3.0, SENTINEL, 1000.0],
        window_stride=2,
    )

    # When: only the first window is allowed to fit the input imputer.
    dataset.fit_input_imputer_for_samples([0])
    heldout, _metadata = dataset.prediction_item(1)

    # Then: the held-out overflow is imputed from training values before casting.
    width = len(BASE_COLUMNS)
    assert heldout[0, 0].item() == pytest.approx(2.0)
    assert heldout[0, width].item() == 1.0
    assert heldout[0, 2 * width].item() == 0.0
    assert torch.isfinite(heldout).all()


def test_float32_overflow_is_recorded_as_missing_not_absent(tmp_path: Path) -> None:
    # Given: a profiled physical sentinel whose old indicator state says observed.
    dataset = _three_w_dataset(
        tmp_path,
        [1.0, SENTINEL, 3.0, 4.0],
        window_stride=2,
    )
    profiled = next(iter(dataset._profiled_feature_cache.values()))

    # When: the governed state at the overflow position is inspected.
    if isinstance(profiled, np.ndarray):
        width = len(BASE_COLUMNS)
        values = profiled[:, :width]
        missing_mask = profiled[:, width : 2 * width].astype(np.bool_)
        absent_mask = profiled[:, 2 * width :].astype(np.bool_)
    else:
        values = profiled.values
        missing_mask = profiled.missing_mask
        absent_mask = profiled.absent_mask

    # Then: overflow is a counted missing measurement, never sensor absence.
    assert np.isnan(values[1, 0])
    assert missing_mask[1, 0]
    assert not absent_mask[1, 0]
    assert dataset.overflow_imputed_count == 1
    assert dataset.sensor_columns == list(
        MissingnessLayout(BASE_COLUMNS).ordered_columns
    )


def test_positive_overflow_is_imputed_while_safe_large_value_is_preserved(
    tmp_path: Path,
) -> None:
    # Given: one overflowing positive value and one float32-safe large value.
    dataset = _three_w_dataset(
        tmp_path,
        [1.0, 3.0, POSITIVE_SENTINEL, FLOAT32_SAFE_LARGE],
        window_stride=2,
    )

    # When: only the finite first window fits the fold-local imputer.
    dataset.fit_input_imputer_for_samples([0])
    heldout, _metadata = dataset.prediction_item(1)

    # Then: canonical base/missing/absent order carries corrected governed state.
    expected_safe = float(np.float32(FLOAT32_SAFE_LARGE))
    assert heldout[0].tolist() == pytest.approx([2.0, 2.0, 1.0, 0.0, 0.0, 0.0])
    assert heldout[1].tolist() == pytest.approx(
        [expected_safe, 3.0, 0.0, 0.0, 0.0, 0.0],
        rel=1e-6,
    )
    assert dataset.overflow_imputed_count == 1
    assert torch.isfinite(heldout).all()


def test_overflow_count_is_exact_and_stable_across_imputation(tmp_path: Path) -> None:
    # Given: three overflowing physical values and overlapping windows.
    dataset = _three_w_dataset(
        tmp_path,
        [SENTINEL, POSITIVE_SENTINEL, FLOAT32_SAFE_LARGE, SENTINEL],
    )
    profiled = next(iter(dataset._profiled_feature_cache.values()))

    # When: every overlapping sample participates in fold-local imputer fitting.
    count_before_fit = dataset.overflow_imputed_count
    dataset.fit_input_imputer_for_samples(list(range(len(dataset))))

    # Then: count is by physical overflow position, independent of repeated windows.
    assert count_before_fit == 3
    assert np.count_nonzero(profiled.missing_mask[:, 0]) == 3
    assert dataset.overflow_imputed_count == 3
    assert dataset.get_metadata()["overflow_imputed_count"] == 3
    assert all(
        torch.isfinite(dataset.prediction_item(index)[0]).all()
        for index in range(len(dataset))
    )


def test_prediction_item_rejects_nonfinite_assembled_model_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a fitted dataset whose window assembler returns a nonfinite value.
    dataset = _three_w_dataset(tmp_path, [1.0, 2.0, 3.0, 4.0])
    dataset.fit_input_imputer_for_samples([0])

    def nonfinite_window(
        _block: ProfiledFeatureBlock,
        _layout: MissingnessLayout,
        _imputer: FittedInputImputer,
    ) -> npt.NDArray[np.float32]:
        return np.full((2, len(BASE_COLUMNS) * 3), np.inf, dtype=np.float32)

    monkeypatch.setattr(
        datasets_module,
        "transform_profiled_feature_block",
        nonfinite_window,
    )

    # When/Then: no nonfinite value can cross the model-input boundary.
    with pytest.raises(PreprocessingContractError, match="nonfinite_model_input"):
        dataset.prediction_item(0)
