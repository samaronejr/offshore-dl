from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from offshore_dl.analysis import forecasting_audit as audit
from offshore_dl.data.forecasting_well_selection import (
    ForecastingSplitIdentity,
    resolve_forecasting_well_selection,
)
from offshore_dl.utils.config import load_merged_config
from tests.exact_dataset_suite_support import config_ints


def _series(frame: pd.DataFrame, column: str) -> pd.Series:
    series = frame[column]
    if not isinstance(series, pd.Series):
        raise TypeError(f"expected column {column!r} to select a Series")
    return series


def _equals(series: pd.Series, value: object) -> pd.Series:
    equal = series.eq(value)
    if not isinstance(equal, pd.Series):
        raise TypeError("expected Series.eq to return a Series")
    return equal


def _select(frame: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    selected = frame.loc[mask]
    if not isinstance(selected, pd.DataFrame):
        raise TypeError("expected a row mask to select a DataFrame")
    return selected


def _identity_payload(
    dataset_name: str,
    horizon: int,
    mode: str = "multi_well",
    well: str | None = None,
) -> dict[str, object]:
    cfg = load_merged_config(
        "configs/base.yaml", f"configs/data/{dataset_name}.yaml"
    )
    selection = resolve_forecasting_well_selection(cfg, mode, well)
    split_identity = ForecastingSplitIdentity(
        dataset_name,
        selection.selection_fingerprint,
        selection.well_mode,
        selection.selected_wells,
        "a" * 64,
        "b" * 64,
        tuple((selected, "c" * 64) for selected in selection.selected_wells),
        90,
        horizon,
        0,
        False,
    )
    return {
        **selection.metadata(),
        **split_identity.metadata(),
        "dataset": dataset_name,
        "horizon": horizon,
    }


def _successful_evidence(mae: float, horizon: int = 7) -> dict[str, object]:
    return {
        "n_train": 3,
        "n_test": 1,
        "test_indices": [0],
        "test_predictions": [[0.0] * horizon],
        "test_targets": [[mae] * horizon],
        "n_cv_folds": 1,
        "cv_fold_results": [
            {
                "fold_idx": 0,
                "metrics": {"mae": mae},
                "n_train": 2,
                "n_val": 1,
            }
        ],
    }


def test_collect_result_rows_reads_mase_and_unavailable_status(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    ok_dir = results_dir / "lstm"
    unavail_dir = results_dir / "timesfm"
    ok_dir.mkdir(parents=True)
    unavail_dir.mkdir(parents=True)
    (ok_dir / "ganymede_h7_multi_well.json").write_text(
        json.dumps(
            {
                **_identity_payload("ganymede", 7),
                **_successful_evidence(1.0),
                "status": "ok",
                "test_metrics": {
                    "mae": 1.0,
                    "rmse": 2.0,
                    "r2": 0.5,
                    "r2_prod": 0.6,
                    "mase": 0.7,
                },
            }
        )
    )
    (unavail_dir / "spe_berg_h7_multi_well.json").write_text(
        json.dumps(
            {
                **_identity_payload("spe_berg", 7),
                "status": "unavailable",
                "reason": "missing dependency",
                "test_metrics": {},
            }
        )
    )

    df = audit.collect_result_rows(results_dir)

    assert len(df) == 2
    ok = df[df["model"].eq("lstm")].iloc[0]
    assert ok["dataset"] == "ganymede"
    assert ok["horizon"] == 7
    assert ok["mode"] == "multi_well"
    assert ok["mase"] == pytest.approx(0.7)
    unavailable = df[df["model"].eq("timesfm")].iloc[0]
    assert unavailable["status"] == "unavailable"
    assert np.isnan(unavailable["mase"])


def test_collect_result_rows_resolves_prefix_postfix_layout(tmp_path: Path) -> None:
    results_root = tmp_path / "results"
    pre_dir = results_root / "pre_fix" / "lstm"
    post_dir = results_root / "post_fix" / "tcn"
    pre_dir.mkdir(parents=True)
    post_dir.mkdir(parents=True)
    (pre_dir / "ganymede_h7_multi_well.json").write_text(
        json.dumps(
            {
                **_identity_payload("ganymede", 7),
                **_successful_evidence(1.0),
                "status": "ok",
                "test_metrics": {"mae": 1.0, "mase": 1.0},
            }
        )
    )
    (post_dir / "ganymede_h7_multi_well.json").write_text(
        json.dumps(
            {
                **_identity_payload("ganymede", 7),
                **_successful_evidence(0.5),
                "status": "ok",
                "test_metrics": {"mae": 0.5, "mase": 0.5},
            }
        )
    )

    df = audit.collect_result_rows(results_root)

    assert set(df["model"]) == {"tcn"}
    assert df.iloc[0]["file_path"].startswith(str(results_root / "post_fix"))


def test_collect_result_rows_keeps_current_mase_metadata(tmp_path: Path) -> None:
    model_dir = tmp_path / "results" / "lstm"
    model_dir.mkdir(parents=True)
    (model_dir / "ganymede_h7_multi_well.json").write_text(
        json.dumps(
            {
                **_identity_payload("ganymede", 7),
                **_successful_evidence(1.0),
                "status": "ok",
                "test_metrics": {
                    "mae": 1.0,
                    "mase": 0.9,
                    "mase_flat": 1.2,
                    "mase_group_weighted": 0.9,
                    "mase_group_macro": 1.1,
                    "mase_aggregation": "group_weighted",
                    "mase_denominator_source": "grouped_train",
                },
            }
        )
    )

    df = audit.collect_result_rows(tmp_path / "results")
    row = df.iloc[0]

    assert row["mase_group_weighted"] == pytest.approx(0.9)
    assert row["mase_aggregation"] == "group_weighted"
    assert row["mase_denominator_source"] == "grouped_train"


def test_expected_scenarios_use_validated_policy_for_all_four_datasets() -> None:
    from offshore_dl.data.forecasting_well_selection import (
        resolve_forecasting_well_selection,
    )
    from offshore_dl.utils.config import load_merged_config

    frame = audit.load_expected_scenarios()

    for dataset_name in audit.DATASETS:
        cfg = load_merged_config(
            "configs/base.yaml", f"configs/data/{dataset_name}.yaml"
        )
        selection = resolve_forecasting_well_selection(cfg, "multi_well", None)
        horizons = config_ints(cfg, "data.forecasting.horizons")
        dataset_rows = _select(frame, _equals(_series(frame, "dataset"), dataset_name))
        assert len(dataset_rows) == len(horizons) * (
            len(selection.selected_wells) + 1
        )
        for horizon in horizons:
            horizon_rows = _select(
                dataset_rows, _equals(_series(dataset_rows, "horizon"), horizon)
            )
            assert set(_series(horizon_rows, "well")) == {
                "",
                *selection.selected_wells,
            }


def test_select_mase_audit_candidates_includes_zero_mase_nonzero_mae() -> None:
    rows = pd.DataFrame(
        [
            {
                "model": "lstm",
                "dataset": "ganymede",
                "horizon": 7,
                "mode": "per_well",
                "well": "49_22-Z01Z",
                "status": "ok",
                "mae": 0.2,
                "mase": 0.0,
                "file_path": "results/lstm/ganymede_h7_per_well_49_22-Z01Z.json",
            },
            {
                "model": "chronos",
                "dataset": "ganymede",
                "horizon": 7,
                "mode": "multi_well",
                "well": "",
                "status": "ok",
                "mae": 0.1,
                "mase": 1.0,
                "file_path": "results/chronos/ganymede_h7_multi_well.json",
            },
        ]
    )

    selected = audit.select_mase_audit_candidates(rows)

    hit = selected[selected["model"].eq("lstm")].iloc[0]
    assert "zero_mase_nonzero_mae" in hit["row_type"]


def test_weighted_mase_summary_collapses_per_well_rows_before_cross_dataset_rank() -> None:
    rows = []
    # Ten per-well rows in one scenario should become one scenario value.
    for i in range(10):
        rows.append(
            {
                "dataset": "ganymede",
                "horizon": 7,
                "mode": "per_well",
                "well": f"well_{i}",
                "model": "model_a",
                "status": "ok",
                "effective_mase": 1.0,
            }
        )
        rows.append(
            {
                "dataset": "ganymede",
                "horizon": 7,
                "mode": "per_well",
                "well": f"well_{i}",
                "model": "model_b",
                "status": "ok",
                "effective_mase": 3.0,
            }
        )
    # A second scenario with the opposite winner gets equal cross-scenario weight.
    rows.extend(
        [
            {
                "dataset": "volve",
                "horizon": 7,
                "mode": "multi_well",
                "well": "",
                "model": "model_a",
                "status": "ok",
                "effective_mase": 4.0,
            },
            {
                "dataset": "volve",
                "horizon": 7,
                "mode": "multi_well",
                "well": "",
                "model": "model_b",
                "status": "ok",
                "effective_mase": 2.0,
            },
        ]
    )

    summary = audit.compute_weighted_mase_summary(pd.DataFrame(rows))

    a = summary.set_index("model").loc["model_a"]
    b = summary.set_index("model").loc["model_b"]
    assert a["scenario_count"] == 2
    assert b["scenario_count"] == 2
    assert a["mean_mase"] == pytest.approx((1.0 + 4.0) / 2)
    assert b["mean_mase"] == pytest.approx((3.0 + 2.0) / 2)
    assert a["mean_rank"] == pytest.approx(1.5)
    assert b["mean_rank"] == pytest.approx(1.5)


def test_denominator_source_rules_cover_known_writer_paths() -> None:
    assert audit.denominator_source_for("lstm", "ok") == "double_denorm_suspect"
    assert audit.denominator_source_for("chronos", "ok") == "validation_target_fallback"
    assert audit.denominator_source_for("chronos_finetuned", "ok") == "ad_hoc_validation_fallback"
    assert audit.denominator_source_for("lstm", "ok", "raw_train") == "raw_train"
    assert audit.denominator_source_for("lstm", "ok", "grouped_train") == "raw_train"
    assert (
        audit.denominator_source_for("chronos", "ok", "evaluation_targets_fallback")
        == "validation_target_fallback"
    )
    assert (
        audit.denominator_source_for("chronos", "ok", "grouped_eval")
        == "validation_target_fallback"
    )
    assert audit.denominator_source_for("lstm", "ok", "missing_order") == "unavailable"
    assert audit.denominator_source_for("unknown_model", "ok") == "unknown"
    assert audit.denominator_source_for("timesfm", "unavailable") == "unavailable"


def test_raw_denominator_computer_uses_config_period_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDataset:
        cfg = audit.OmegaConf.create(
            {"data": {"forecasting": {"mase_seasonal_period": 2}}}
        )

    computer = audit.RawDenominatorComputer()

    monkeypatch.setattr(computer, "_dataset", lambda *_args: FakeDataset())
    monkeypatch.setattr(
        computer,
        "_train_indices",
        lambda _dataset, _split_kind, _fold_idx: np.asarray([0, 1, 2, 3]),
    )
    monkeypatch.setattr(
        audit,
        "_collect_targets",
        lambda _dataset, _indices: np.asarray([1.0, 2.0, 4.0, 8.0]),
    )

    assert computer.naive_mae("ganymede", 7, "multi_well", "", "test") == pytest.approx(4.5)


def test_seasonal_naive_mae_defaults_to_one_step_period() -> None:
    values = np.asarray([1.0, 2.0, 4.0, 8.0])

    assert audit.seasonal_naive_mae(values) == pytest.approx(7.0 / 3.0)


def test_audit_never_rereads_a_strict_validated_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    results_dir = tmp_path / "results"
    path = results_dir / "lstm" / "ganymede_h7_multi_well.json"
    path.parent.mkdir(parents=True)
    first = {
        **_identity_payload("ganymede", 7),
        **_successful_evidence(1.0),
        "status": "ok",
        "test_metrics": {"mae": 1.0, "mase": 1.0},
    }
    _ = path.write_text(json.dumps(first, allow_nan=False))
    rows = audit.collect_result_rows(results_dir)
    _ = path.write_text(json.dumps({**first, "test_metrics": {"mae": 99.0}}))
    real_read_text = Path.read_text

    def reject_second_read(
        source: Path,
        encoding: str | None = None,
        errors: str | None = None,
    ) -> str:
        if source == path:
            raise AssertionError("validated forecasting artifact was reread")
        return real_read_text(source, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", reject_second_read)

    _ = audit.audit_mase_denominators(rows, recompute_raw=False)
