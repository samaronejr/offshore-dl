"""Summarize governed forecasting diagnostics without pooling raw-scale metrics."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import ClassVar, Final, TypeAlias

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError
from typing_extensions import override

JsonValue: TypeAlias = None | bool | int | float | str | list['JsonValue'] | dict[str, 'JsonValue']
ThresholdValue: TypeAlias = bool | int | float | str | list[str]
LabelDefinition: TypeAlias = dict[str, str | dict[str, ThresholdValue]]
Collapsed: TypeAlias = tuple[str, int, str, str, str, float]
LabelOutput: TypeAlias = dict[str, int | list[str] | dict[str, int]]
LABEL_NAMES: Final = ('NONFINITE_PREDICTION', 'MASE_DENOMINATOR_INSTABILITY', 'MODEL_FAILURE', 'HORIZON_DATA_INSUFFICIENT', 'SPARSE_WELL', 'SHUTDOWN_REGIME_FAILURE', 'TARGET_SCALE_SHIFT', 'MISSINGNESS_HEAVY', 'MULTIWELL_HETEROGENEITY', 'TARGET_RANGE_DOMINATION', 'BASELINE_BEATS_MODEL')
PROVENANCE: Final = ('stored_grouped_train', 'stored_train_flat')
REQUIRED_COLUMNS: Final = {'dataset', 'horizon', 'mode', 'well_or_group', 'model', 'fold_or_split', 'status', 'mae', 'r2', 'effective_mase', 'effective_mase_provenance', 'has_test_predictions', 'recompute_error', 'mase_valid', 'mase_warning', 'mase_denominator_source', 'raw_train_naive_mae', 'mase_scale_n', 'mase_seasonal_period', 'n_train', 'n_test', 'shutdown_point_count', 'productive_point_count', 'shutdown_fraction', 'mae_shutdown_points', 'mae_productive_points', 'train_target_median_abs', 'train_target_p90_abs', 'test_target_median_abs', 'test_target_p90_abs', 'seasonal_naive_mae', 'missing_indicator_prevalence', 'absent_indicator_prevalence', 'base_channel_count', 'channels_at_prevalence_ge_50pct', 'top_decile_abs_error_share', 'persistence_naive_mae', 'labels'}

class _Status(StrEnum):
    TRUE = 'true'
    FALSE = 'false'
    NOT_ASSESSABLE = 'not_assessable'

class _Scenario(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra='ignore')
    dataset: str
    horizon: int
    mode: str
    well_or_group: str
    model: str
    fold_or_split: str
    status: str | None
    mae: float | None
    r2: float | None
    effective_mase: float | None
    effective_mase_provenance: str | None
    has_test_predictions: bool
    recompute_error: str
    mase_valid: bool | None
    mase_warning: str
    mase_denominator_source: str | None
    raw_train_naive_mae: float | None
    mase_scale_n: float | None
    mase_seasonal_period: int | None
    n_train: int | None
    n_test: int | None
    shutdown_point_count: int | None
    productive_point_count: int | None
    shutdown_fraction: float | None
    mae_shutdown_points: float | None
    mae_productive_points: float | None
    train_target_median_abs: float | None
    train_target_p90_abs: float | None
    test_target_median_abs: float | None
    test_target_positive_median_abs: float | None = None
    test_target_p90_abs: float | None
    seasonal_naive_mae: float | None
    missing_indicator_prevalence: float | None
    absent_indicator_prevalence: float | None
    base_channel_count: int | None
    channels_at_prevalence_ge_50pct: int | None
    top_decile_abs_error_share: float | None
    persistence_naive_mae: float | None
    labels: str

    @property
    def identity(self) -> str:
        return '|'.join((self.dataset, str(self.horizon), self.mode, self.well_or_group, self.model, self.fold_or_split))

class _Spec(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra='ignore')
    labels: dict[str, LabelDefinition]

@dataclass(frozen=True, slots=True)
class SummarySchemaError(ValueError):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail

def _threshold(spec: _Spec, label: str, key: str) -> ThresholdValue:
    definition = spec.labels.get(label)
    if not isinstance(definition, dict):
        raise SummarySchemaError(f'invalid spec label: {label}')
    thresholds = definition.get('thresholds')
    if not isinstance(thresholds, dict) or key not in thresholds:
        raise SummarySchemaError(f'invalid spec threshold: {label}.{key}')
    return thresholds[key]

def _number(spec: _Spec, label: str, key: str) -> float:
    value = _threshold(spec, label, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(value)):
        raise SummarySchemaError(f'non-numeric spec threshold: {label}.{key}')
    return float(value)

def _rows(path: Path) -> list[_Scenario]:
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = sorted(REQUIRED_COLUMNS - set(reader.fieldnames or ()))
        if missing:
            raise SummarySchemaError(f"missing required column(s): {', '.join(missing)}")
        rows: list[_Scenario] = []
        for line, raw in enumerate(reader, start=2):
            prepared = {key: None if value == '' and key not in {'well_or_group', 'recompute_error', 'mase_warning', 'labels'} else value for key, value in raw.items()}
            try:
                rows.append(_Scenario.model_validate(prepared))
            except ValidationError as exc:
                raise SummarySchemaError(f"invalid scenario row {line}: {exc.errors()[0]['msg']}") from exc
    if not rows:
        raise SummarySchemaError('scenario CSV contains no rows')
    return rows

def _classify(row: _Scenario, spec: _Spec, matched: list[float]) -> tuple[_Status, ...]:
    nonfinite_present = 'NONFINITE_PREDICTION' in row.labels.split(';')
    nonfinite_reason = str(_threshold(spec, 'NONFINITE_PREDICTION', 'metric_reason_token')) in row.recompute_error
    nonfinite = _Status.TRUE if nonfinite_reason or (nonfinite_present and _number(spec, 'NONFINITE_PREDICTION', 'nonfinite_value_count_min') <= 1) else _Status.NOT_ASSESSABLE if nonfinite_present or not row.has_test_predictions else _Status.FALSE
    allowed_value = _threshold(spec, 'MASE_DENOMINATOR_INSTABILITY', 'allowed_denominator_sources')
    allowed = tuple(allowed_value) if isinstance(allowed_value, list) else ()
    scale_limit = max(_number(spec, 'MASE_DENOMINATOR_INSTABILITY', 'mase_scale_n_floor'), _number(spec, 'MASE_DENOMINATOR_INSTABILITY', 'seasonal_period_multiplier') * (row.mase_seasonal_period or 0))
    mase_known = row.mase_valid is not None or bool(row.mase_denominator_source) or row.raw_train_naive_mae is not None or (row.mase_scale_n is not None)
    unstable = (row.mase_valid is not True and mase_known) or (row.mase_denominator_source is not None and row.mase_denominator_source not in allowed) or bool(row.mase_warning) or (row.raw_train_naive_mae is not None and row.raw_train_naive_mae <= _number(spec, 'MASE_DENOMINATOR_INSTABILITY', 'tiny_denominator_max')) or (row.mase_scale_n is not None and row.mase_scale_n <= scale_limit)
    mase_status = _Status.TRUE if unstable else _Status.FALSE if mase_known else _Status.NOT_ASSESSABLE
    model_known = bool(row.status) or row.effective_mase is not None
    model_failed = (row.status is not None and row.status != str(_threshold(spec, 'MODEL_FAILURE', 'required_status_token'))) or (row.effective_mase is not None and row.r2 is not None and (row.effective_mase >= _number(spec, 'MODEL_FAILURE', 'effective_mase_min')) and (row.r2 <= _number(spec, 'MODEL_FAILURE', 'r2_max')))
    model_status = _Status.TRUE if model_failed else _Status.FALSE if model_known else _Status.NOT_ASSESSABLE
    counts_known = row.n_train is not None and row.n_test is not None
    insufficient = counts_known and ((row.n_train or 0) < _number(spec, 'HORIZON_DATA_INSUFFICIENT', 'train_horizon_multiplier') * row.horizon or (row.n_test or 0) < _number(spec, 'HORIZON_DATA_INSUFFICIENT', 'test_horizon_multiplier') * row.horizon)
    horizon_status = _Status.TRUE if insufficient else _Status.FALSE if counts_known else _Status.NOT_ASSESSABLE
    sparse_mode = str(_threshold(spec, 'SPARSE_WELL', 'applies_to_mode'))
    sparse = counts_known and row.mode == sparse_mode and ((row.n_train or 0) < max(_number(spec, 'SPARSE_WELL', 'train_floor'), _number(spec, 'SPARSE_WELL', 'train_horizon_multiplier') * row.horizon) or (row.n_test or 0) < max(_number(spec, 'SPARSE_WELL', 'test_floor'), _number(spec, 'SPARSE_WELL', 'test_horizon_multiplier') * row.horizon))
    sparse_status = _Status.TRUE if sparse else _Status.NOT_ASSESSABLE if row.mode == sparse_mode and (not counts_known) else _Status.FALSE
    regime_counts = row.shutdown_point_count is not None and row.productive_point_count is not None and (row.shutdown_fraction is not None)
    regime_gate = regime_counts and (row.shutdown_point_count or 0) >= _number(spec, 'SHUTDOWN_REGIME_FAILURE', 'min_shutdown_points') and ((row.productive_point_count or 0) >= _number(spec, 'SHUTDOWN_REGIME_FAILURE', 'min_productive_points')) and ((row.shutdown_fraction or 0) >= _number(spec, 'SHUTDOWN_REGIME_FAILURE', 'min_shutdown_fraction'))
    regime_metrics = row.mae_shutdown_points is not None and row.mae_productive_points is not None
    regime_failed = regime_gate and regime_metrics and ((row.mae_shutdown_points or 0) / max(row.mae_productive_points or 0, _number(spec, 'SHUTDOWN_REGIME_FAILURE', 'finite_epsilon')) >= _number(spec, 'SHUTDOWN_REGIME_FAILURE', 'mae_ratio_min'))
    regime_status = _Status.TRUE if regime_failed else _Status.NOT_ASSESSABLE if not regime_counts or (regime_gate and (not regime_metrics)) else _Status.FALSE
    scale_known = None not in (row.train_target_median_abs, row.train_target_p90_abs, row.test_target_median_abs, row.test_target_p90_abs)
    median_ratio = math.inf if row.train_target_median_abs == 0 and row.test_target_median_abs != 0 else 1.0 if row.train_target_median_abs == 0 else (row.test_target_median_abs or 0) / (row.train_target_median_abs or 1)
    p90_ratio = math.inf if row.train_target_p90_abs == 0 and row.test_target_p90_abs != 0 else 1.0 if row.train_target_p90_abs == 0 else (row.test_target_p90_abs or 0) / (row.train_target_p90_abs or 1)
    median_shift = scale_known and abs(median_ratio - 1) > _number(spec, 'TARGET_SCALE_SHIFT', 'median_relative_shift_max')
    p90_shift = scale_known and abs(p90_ratio - 1) > _number(spec, 'TARGET_SCALE_SHIFT', 'p90_relative_shift_max')
    naive_known = row.raw_train_naive_mae is not None and row.seasonal_naive_mae is not None
    naive_ratio = math.inf if row.seasonal_naive_mae == 0 and row.raw_train_naive_mae != 0 else 1.0 if row.seasonal_naive_mae == 0 else (row.raw_train_naive_mae or 0) / (row.seasonal_naive_mae or 1)
    shifted = median_shift or p90_shift or (naive_known and (naive_ratio < _number(spec, 'TARGET_SCALE_SHIFT', 'naive_mae_ratio_min') or naive_ratio > _number(spec, 'TARGET_SCALE_SHIFT', 'naive_mae_ratio_max')))
    shift_status = _Status.TRUE if shifted else _Status.FALSE if scale_known else _Status.NOT_ASSESSABLE
    encoded_channel_threshold = float(''.join(filter(str.isdigit, 'channels_at_prevalence_ge_50pct'))) / 100
    missing_known = row.missing_indicator_prevalence is not None and row.absent_indicator_prevalence is not None and (row.base_channel_count is not None) and row.base_channel_count > 0 and (row.channels_at_prevalence_ge_50pct is not None) and _number(spec, 'MISSINGNESS_HEAVY', 'channel_prevalence_min') == encoded_channel_threshold
    missing_heavy = missing_known and ((row.missing_indicator_prevalence or 0) >= _number(spec, 'MISSINGNESS_HEAVY', 'overall_prevalence_min') or (row.channels_at_prevalence_ge_50pct or 0) / (row.base_channel_count or 1) >= _number(spec, 'MISSINGNESS_HEAVY', 'channel_share_min'))
    missing_status = _Status.TRUE if missing_heavy else _Status.FALSE if missing_known else _Status.NOT_ASSESSABLE
    hetero_mode = str(_threshold(spec, 'MULTIWELL_HETEROGENEITY', 'applies_to_mode'))
    quantile_method_supported = _threshold(spec, 'MULTIWELL_HETEROGENEITY', 'quantile_method') == 'linear'
    hetero_known = row.mode != hetero_mode or (len(matched) >= _number(spec, 'MULTIWELL_HETEROGENEITY', 'min_matched_per_well_rows') and quantile_method_supported)
    ordered = sorted(matched)
    positions = [(len(ordered) - 1) * float(name.removeprefix('p')) / 100 for name in 'per_well_p90_p10_ratio_min'.removeprefix('per_well_').removesuffix('_ratio_min').split('_')]
    quantiles = [ordered[math.floor(position)] + (ordered[math.ceil(position)] - ordered[math.floor(position)]) * (position - math.floor(position)) for position in positions] if ordered else [0.0, 0.0]
    high, low = quantiles
    hetero_ratio = math.inf if low == 0 and high > 0 else 0.0 if low == 0 else high / low
    hetero = row.mode == hetero_mode and hetero_known and (row.effective_mase is not None) and (hetero_ratio >= _number(spec, 'MULTIWELL_HETEROGENEITY', 'per_well_p90_p10_ratio_min')) and (row.effective_mase >= _number(spec, 'MULTIWELL_HETEROGENEITY', 'multiwell_vs_median_ratio_min') * float(np.median(matched)))
    hetero_status = _Status.TRUE if hetero else _Status.NOT_ASSESSABLE if row.mode == hetero_mode and (not hetero_known) else _Status.FALSE
    range_method_supported = _threshold(spec, 'TARGET_RANGE_DOMINATION', 'quantile_method') == 'linear'
    range_known = row.test_target_positive_median_abs is not None and row.test_target_p90_abs is not None and (row.top_decile_abs_error_share is not None) and range_method_supported
    dominated = range_known and (row.test_target_p90_abs or 0) / max(row.test_target_positive_median_abs or 0, _number(spec, 'TARGET_RANGE_DOMINATION', 'finite_epsilon')) >= _number(spec, 'TARGET_RANGE_DOMINATION', 'range_ratio_min') and ((row.top_decile_abs_error_share or 0) >= _number(spec, 'TARGET_RANGE_DOMINATION', 'top_decile_error_share_min'))
    range_status = _Status.TRUE if dominated else _Status.FALSE if range_known else _Status.NOT_ASSESSABLE
    baseline_known = row.mae is not None and row.persistence_naive_mae is not None
    baseline = baseline_known and (row.mae or 0) >= _number(spec, 'BASELINE_BEATS_MODEL', 'mae_ratio_min') * (row.persistence_naive_mae or 0)
    baseline_status = _Status.TRUE if baseline else _Status.FALSE if baseline_known else _Status.NOT_ASSESSABLE
    return (nonfinite, mase_status, model_status, horizon_status, sparse_status, regime_status, shift_status, missing_status, hetero_status, range_status, baseline_status)

def _metadata(rows: list[_Scenario], included: list[_Scenario], reasons: Counter[str], collapsed_count: int) -> dict[str, JsonValue]:
    return {'provenance_subset': list(PROVENANCE), 'row_count': len(included), 'excluded_count': len(rows) - len(included), 'excluded_reasons': dict(sorted(reasons.items())), 'collapsed_row_count': collapsed_count}

def write_summary(scenarios_csv: Path, spec_path: Path, out_json: Path, out_md: Path) -> None:
    """Classify scenario identities and write deterministic JSON and Markdown summaries."""
    try:
        spec = _Spec.model_validate_json(spec_path.read_text(encoding='utf-8'))
    except ValidationError as exc:
        raise SummarySchemaError(f"invalid audit spec: {exc.errors()[0]['msg']}") from exc
    if set(spec.labels) != set(LABEL_NAMES):
        raise SummarySchemaError(f'audit spec label mismatch: {sorted(set(LABEL_NAMES) - set(spec.labels))}')
    rows = _rows(scenarios_csv)
    per_well: dict[tuple[str, int, str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row.mode == 'per_well' and row.effective_mase is not None:
            per_well[row.dataset, row.horizon, row.model, row.fold_or_split].append(row.effective_mase)
    label_output: dict[str, LabelOutput] = {}
    classified: dict[str, dict[_Status, list[str]]] = {name: {_Status.TRUE: [], _Status.FALSE: [], _Status.NOT_ASSESSABLE: []} for name in LABEL_NAMES}
    for row in rows:
        statuses = _classify(row, spec, per_well[row.dataset, row.horizon, row.model, row.fold_or_split])
        for name, status in zip(LABEL_NAMES, statuses, strict=True):
            classified[name][status].append(row.identity)
    for name in LABEL_NAMES:
        values = classified[name]
        missing_positive = sum(row.test_target_positive_median_abs is None for row in rows) if name == 'TARGET_RANGE_DOMINATION' else 0
        reason_counts = {reason: count for reason, count in (('missing_positive_target_median_abs', missing_positive), ('missing_required_evidence', len(values[_Status.NOT_ASSESSABLE]) - missing_positive)) if count}
        label_entry: LabelOutput = {'true_count': len(values[_Status.TRUE]), 'false_count': len(values[_Status.FALSE]), 'not_assessable_count': len(values[_Status.NOT_ASSESSABLE]), 'true_identities': sorted(values[_Status.TRUE]), 'false_identities': sorted(values[_Status.FALSE]), 'not_assessable_identities': sorted(values[_Status.NOT_ASSESSABLE]), 'not_assessable_reason_counts': reason_counts}
        label_output[name] = label_entry
    eligible: list[_Scenario] = []
    excluded = Counter[str]()
    for row in rows:
        if row.effective_mase_provenance not in PROVENANCE:
            excluded[f"provenance:{row.effective_mase_provenance or 'missing'}"] += 1
        elif row.status != 'ok':
            excluded['status_not_ok'] += 1
        elif row.effective_mase is None or not math.isfinite(row.effective_mase):
            excluded['missing_or_nonfinite_effective_mase'] += 1
        else:
            eligible.append(row)
    groups: dict[tuple[str, int, str, str, str], list[float]] = defaultdict(list)
    for row in eligible:
        effective_mase = row.effective_mase
        if effective_mase is not None:
            groups[row.dataset, row.horizon, row.mode, row.model, row.fold_or_split].append(effective_mase)
    collapsed: list[Collapsed] = [(*key, float(np.mean(values))) for key, values in sorted(groups.items())]
    if not collapsed:
        raise SummarySchemaError('no selection-grade effective MASE rows')
    mase_values = np.asarray([value[-1] for value in collapsed], dtype=np.float64)
    meta = _metadata(rows, eligible, excluded, len(collapsed))
    statistics: dict[str, JsonValue] = {'median_effective_mase': {**meta, 'value': float(np.median(mase_values))}, 'p90_effective_mase': {**meta, 'value': float(np.quantile(mase_values, 0.9))}, 'share_mase_lt_1': {**meta, 'value': float(np.mean(mase_values < 1))}, 'share_mase_gt_10': {**meta, 'value': float(np.mean(mase_values > 10))}}
    worst = sorted(collapsed, key=lambda value: (-value[-1], value[:-1]))[:10]
    statistics['worst_scenarios'] = {**meta, 'values': [{'dataset': value[0], 'horizon': value[1], 'mode': value[2], 'model': value[3], 'fold_or_split': value[4], 'effective_mase': value[5]} for value in worst]}
    for key_name, position, field in (('per_dataset_median', 0, 'dataset'), ('per_horizon_median', 1, 'horizon'), ('per_mode_median', 2, 'mode')):
        grouped: dict[str | int, list[float]] = defaultdict(list)
        for value in collapsed:
            group_key: str | int = value[1] if position == 1 else str(value[position])
            grouped[group_key].append(value[-1])
        statistics[key_name] = {**meta, 'values': [{field: key, 'median_effective_mase': float(np.median(values)), 'scenario_count': len(values)} for key, values in sorted(grouped.items(), key=lambda item: str(item[0]))]}
    fold_included = [row for row in eligible if row.fold_or_split.startswith('cv_fold_')]
    fold_reasons = excluded.copy()
    fold_reasons['not_cv_fold'] += len(eligible) - len(fold_included)
    fold_values: dict[str, list[float]] = defaultdict(list)
    for value in collapsed:
        if value[4].startswith('cv_fold_'):
            fold_values[value[3]].append(value[-1])
    fold_meta = _metadata(rows, fold_included, fold_reasons, sum(len(values) for values in fold_values.values()))
    dispersions: list[JsonValue] = []
    for model, values in sorted(fold_values.items()):
        if len(values) >= 2:
            iqr = float(np.quantile(values, 0.75)) - float(np.quantile(values, 0.25))
            dispersions.append({'model': model, 'fold_count': len(values), 'std': float(np.std(values)), 'iqr': iqr})
    statistics['per_model_fold_dispersion'] = {**fold_meta, 'values': dispersions}
    persistence_included = [row for row in eligible if row.mae is not None and row.persistence_naive_mae is not None]
    persistence_reasons = excluded.copy()
    persistence_reasons['missing_model_or_persistence_mae'] += len(eligible) - len(persistence_included)
    persistence_groups: dict[tuple[str, int, str, str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in persistence_included:
        persistence_groups[row.dataset, row.horizon, row.mode, row.model, row.fold_or_split].append((row.mae or 0, row.persistence_naive_mae or 0))
    persistence_flags = [float(np.mean([pair[0] for pair in pairs])) >= float(np.mean([pair[1] for pair in pairs])) for pairs in persistence_groups.values()]
    persistence_meta = _metadata(rows, persistence_included, persistence_reasons, len(persistence_flags))
    statistics['persistence_beats_model_share'] = {**persistence_meta, 'value': float(np.mean(persistence_flags))}
    output = {'schema': 'forecasting_diagnostic_summary', 'schema_version': 1, 'input_row_count': len(rows), 'statistics': statistics, 'labels': label_output, 'governance': {'evidence_bucket': 'diagnostic', 'raw_scale_metrics_pooled_across_datasets': False, 'preprocessing_selection_performed': False}}
    _ = out_json.parent.mkdir(parents=True, exist_ok=True)
    _ = out_md.parent.mkdir(parents=True, exist_ok=True)
    _ = out_json.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    worst_lines = ['| dataset | horizon | mode | model | fold/test | effective MASE |', '| --- | ---: | --- | --- | --- | ---: |', *[f'| {value[0]} | {value[1]} | {value[2]} | {value[3]} | {value[4]} | {value[5]:.6g} |' for value in worst]]
    label_lines = ['| label | true | false | not assessable |', '| --- | ---: | ---: | ---: |', *[f'| {name} | {classified[name][_Status.TRUE].__len__()} | {classified[name][_Status.FALSE].__len__()} | {classified[name][_Status.NOT_ASSESSABLE].__len__()} |' for name in LABEL_NAMES]]
    _ = out_md.write_text('# Forecasting diagnostic summary\n\nDiagnostic evidence only. No preprocessing selection or performance claim is made.\n\n## Audited MASE statistics\n\n' + f'Selection-grade provenance rows: {len(eligible)} included, {len(rows) - len(eligible)} excluded; collapsed to {len(collapsed)} scenario values.\n\n' + f'- Median effective MASE: {float(np.median(mase_values)):.6g}\n- P90 effective MASE: {float(np.quantile(mase_values, 0.9)):.6g}\n- Share MASE < 1: {float(np.mean(mase_values < 1)):.6g}\n- Share MASE > 10: {float(np.mean(mase_values > 10)):.6g}\n\n## Worst scenarios by audited MASE\n\n' + '\n'.join(worst_lines) + '\n\n## Label classification\n\n' + '\n'.join(label_lines) + '\n', encoding='utf-8')
