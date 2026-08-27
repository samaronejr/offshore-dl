from __future__ import annotations

import csv
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pytest

if TYPE_CHECKING:
    from src.offshore_dl.analysis.forecasting_repair_summary import (
        SummarySchemaError,
        write_summary,
    )
else:
    from offshore_dl.analysis.forecasting_repair_summary import (
        SummarySchemaError,
        write_summary,
    )
SPEC: Final = Path('reports/forecasting_repair/forecasting_audit_spec.json')
SCRIPT: Final = Path('scripts/forecasting_repair_summary.py')
STATISTIC_KEYS: Final = {'median_effective_mase', 'p90_effective_mase', 'share_mase_lt_1', 'share_mase_gt_10', 'worst_scenarios', 'per_dataset_median', 'per_horizon_median', 'per_mode_median', 'per_model_fold_dispersion', 'persistence_beats_model_share'}
LABELS: Final = {'NONFINITE_PREDICTION', 'MASE_DENOMINATOR_INSTABILITY', 'MODEL_FAILURE', 'HORIZON_DATA_INSUFFICIENT', 'SPARSE_WELL', 'SHUTDOWN_REGIME_FAILURE', 'TARGET_SCALE_SHIFT', 'MISSINGNESS_HEAVY', 'MULTIWELL_HETEROGENEITY', 'TARGET_RANGE_DOMINATION', 'BASELINE_BEATS_MODEL'}
FIELDS: Final = ('dataset', 'horizon', 'mode', 'well_or_group', 'model', 'fold_or_split', 'status', 'mae', 'r2', 'effective_mase', 'effective_mase_provenance', 'has_test_predictions', 'recompute_error', 'mase_valid', 'mase_warning', 'mase_denominator_source', 'raw_train_naive_mae', 'mase_scale_n', 'mase_seasonal_period', 'n_train', 'n_test', 'shutdown_point_count', 'productive_point_count', 'shutdown_fraction', 'mae_shutdown_points', 'mae_productive_points', 'train_target_median_abs', 'train_target_p90_abs', 'test_target_median_abs', 'test_target_positive_median_abs', 'test_target_p90_abs', 'seasonal_naive_mae', 'missing_indicator_prevalence', 'absent_indicator_prevalence', 'base_channel_count', 'channels_at_prevalence_ge_50pct', 'top_decile_abs_error_share', 'persistence_naive_mae', 'labels')

def _row(identity: int, **changes: str) -> dict[str, str]:
    row = {'dataset': f'dataset-{identity % 2}', 'horizon': str(identity + 1), 'mode': 'multi_well', 'well_or_group': '', 'model': 'lstm', 'fold_or_split': 'test', 'status': 'ok', 'mae': '0.5', 'r2': '0.5', 'effective_mase': str(identity + 1), 'effective_mase_provenance': 'stored_grouped_train', 'has_test_predictions': 'True', 'recompute_error': '', 'mase_valid': 'True', 'mase_warning': '', 'mase_denominator_source': 'grouped_train', 'raw_train_naive_mae': '1', 'mase_scale_n': '1000', 'mase_seasonal_period': '1', 'n_train': '10000', 'n_test': '1000', 'shutdown_point_count': '0', 'productive_point_count': '1000', 'shutdown_fraction': '0', 'mae_shutdown_points': '', 'mae_productive_points': '0.5', 'train_target_median_abs': '100', 'train_target_p90_abs': '200', 'test_target_median_abs': '100', 'test_target_positive_median_abs': '100', 'test_target_p90_abs': '200', 'seasonal_naive_mae': '1', 'missing_indicator_prevalence': '0.01', 'absent_indicator_prevalence': '0.01', 'base_channel_count': '10', 'channels_at_prevalence_ge_50pct': '0', 'top_decile_abs_error_share': '0.1', 'persistence_naive_mae': '1', 'labels': ''}
    row.update(changes)
    return row

def _fixture_rows() -> list[dict[str, str]]:
    floor = str(json.loads(SPEC.read_text(encoding='utf-8'))['labels']['MASE_DENOMINATOR_INSTABILITY']['thresholds']['mase_scale_n_floor'])
    rows = [_row(0, labels='NONFINITE_PREDICTION', recompute_error='nonfinite_selected_prediction', mase_scale_n=floor), _row(1, raw_train_naive_mae='0.05'), _row(2, effective_mase='3', r2='-2'), _row(3, n_train='1'), _row(4, mode='per_well', well_or_group='well-sparse', n_test='1'), _row(5, shutdown_point_count='40', productive_point_count='60', shutdown_fraction='0.4', mae_shutdown_points='4', mae_productive_points='1'), _row(6, test_target_median_abs='150'), _row(7, missing_indicator_prevalence='0.4'), _row(8, test_target_median_abs='10', test_target_positive_median_abs='10', test_target_p90_abs='120', top_decile_abs_error_share='0.6'), _row(9, mae='2', persistence_naive_mae='1', effective_mase='20'), _row(10, fold_or_split='cv_fold_0', model='patchtst', effective_mase='2'), _row(11, fold_or_split='cv_fold_1', model='patchtst', effective_mase='4'), _row(12, dataset='hetero', horizon='7', mode='multi_well', model='tcn', effective_mase='10'), _row(13, dataset='hetero', horizon='7', mode='per_well', well_or_group='well-a', model='tcn', effective_mase='1'), _row(14, dataset='hetero', horizon='7', mode='per_well', well_or_group='well-b', model='tcn', effective_mase='2'), _row(15, dataset='hetero', horizon='7', mode='per_well', well_or_group='well-c', model='tcn', effective_mase='8'), _row(16, effective_mase='', effective_mase_provenance='unavailable', persistence_naive_mae='')]
    return rows

def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer: csv.DictWriter[str] = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

def test_summary_reports_all_statistics_labels_and_reconciled_provenance(tmp_path: Path) -> None:
    # Given
    scenarios = tmp_path / 'scenarios.csv'
    out_json = tmp_path / 'summary.json'
    out_md = tmp_path / 'summary.md'
    _write_csv(scenarios, _fixture_rows())
    # When
    write_summary(scenarios, SPEC, out_json, out_md)
    summary = json.loads(out_json.read_text(encoding='utf-8'))
    # Then
    assert set(summary['statistics']) == STATISTIC_KEYS
    assert set(summary['labels']) == LABELS
    assert summary['input_row_count'] == 17
    for statistic in summary['statistics'].values():
        assert statistic['row_count'] + statistic['excluded_count'] == 17
        assert statistic['provenance_subset'] == ['stored_grouped_train', 'stored_train_flat']
    assert summary['statistics']['median_effective_mase']['value'] == 4.5
    assert summary['statistics']['p90_effective_mase']['value'] == pytest.approx(9.7)
    assert summary['statistics']['share_mase_lt_1']['value'] == 0
    assert summary['statistics']['share_mase_gt_10']['value'] == pytest.approx(1 / 14)
    assert summary['statistics']['worst_scenarios']['values'][0]['effective_mase'] == 20
    assert summary['statistics']['per_dataset_median']['values'] == [{'dataset': 'dataset-0', 'median_effective_mase': 4.0, 'scenario_count': 6}, {'dataset': 'dataset-1', 'median_effective_mase': 5.0, 'scenario_count': 6}, {'dataset': 'hetero', 'median_effective_mase': pytest.approx(41 / 6), 'scenario_count': 2}]
    assert next(item for item in summary['statistics']['per_horizon_median']['values'] if item['horizon'] == 7) == {'horizon': 7, 'median_effective_mase': 7.0, 'scenario_count': 3}
    assert summary['statistics']['per_mode_median']['values'] == [{'median_effective_mase': 5.0, 'mode': 'multi_well', 'scenario_count': 12}, {'median_effective_mase': pytest.approx(13 / 3), 'mode': 'per_well', 'scenario_count': 2}]
    assert summary['statistics']['per_model_fold_dispersion']['values'] == [{'fold_count': 2, 'iqr': 1.0, 'model': 'patchtst', 'std': 1.0}]
    assert summary['statistics']['persistence_beats_model_share']['value'] == pytest.approx(1 / 14)
    assert summary['statistics']['persistence_beats_model_share']['row_count'] == 16
    assert summary['statistics']['persistence_beats_model_share']['collapsed_row_count'] == 14
    for label in summary['labels'].values():
        assert label['true_count'] + label['false_count'] + label['not_assessable_count'] == 17
        assert label['true_identities']
    assert summary['labels']['MULTIWELL_HETEROGENEITY']['true_identities'] == ['hetero|7|multi_well||tcn|test']
    lines = out_md.read_text(encoding='utf-8').splitlines()
    table = lines.index('| dataset | horizon | mode | model | fold/test | effective MASE |')
    cells = [cell.strip() for cell in lines[table + 2].strip('|').split('|')]
    worst = summary['statistics']['worst_scenarios']['values'][0]
    assert cells[:5] == [str(worst[key]) for key in ('dataset', 'horizon', 'mode', 'model', 'fold_or_split')]
    assert float(cells[5]) == pytest.approx(worst['effective_mase'], rel=1e-5)

def test_persistence_share_collapses_per_well_rows_before_comparison(tmp_path: Path) -> None:
    # Given
    rows = [_row(20, dataset='collapse', horizon='7', mode='per_well', well_or_group='a', mae='2', persistence_naive_mae='1'), _row(21, dataset='collapse', horizon='7', mode='per_well', well_or_group='b', mae='2', persistence_naive_mae='1'), _row(22, dataset='collapse', horizon='7', mode='per_well', well_or_group='c', mae='0', persistence_naive_mae='1')]
    scenarios = tmp_path / 'collapse.csv'
    _write_csv(scenarios, rows)
    # When
    write_summary(scenarios, SPEC, tmp_path / 'collapse.json', tmp_path / 'collapse.md')
    result = json.loads((tmp_path / 'collapse.json').read_text(encoding='utf-8'))['statistics']['persistence_beats_model_share']
    # Then
    assert result['value'] == 1.0
    assert result['row_count'] == 3
    assert result['collapsed_row_count'] == 1


def test_target_range_uses_positive_only_median_and_missing_operand_is_not_assessable(tmp_path: Path) -> None:
    # Given
    rows = [_row(23, test_target_median_abs='1', test_target_positive_median_abs='20', test_target_p90_abs='120', top_decile_abs_error_share='0.6'), _row(24, test_target_median_abs='100', test_target_positive_median_abs='10', test_target_p90_abs='120', top_decile_abs_error_share='0.6'), _row(25, test_target_positive_median_abs='', test_target_p90_abs='120', top_decile_abs_error_share='0.6')]
    scenarios = tmp_path / 'range.csv'
    _write_csv(scenarios, rows)
    # When
    write_summary(scenarios, SPEC, tmp_path / 'range.json', tmp_path / 'range.md')
    label = json.loads((tmp_path / 'range.json').read_text(encoding='utf-8'))['labels']['TARGET_RANGE_DOMINATION']
    # Then
    assert label['true_identities'] == ['dataset-0|25|multi_well||lstm|test']
    assert label['false_identities'] == ['dataset-1|24|multi_well||lstm|test']
    assert label['not_assessable_reason_counts'] == {'missing_positive_target_median_abs': 1}


def test_blank_status_and_mase_evidence_are_not_assessable_but_invalid_numeric_fails(tmp_path: Path) -> None:
    # Given
    rows = [_row(26), _row(27, status='', effective_mase='', effective_mase_provenance='', mase_valid='', mase_denominator_source='', raw_train_naive_mae='', mase_scale_n='', mase_seasonal_period='')]
    scenarios = tmp_path / 'blank.csv'
    _write_csv(scenarios, rows)
    # When
    write_summary(scenarios, SPEC, tmp_path / 'blank.json', tmp_path / 'blank.md')
    result = json.loads((tmp_path / 'blank.json').read_text(encoding='utf-8'))
    # Then
    assert result['labels']['MASE_DENOMINATOR_INSTABILITY']['not_assessable_count'] == 1
    assert result['labels']['MODEL_FAILURE']['not_assessable_count'] == 1
    assert result['statistics']['median_effective_mase']['row_count'] == 1
    assert result['statistics']['median_effective_mase']['excluded_count'] == 1
    rows[1]['effective_mase'] = 'not-a-number'
    _write_csv(scenarios, rows)
    with pytest.raises(SummarySchemaError, match='invalid scenario row'):
        write_summary(scenarios, SPEC, tmp_path / 'invalid.json', tmp_path / 'invalid.md')


def test_partial_mase_evidence_with_missing_validity_is_instability(tmp_path: Path) -> None:
    # Given
    scenarios = tmp_path / 'partial-mase.csv'
    _write_csv(scenarios, [_row(28, mase_valid='')])
    # When
    write_summary(scenarios, SPEC, tmp_path / 'partial.json', tmp_path / 'partial.md')
    label = json.loads((tmp_path / 'partial.json').read_text(encoding='utf-8'))['labels']['MASE_DENOMINATOR_INSTABILITY']
    # Then
    assert label['true_identities'] == ['dataset-0|29|multi_well||lstm|test']
    assert label['not_assessable_count'] == 0


def test_heterogeneity_zero_denominator_and_quantile_method_are_governed(tmp_path: Path) -> None:
    # Given
    rows = [_row(30, dataset='zero', horizon='7', mode='multi_well', model='tcn', effective_mase='10'), *[_row(31 + index, dataset='zero', horizon='7', mode='per_well', well_or_group=f'well-{index}', model='tcn', effective_mase=value) for index, value in enumerate(('0', '0', '8'))]]
    scenarios = tmp_path / 'zero.csv'
    _write_csv(scenarios, rows)
    changed_spec = tmp_path / 'nearest.json'
    changed = deepcopy(json.loads(SPEC.read_text(encoding='utf-8')))
    changed['labels']['MULTIWELL_HETEROGENEITY']['thresholds']['quantile_method'] = 'nearest'
    _ = changed_spec.write_text(json.dumps(changed), encoding='utf-8')
    # When
    write_summary(scenarios, SPEC, tmp_path / 'linear.json', tmp_path / 'linear.md')
    write_summary(scenarios, changed_spec, tmp_path / 'nearest-output.json', tmp_path / 'nearest.md')
    linear = json.loads((tmp_path / 'linear.json').read_text(encoding='utf-8'))['labels']['MULTIWELL_HETEROGENEITY']
    nearest = json.loads((tmp_path / 'nearest-output.json').read_text(encoding='utf-8'))['labels']['MULTIWELL_HETEROGENEITY']
    # Then
    assert linear['true_identities'] == ['zero|7|multi_well||tcn|test']
    assert nearest['not_assessable_identities'] == ['zero|7|multi_well||tcn|test']


def test_changed_spec_threshold_changes_instability_labels(tmp_path: Path) -> None:
    # Given
    scenarios = tmp_path / 'scenarios.csv'
    _write_csv(scenarios, _fixture_rows())
    changed_spec = tmp_path / 'spec.json'
    spec = deepcopy(json.loads(SPEC.read_text(encoding='utf-8')))
    spec['labels']['MASE_DENOMINATOR_INSTABILITY']['thresholds']['tiny_denominator_max'] = 0.1
    _ = changed_spec.write_text(json.dumps(spec), encoding='utf-8')
    # When
    write_summary(scenarios, SPEC, tmp_path / 'original.json', tmp_path / 'original.md')
    write_summary(scenarios, changed_spec, tmp_path / 'changed.json', tmp_path / 'changed.md')
    original = json.loads((tmp_path / 'original.json').read_text(encoding='utf-8'))
    changed = json.loads((tmp_path / 'changed.json').read_text(encoding='utf-8'))
    # Then
    assert changed['labels']['MASE_DENOMINATOR_INSTABILITY']['true_count'] > original['labels']['MASE_DENOMINATOR_INSTABILITY']['true_count']

def test_missing_column_and_malformed_value_fail_closed(tmp_path: Path) -> None:
    # Given
    missing = tmp_path / 'missing.csv'
    _ = missing.write_text('dataset,effective_mase\nganymede,1\n', encoding='utf-8')
    malformed = tmp_path / 'malformed.csv'
    rows = _fixture_rows()
    rows[0]['horizon'] = 'seven'
    _write_csv(malformed, rows)
    # When / Then
    with pytest.raises(SummarySchemaError, match='missing required column'):
        write_summary(missing, SPEC, tmp_path / 'a.json', tmp_path / 'a.md')
    with pytest.raises(SummarySchemaError, match='invalid scenario row'):
        write_summary(malformed, SPEC, tmp_path / 'b.json', tmp_path / 'b.md')

def test_cli_contract_and_failures_are_explicit(tmp_path: Path) -> None:
    # Given
    scenarios = tmp_path / 'scenarios.csv'
    _write_csv(scenarios, _fixture_rows())
    base = [sys.executable, str(SCRIPT)]
    # When
    help_result = subprocess.run([*base, '--help'], check=False, capture_output=True, text=True)
    missing_result = subprocess.run([*base, '--scenarios-csv', str(tmp_path / 'absent.csv'), '--spec', str(SPEC), '--out-json', str(tmp_path / 'x.json'), '--out-md', str(tmp_path / 'x.md')], check=False, capture_output=True, text=True)
    success = subprocess.run([*base, '--scenarios-csv', str(scenarios), '--spec', str(SPEC), '--out-json', str(tmp_path / 'ok.json'), '--out-md', str(tmp_path / 'ok.md')], check=False, capture_output=True, text=True)
    # Then
    observed = {token.rstrip(',') for token in help_result.stdout.split() if token.startswith('--')}
    assert observed == {'--help', '--out-json', '--out-md', '--scenarios-csv', '--spec'}
    assert help_result.returncode == 0
    assert missing_result.returncode != 0
    assert 'absent.csv' in missing_result.stderr
    assert success.returncode == 0
