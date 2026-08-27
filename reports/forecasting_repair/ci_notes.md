# Forecasting preprocessing CI notes

## Commit 3 focused gate

The exact task-16 nineteen-module gate collected 883 tests: 881 passed and two failed. The exact failure node set is a subset of `tests/baselines/inherited_failures_hosted_cpu_py311.txt`:

- `tests/test_training.py::TestExperimentRunner::test_mlflow_logging`
- `tests/test_production.py::TestEmptySplitsGuard::test_empty_splits_returns_zero_folds`

Newly passing inherited nodes:

- `tests/test_forecasting_profile_integration.py::test_optuna_objective_threads_forecasting_preprocessing_profile`
- `tests/test_production.py::TestForecastingSlurmManifestParsing::test_empty_wells_column_does_not_shift_campaign_fields`

No inherited-failure baseline was modified.
