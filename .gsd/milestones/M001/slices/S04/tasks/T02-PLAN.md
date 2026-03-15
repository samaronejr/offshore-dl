---
estimated_steps: 5
estimated_files: 4
---

# T02: run_experiment CLI entrypoint and end-to-end integration test

**Slice:** S04 — LSTM Baseline (End-to-End Proof)
**Milestone:** M001

## Description

Create the `run_experiment.py` CLI module that wires config → dataset → CV → model → ExperimentRunner. This is the user-facing entry point: `python -m offshore_dl.run_experiment --model lstm --dataset 3w`. Also write integration tests proving the full pipeline works with LSTM on synthetic data.

## Steps

1. Create `src/offshore_dl/run_experiment.py`:
   - Parse CLI args: `--model` (lstm), `--dataset` (3w, ganymede, cdf), `--max-epochs`, `--batch-size`, `--device`
   - Registry mapping model names to classes and dataset names to (DatasetClass, CVStrategy, task, default_kwargs)
   - Load and merge configs: `base.yaml` + `data/{dataset}.yaml` + `models/{model}.yaml`
   - Instantiate model, dataset, CV strategy
   - Call `ExperimentRunner.run()` and print aggregate metrics
   - Save results JSON to `results/{model}/{dataset}.json`
2. Create `src/offshore_dl/__main__.py` for `python -m offshore_dl` shortcut pointing to run_experiment
3. Write integration test in `tests/test_lstm.py`: tiny synthetic dataset through full ExperimentRunner with LSTMModel (not real data — keep fast)
4. Verify imports work: `python -m offshore_dl.run_experiment --help`
5. Test with `--model lstm --dataset 3w --max-epochs 1` on real data (quick sanity check)

## Must-Haves

- [ ] `run_experiment.py` accepts --model, --dataset, --max-epochs CLI args
- [ ] Registry correctly maps model/dataset names to classes
- [ ] ExperimentRunner.run() completes for LSTM on synthetic data in integration test
- [ ] Results JSON saved to `results/{model}/{dataset}.json`
- [ ] `python -m offshore_dl.run_experiment --help` works

## Verification

- `pytest tests/test_lstm.py -v` — all tests including integration pass
- `python -m offshore_dl.run_experiment --help` — shows usage
- `pytest tests/ -v` — full suite green

## Inputs

- `src/offshore_dl/models/lstm.py` — LSTMModel from T01
- `src/offshore_dl/training/experiment.py` — ExperimentRunner
- `src/offshore_dl/data/datasets.py` — Dataset classes
- `src/offshore_dl/evaluation/cv.py` — CV strategies

## Expected Output

- `src/offshore_dl/run_experiment.py` — CLI entrypoint module
- `src/offshore_dl/__main__.py` — Package __main__ shortcut
- Updated `tests/test_lstm.py` — integration tests added
