# Contributing

Thank you for your interest in `offshore-dl`. This repository holds the finalized codebase and provenance records for the accompanying MSc dissertation ([samaronejr/msc-thesis](https://github.com/samaronejr/msc-thesis)), so pull requests should preserve historical evidence, lockfiles, and evaluation contracts.

## Before opening a pull request

1. Read [AGENTS.md](AGENTS.md) and [docs/PROJECT_MAP.md](docs/PROJECT_MAP.md) to confirm where your change belongs.
2. Set up the locked CPython 3.11 CPU environment described in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).
3. Run the local offline checks from the repository root:
   ```bash
   make check-imports
   make test
   make lint
   ```
4. Keep changes focused on a single scope. When modifying data preprocessing, model interfaces, or metric contracts, update the corresponding synthetic tests in the same pull request.

## Pull request guidelines

- Leave preserved historical artifacts under `reports/` and `results/pre_fix/`, dependency locks under `requirements/`, and `tests/baselines/` unmodified unless you are explicitly resolving a tracked baseline node (see [docs/CI.md](docs/CI.md)).
- Keep datasets, SQLite files, model weights, MLflow runs, and credentials out of Git.
- New tests run under the offline synthetic CPU execution policy (`CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) and must avoid downloading model weights or reading external dataset files.
- Report any bugs, documentation gaps, or reproduction questions through [GitHub Issues](https://github.com/samaronejr/offshore-dl/issues).
