# Working on offshore-dl

Start with [docs/PROJECT_MAP.md](docs/PROJECT_MAP.md) and the relevant subdirectory README. The final dissertation ([samaronejr/msc-thesis](https://github.com/samaronejr/msc-thesis)) covers offline 3W fault classification and exploratory production forecasting on Ganymede and Volve; SPE Berg and Inner Mongolia scripts remain in the repo outside the final manuscript, and CDF anomaly-detection experiments were abandoned.

## Code changes

- Keep package code under `src/offshore_dl/` and run commands from the repository root.
- Preserve supported CLI entry points, configuration keys, and hash-bound evidence paths.
- Update data contracts, downstream consumers, and synthetic tests together.
- Check [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) before adding shared logic.
- Keep commits focused on one change set and review the staged diff before committing.

## Verification

- Use CPython 3.11 with the setup in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).
- Run `make check-imports` first so you know `offshore_dl` resolves inside this checkout.
- Smoke-test entry points with `--help` and write temporary test outputs outside tracked directories.
- Run `make test` offline and report skips or inherited baseline failures separately from new failures.
- Run `make lint` and separate existing diagnostics from newly introduced ones.
- Keep test assertions, baselines, and tolerances intact; fix regressions rather than masking them.
- See [docs/CI.md](docs/CI.md) for hosted checks, external-asset boundaries, and the separate GPU lane.

## Research integrity

- Leave historical evidence files, checksums, source pins, and lockfiles unmodified.
- Keep Stage 1 vs. Stage 2, mixed vs. real-only 3W subsets, fixed configs vs. HPO, and physical vs. log target scales separate.
- Match preprocessing profiles, well/instance populations, output projections, and masks before comparing numbers.
- Check [docs/CAMPAIGNS_AND_PROVENANCE.md](docs/CAMPAIGNS_AND_PROVENANCE.md) and [reports/dissertation_claim_ledger_2026-05.md](reports/dissertation_claim_ledger_2026-05.md) before citing historical figures.
- Keep local datasets, SQLite databases, MLflow runs, model weights, and credentials out of Git.
- Treat full training runs, Slurm submissions, weight downloads, image pushes, dataset regeneration, and the legacy `dvc.yaml` graph as separate actions requiring explicit authorization.
