# Working on offshore-dl

Start with the [project map](docs/PROJECT_MAP.md) and the relevant directory guide.
Use one checkout. A Git branch names code; a campaign identifies an experiment.

## Changes

- Keep package imports under `src/offshore_dl` and run commands from the root.
- Preserve supported scripts, configuration keys and hash-bound paths.
- Change data contracts, consumers and synthetic tests together.
- Use the [architecture guide](docs/ARCHITECTURE.md) to find shared logic.
- Keep changes focused. Stage explicit paths and review the staged diff.

## Verification

- Use CPython 3.11 and the [documented CPU setup](docs/REPRODUCIBILITY.md).
- Run `make check-imports` first. The package must resolve inside this checkout.
- Use `--help` for entry points and temporary directories for test outputs.
- Run `make test` offline. Report skips and inherited failures separately.
- Run `make lint` and distinguish existing diagnostics from new ones.
- Do not weaken tests, change baselines or relax tolerances to obtain a pass.
- Follow [CI policy](docs/CI.md) for asset, GPU and hosted checks.

## Research integrity

- Keep original evidence, checksums, source identities and locks unchanged.
- Keep Stage 1 and Stage 2, fixed settings and HPO, and target scales distinct.
- Match profiles, populations and masks before comparing measurements.
- Check the [claim ledger](reports/dissertation_claim_ledger_2026-05.md) before citing results.
- Do not commit data, databases, tracking runs, model weights or credentials.
- Training, submissions, downloads, image publication and data regeneration
  require separate authorization. The legacy DVC graph is not a quickstart.
