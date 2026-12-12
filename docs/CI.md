# Verification and CI

Run `make check-imports` first to confirm `offshore_dl` loads from the current checkout. `make test` then runs the local synthetic CPU partition offline under the execution guard in [pytest_execution_policy.py](../scripts/ci/pytest_execution_policy.py). For the closest match to GitHub Actions, run in a checkout without local datasets under `data/processed/`.

| Target | Purpose |
| --- | --- |
| `make help` | List available Makefile commands |
| `make check-imports` | Verify the active Python interpreter and `offshore_dl` source path |
| `make test` | Run the offline synthetic CPU pytest selection and return pytest's raw exit code |
| `make lint` | Run Ruff across `src/`, `scripts/`, and `tests/` with all existing diagnostics visible |

The local `make test` target uses [hosted_cpu_py311.txt](../tests/partitions/hosted_cpu_py311.txt) and deselects the external-asset scientific nodes listed in [hosted_cpu_ownership.json](../tests/partitions/hosted_cpu_ownership.json). It still runs the frozen-reference check, Stage 1 replay checks, and inherited baseline failures. Local runs supplement hosted CI rather than replacing it; see [ci-partitions.md](ci-partitions.md) for CUDA/Mamba, external dataset, and pretrained-weight boundaries.

## GitHub Actions checks

[ci.yml](../.github/workflows/ci.yml) runs one full hosted CPU pytest measurement (`baseline-vs-head`) alongside focused contract, schema, determinism, compile-import, and Ruff-delta suites. Three report-only jobs derive separate verdicts from the single `baseline-vs-head` artifact without reinstalling packages or rerunning pytest:

| Check | Scope |
| --- | --- |
| `engineering-verification` | Required merge gate covering current-code and self-contained contracts (including Stage 1 replays and checkpoint/RNG tests) under the no-new-regression baseline policy. Inherited baseline failures and reviewed skips remain visible. |
| `baseline-vs-head` | Full raw comparison including guarded refusals for absent external datasets and model weights. Fails whenever any new failure, collection error, or undeclared resolution appears. |
| `frozen-reference-agreement` | Byte-for-byte check against the recorded Stage 1 reference trace digest, tracked separately from same-runtime interruption replay. |
| `asset-backed-scientific-acceptance` | Tracks tests that depend on pinned model weights, real datasets, or GPU runtime evidence; remains unmet on hosted CPU runners. |

Keep [inherited_failures_hosted_cpu_py311.txt](../tests/baselines/inherited_failures_hosted_cpu_py311.txt) intact and declare any genuinely fixed baseline node in the pull request body (`resolved-nodes:`). The `ruff-delta` job blocks newly introduced diagnostics relative to `main` while leaving pre-existing lint debt tracked separately.

Further reading: [Archived CI baseline procedure](archive/ci-policy.md) · [Campaigns and provenance](CAMPAIGNS_AND_PROVENANCE.md)
