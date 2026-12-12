# Verification and CI

Use `make check-imports` first. It checks the package path against the current checkout. `make test` runs the local synthetic CPU selection with offline model backends and the repository’s [execution guard](../scripts/ci/pytest_execution_policy.py). Use a clean checkout without datasets for the closest comparison to CI.

| Command | What it checks |
| --- | --- |
| `make help` | Available local targets |
| `make check-imports` | Interpreter and source root |
| `make test` | Local synthetic pytest run, with actual pytest exit status |
| `make lint` | Full Ruff check on Python sources, scripts and tests. Existing findings remain visible. |

The local run follows the [CPU selection](../tests/partitions/hosted_cpu_py311.txt) and leaves out the exact scientific asset cases in the [ownership manifest](../tests/partitions/hosted_cpu_ownership.json). It retains the frozen-reference assertion, replay checks and inherited failures. It is **not** a hosted acceptance measurement. See the [partition specification](ci-partitions.md) for Mamba/CUDA, dataset and weight requirements.

## Reading a pull request

The [blocking workflow](../.github/workflows/ci.yml) uses a single hosted CPU measurement. Its full comparison includes guarded refusals for missing prerequisites. The three derived reports reuse that measurement:

| Check | Meaning |
| --- | --- |
| `baseline-vs-head` | Full failed-node comparison, including unresolved external requirements. A new failure, collection error or undeclared resolution blocks the comparison. |
| `engineering-verification` | No new regression under the engineering policy. This does not mean every test passed. |
| `frozen-reference-agreement` | Byte comparison against the unchanged Stage 1 trace. Same-runtime replay is a different assertion. |
| `asset-backed-scientific-acceptance` | Requires independent evidence for real assets, runtime and resource assumptions. |

Branch protection is administrative state. The [proposed transition](ci-partitions.md#proposed-protected-check-transition-after-review) is not permission to bypass a required check. Preserve [inherited node identities](../tests/baselines/inherited_failures_hosted_cpu_py311.txt), and declare genuine resolutions in the PR. The Ruff delta check compares introduced diagnostics; it does not certify a clean repository-wide lint run.

[Detailed baseline procedure](archive/ci-policy.md) · [Campaign eligibility](CAMPAIGNS_AND_PROVENANCE.md)
