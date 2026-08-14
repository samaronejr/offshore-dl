# Continuous integration policy

_M1 / PR-A1 + PR-A2 policy for preserving inherited failures without hiding regressions._

---

## 🛡️ Governing principle

This repository is not all-green. At campaign commit
`c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86`, the measured suite contained
**50 inherited failed nodes, 3,477 passed nodes, 4 skipped nodes, and 0 errors**.
The source of truth is
[`tests/baselines/inherited_failures.txt`](../tests/baselines/inherited_failures.txt),
with per-node class and rationale in
[`tests/baselines/inherited_failures.md`](../tests/baselines/inherited_failures.md).

CI guarantees **no new red and no masked red**. It does not compare only total
failure counts, auto-rewrite a baseline, skip inherited failures, or claim the
repository is all-green.

```mermaid
flowchart LR
    accTitle: Three-Set Failure Gate
    accDescr: The committed baseline and HEAD JUnit failures produce new, resolved, and still-inherited sets; new or undeclared resolved nodes block a pull request.

    baseline["📋 Committed baseline"] --> compare["⚙️ Compare node identities"]
    head["🧪 HEAD JUnit failures"] --> compare
    compare --> new_red["❌ New nodes"]
    compare --> resolved["⚠️ Resolved nodes"]
    compare --> still_red["📝 Still inherited"]
    new_red --> block["🔒 Block merge"]
    resolved --> declared{"Declared and removed?"}
    declared -->|No| block
    declared -->|Yes| permit["✅ Permit intentional shrink"]
    still_red --> permit
```

The workflows use GitHub's standard `pull_request`, `push`, permissions, job,
and concurrency syntax.[^1]

## 🚦 Lane policy

All blocking lanes are defined in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).
Informational lanes are defined in
[`informational.yml`](../.github/workflows/informational.yml) and have explicit
`continue-on-error: true` at job scope.

| Check | Status | Contract |
| --- | --- | --- |
| `baseline-vs-head` | Blocking | Runs the full suite, writes JUnit XML, and invokes `scripts/ci/compare_failed_nodes.py` against the inherited baseline |
| `contract-scientific` | Blocking | Runs the focused PR #8 scientific contract files |
| `audit-suites / A1` through `audit-suites / B9` | Blocking | Runs the exact D-3 canonical node IDs under their audit labels |
| `compile-import` | Blocking | Compiles `src`, `scripts`, and `tests`, then checks packaging imports against the inherited subset for that file |
| `strict-json` | Blocking | Exercises strict parsers, serializers, and claim-grade JSON writers |
| `artifact-schemas` | Blocking | Exercises HPO v2, prediction, preprocessing, forecasting, and campaign schemas |
| `hash-determinism` | Blocking | Repeats canonical hash, fingerprint, and byte-stable manifest contracts |
| `fail-closed-boundaries` | Blocking | Rejects wrong kind/version, nonfinite values, identity drift, unknown wells, and forged boundaries |
| `typing-evidence (non-blocking)` | Informational | Runs pinned `basedpyright`; no committed type configuration or diagnostic baseline exists yet |
| `ruff-evidence (non-blocking)` | Informational | Runs pinned Ruff without fabricating a clean lint baseline; no Ruff configuration exists yet |
| `gpu-optional (non-blocking)` | Informational | Records CUDA and `mamba_ssm` availability, then runs MambaSL/FK-MAD tests only when both exist |

Every pytest process inherits `PYTHONPATH=src`. Every job uses Python 3.11,
`actions/checkout@v4`, `actions/setup-python@v5`, pip caching, and
`pip install -e ".[dev,stats]"`.

## 🔍 Three-set anti-masking rule

For baseline set `B` and failed nodes at HEAD `H`, the comparator computes:

| Set | Definition | Merge effect |
| --- | --- | --- |
| New | `H − B` | Always blocks; the baseline may not grow to absorb it |
| Resolved | `B − H` | Blocks unless every node is declared and removed in the same PR |
| Still inherited | `B ∩ H` | Remains visible but does not block by itself |

This catches the netting case where one inherited node disappears while one
new node appears. Equal totals do not imply equal node identities.

The full-suite pytest command may return status `1`, because inherited failures
are expected. The workflow captures only statuses `0` and `1`, requires the
JUnit file to exist, and lets the comparator decide the gate. Pytest statuses
for usage, internal, interruption, or no-tests errors block immediately. There
is no `|| true` or blocking-job `continue-on-error`.

Collection errors remain red. `--continue-on-collection-errors` allows the
remaining tests to produce evidence, but an error that cannot be represented by
the current comparator's pytest-node parser blocks explicitly before comparison;
it is never dropped from the report.

## ✏️ Declaring intentional resolutions

A PR that intentionally fixes inherited nodes must include this exact structure
in its description, using plain node IDs without Markdown backticks:

```text
baseline-change: yes

resolved-nodes:
  - tests/test_file.py::test_exact_node
  - tests/test_file.py::TestClass::test_exact_method
```

The same PR must:

1. Remove exactly those nodes from `tests/baselines/inherited_failures.txt`
2. Update their rationale/disposition in `tests/baselines/inherited_failures.md`
3. Include no new baseline node
4. Pass the comparator against both the PR baseline and the base branch baseline

The workflow rejects duplicate declarations, undeclared removals, extra
declarations, additions, changing only one baseline artifact, and baseline-file
changes without the exact `baseline-change: yes` line. A PR that resolves a
node but does not update both artifacts also blocks.

> ⚠️ **Policy:** CI never writes either committed baseline file. Baseline edits
> are human-reviewed source changes only.

## 🖥️ Environment boundaries

### Python, imports, and spreadsheet readers

Python 3.11 is mandatory because the declared TimesFM extra is constrained to
Python `<3.12`. Omitting `PYTHONPATH=src` has historically generated bogus
mass-failure captures, so it is set at workflow scope.

`openpyxl` is still absent from `pyproject.toml` at this SHA, although the SPE
Berg, Inner Mongolia, and Volve preprocessors require it. CI installs the
measured `openpyxl==3.1.5` explicitly. Removing that explicit install is a
packaging/environment change and requires a new baseline comparison.

### Dataset-free and PyWavelets behavior

The authoritative baseline was measured without external datasets. GitHub-hosted
runners also receive no 3W, CDF, Ganymede, SPE Berg, Volve, or Inner Mongolia
data, so that part of class (d) remains environment-consistent. The full class
(d) set contains 23 nodes; six are wavelet nodes caused by absent `pywt`, and
the remaining nodes are data/optional-capability boundaries.

CI intentionally does not install PyWavelets in M1 because the authoritative
baseline was measured without it. Installing it would resolve six nodes and
must be handled as an explicit environment change with `baseline-change: yes`
and all six node IDs in `resolved-nodes:`.

### Mamba and hosted CPU runners

The authoritative baseline was measured with `mamba_ssm` present. Standard
GitHub-hosted runners have neither the CUDA toolchain needed to build
`mamba-ssm` nor a GPU. M1 therefore does **not** attempt to install it. The
consequence is not silently allowlisted: a direct FK-MAD module collection
error or any other no-mamba delta is new red and blocks `baseline-vs-head`.

This is the chosen conservative approach. M1 does not invent a hosted-CI
allowlist from unmeasured assumptions and does not reuse the GPU baseline as if
the environments were equivalent. If hosted CPU CI must become merge-capable
without Mamba, the team must first run an authoritative full-suite measurement
on the exact hosted image, then submit a separate reviewed PR that:

1. Introduces a clearly named CI-specific baseline as data
2. Records Python, package, CPU/GPU, dataset, and collection-error provenance
3. Declares every node difference from the campaign baseline
4. Updates the workflow without weakening the campaign baseline

Until that evidence exists, hosted no-mamba drift remains a visible blocking
environment incompatibility. Real MambaSL/FK-MAD CUDA evidence belongs in the
non-blocking GPU lane on a reviewed self-hosted runner with a pinned backend.

## 🔒 Branch protection handoff

Do not run these commands until all check names have appeared at least once on
GitHub. The branch-protection endpoint replaces the complete protection object,
requires repository administrator permissions, and supports strict required
status checks plus PR review requirements.[^2]

Replace `OWNER/REPO`, inspect existing protection, then apply the complete
policy:

```bash
REPO="OWNER/REPO"

gh api \
  -H "Accept: application/vnd.github+json" \
  -H "X-GitHub-Api-Version: 2026-03-10" \
  "repos/$REPO/branches/main/protection"

gh api --method PUT \
  -H "Accept: application/vnd.github+json" \
  -H "X-GitHub-Api-Version: 2026-03-10" \
  "repos/$REPO/branches/main/protection" \
  --input - <<'JSON'
{
  "required_status_checks": {
    "strict": true,
    "contexts": [
      "baseline-vs-head",
      "contract-scientific",
      "audit-suites / A1",
      "audit-suites / A2",
      "audit-suites / A3",
      "audit-suites / A4",
      "audit-suites / A5",
      "audit-suites / A6",
      "audit-suites / A7",
      "audit-suites / B1",
      "audit-suites / B2",
      "audit-suites / B3",
      "audit-suites / B4",
      "audit-suites / B5",
      "audit-suites / B6",
      "audit-suites / B7",
      "audit-suites / B8",
      "audit-suites / B9",
      "compile-import",
      "strict-json",
      "artifact-schemas",
      "hash-determinism",
      "fail-closed-boundaries"
    ]
  },
  "enforce_admins": true,
  "required_pull_request_reviews": {
    "dismiss_stale_reviews": true,
    "require_code_owner_reviews": false,
    "required_approving_review_count": 1,
    "require_last_push_approval": true
  },
  "restrictions": null,
  "required_linear_history": false,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "block_creations": false,
  "required_conversation_resolution": true,
  "lock_branch": false,
  "allow_fork_syncing": false
}
JSON
```

Verify the resulting policy:

```bash
gh api \
  -H "Accept: application/vnd.github+json" \
  -H "X-GitHub-Api-Version: 2026-03-10" \
  "repos/$REPO/branches/main/protection" \
  --jq '{strict: .required_status_checks.strict,
         contexts: .required_status_checks.contexts,
         approvals: .required_pull_request_reviews.required_approving_review_count,
         admins: .enforce_admins.enabled,
         force_pushes: .allow_force_pushes.enabled,
         deletions: .allow_deletions.enabled}'
```

The informational check names must not be added to `required_status_checks`.
Branch protection is a reviewed human action; neither workflow configures it.

## 📚 References

[^1]: GitHub. “Workflow syntax for GitHub Actions.” _GitHub Docs_. https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax

[^2]: GitHub. “REST API endpoints for protected branches.” _GitHub Docs_. https://docs.github.com/en/rest/branches/branch-protection
