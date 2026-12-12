# Continuous integration policy

This policy is for maintainers changing tests, test environments, or required
checks. After reading it, a maintainer should be able to run the first hosted
baseline bootstrap or an ordinary baseline shrink without masking a failure.

## Governing principle

CI guarantees **no new red and no masked red**. A raw pytest exit code is not
converted into a green result. Where inherited failures are expected, pytest
finishes writing JUnit, logs, collection totals, and the exact failed-node set;
the node-set policy then decides the job conclusion. Infrastructure exits and
collection errors are always hard failures.

The historical 50-node and provisional 44-node/50-node files are local campaign
evidence. They do not drive the GitHub-hosted blocking comparison. The hosted
CPU partition has its own reviewed pair:

```text
tests/baselines/inherited_failures_hosted_cpu_py311.txt
tests/baselines/inherited_failures_hosted_cpu_py311.md
```

Those files do not exist until an actual Ubuntu 24.04 hosted measurement has
been reviewed. CI never creates, edits, commits, or uploads a replacement for a
committed baseline.

## Lane policy

| Check | Branch-protection status | Contract |
| --- | --- | --- |
| `baseline-vs-head` | Required | Runs the manifest-defined hosted CPU/Python 3.11 partition and enforces bootstrap or the normal three-set rule |
| `contract-scientific` | Required | Runs the focused scientific contract files |
| `audit-suites / A1` through `audit-suites / B9` | Required | Runs the canonical audit nodes |
| `compile-import` | Required | Compiles source, scripts, and tests, then checks packaging imports |
| `strict-json` | Required | Exercises strict parsers, serializers, and claim-grade writers |
| `artifact-schemas-hpo-prediction-campaign` | Candidate required check | Runs HPO, prediction, and campaign schema ownership |
| `artifact-schemas-preprocessing` | Candidate required check | Runs preprocessing schema ownership |
| `artifact-schemas-forecasting-ganymede` | Candidate required check | Runs the ganymede-parametrized and untagged forecasting schema nodes |
| `artifact-schemas-forecasting-volve` | Candidate required check | Runs the volve-parametrized forecasting schema nodes |
| `artifact-schemas-forecasting-spe-berg` | Candidate required check | Runs the spe_berg-parametrized forecasting schema nodes |
| `artifact-schemas-forecasting-inner-mongolia` | Candidate required check | Runs the inner_mongolia-parametrized forecasting schema nodes |
| `ruff-delta` | Required | Fails on ruff diagnostics introduced against the merge base |
| `hash-determinism` | Required | Exercises deterministic hashes, fingerprints, and byte-stable manifests |
| `fail-closed-boundaries` | Required | Rejects malformed, nonfinite, identity-drifted, and forged inputs |
| `typing-evidence (non-blocking)` | Informational only | Runs pinned basedpyright and reports its true conclusion |
| `ruff-evidence (non-blocking)` | Informational only | Runs pinned Ruff and reports its true conclusion |

“Informational” means the check is not selected in branch protection. It does
not mean failures are converted to success. No workflow uses
`continue-on-error`.

## First hosted-baseline bootstrap

All CPU test lanes use `scripts/ci/install_locked_cpu_environment.sh` with the
unchanged `requirements/cpu.lock.txt` and the verification-only
`requirements/verification-jsonschema.lock.txt`. The latter pins jsonschema
4.26.0, jsonschema-specifications 2025.9.1, referencing 0.37.0 and rpds-py 0.30.0
to the four wheels recorded in `docs/consolidation-source-map.json`. Both locks
are included in each CPU lane's cache key. The extension is retrieved into a
fresh retained wheel directory and installed without an index, dependency
resolution or source builds, with mandatory hashes. Original package versions
and VCS identities must remain unchanged. `scripts/ci/verification_environment.py`
then verifies the original pins, extension dependency compatibility, actual
Draft202012Validator behavior and native rpds imports in the parent and a fresh
child. The same installer serves the manual measurement lane; this does not
authorize dispatching it.

The historical CPU digest remains `cpu_lock_sha256` / `lockfile_sha256`.
`verification_lock_sha256` records the new layer separately, and baseline policy
receipts contain the explicit pair as `cpu_verification_lockset`. The extension
does not change production dependencies, historical execution locks or failure
baselines. Offline controls and the real-weight execution refusal remain active;
a selected unauthorized weight case still fails before its loading fixtures.

The first hosted baseline is an explicit one-time PR mode. It is legal only
when every condition below is true:

1. The hosted `.txt` baseline is absent from the PR base.
2. The hosted `.txt` baseline and `.md` rationale are both newly added in the PR.
3. The PR body contains exactly one exact line: `baseline-bootstrap: yes`.
4. The PR body contains no `resolved-nodes:` declaration.

> **Ordering matters.** The policy reads the PR body from the workflow event
> payload, which GitHub captures when the run is triggered. Editing the PR body
> after a push does not reach an already-triggered run, and re-running that run
> replays the same stale payload. Add the declaration to the PR body **before**
> the push you expect to satisfy the gate, or push again afterwards to raise a
> fresh `synchronize` event carrying the current body.

5. The hosted partition completes with zero collection errors.
6. The measured hosted failed-node set exactly equals the committed hosted `.txt` file.

Bootstrap performs **HEAD measurement versus HEAD baseline self-consistency**.
It does not run `git show` for a nonexistent base file and does not claim that a
base-versus-HEAD comparison occurred. If the base baseline is absent and the
exact bootstrap declaration is missing, the job fails before pytest.

The uploaded bootstrap receipt records at least:

- `bootstrap_mode=true`, `base_baseline_present=false`, and
  `head_baseline_present=true`;
- source commit and repository tree hash;
- hosted runner image label, image version, OS, and architecture;
- Python version and CPU lock SHA-256;
- partition-manifest SHA-256 and exact pytest command;
- collected, selected, deselected, passed, failed, skipped, xfailed, xpassed,
  and collection-error totals;
- the sorted exact failed-node IDs and final policy verdict.

The baseline files must be prepared from a reviewed manual hosted measurement.
Copying provisional local nodes into the hosted files is not a bootstrap.

## Normal three-set rule

After the base hosted baseline exists, bootstrap is disabled. For base set `B`
and measured failed nodes at HEAD `H`, the gate computes:

| Set | Definition | Result |
| --- | --- | --- |
| New | `H − B` | Always fails; the baseline may not grow to absorb it |
| Resolved | `B − H` | Fails unless the PR declares every node and removes exactly those nodes |
| Still inherited | `B ∩ H` | Remains visible and does not fail by itself |

The committed HEAD hosted baseline must also exactly equal the measured set.
This prevents a stale baseline from retaining a resolved node or omitting a
current failure.

An intentional shrink uses this exact PR-body structure:

```text
baseline-change: yes

resolved-nodes:
  - tests/test_file.py::test_exact_node
  - tests/test_file.py::TestClass::test_exact_method
```

The same PR must change the hosted `.txt` and `.md` files together. The declared
set must exactly equal the removed set. Duplicate declarations, extra
declarations, undeclared removals, baseline growth, one-file changes, and a
bootstrap declaration after the base exists all fail.

## Hosted measurement evidence

`Hosted CPU baseline measurement` is a manual `workflow_dispatch` workflow. It
does not claim a baseline comparison. Its purpose is to produce the actual
Ubuntu 24.04 evidence needed to draft the first reviewed hosted baseline pair.

The workflow captures pytest status explicitly so JUnit, logs, receipts,
collection totals, and failed-node IDs are written before the measurement
verdict. Exit codes 0 and 1 are valid measurement outcomes; any infrastructure
exit, missing summary, non-positive selected count, failed-count/node-set
mismatch, or collection error makes the manual measurement red. Artifacts are
uploaded with `if: always()`.

## Artifact-schema shards

The original artifact-schema lane passed in **24m08s** under a 25-minute cap.
It was slow and fragile, not broken or hung. It is split by semantic ownership:

- `artifact-schemas-hpo-prediction-campaign`: HPO result schema, prediction
  artifacts, and campaign manifest;
- `artifact-schemas-preprocessing`: preprocessing schema;
- four `artifact-schemas-forecasting-*` shards, one per dataset, because the
  forecasting module alone measured 1313s locally and a file-level split would
  have left one shard near 24 minutes.

Shard membership is proved over collected pytest node IDs rather than file paths,
since the forecasting shards are subsets of one module. A shard also fails if it
reaches the 1200s budget, so growth forces another split instead of drifting
toward the timeout. All shards run in parallel with independent 30-minute limits.
The shard helper prints
`intersection`, then fails unless `union == original_set` and
`intersection == empty`. The workflow obtains its pytest paths from that helper,
so a separate YAML list cannot silently drop or duplicate a file. Each shard
writes its duration and pytest exit code to the GitHub job summary.

If either shard exceeds 20 minutes on a hosted runner, split it again before
selecting it as a required branch-protection check.

## GPU/Mamba external gate

There is no hosted `gpu-optional` job. A GitHub-hosted CPU runner is guaranteed
not to prove CUDA/Mamba behavior, so such a job is a fake gate.

The separately reviewed GPU/Mamba gate remains mandatory for MambaSL, FK-MAD,
Mamba dependency, CUDA path, or trainer GPU-behavior changes. It must run on a
real CUDA runner with the pinned Mamba environment and preserve its own receipt.
Hosted CPU evidence cannot satisfy, simulate, waive, or baseline that gate.

Campaign posture remains unchanged: M4 is paused, M5–M10 are no-go, and
`promotion_allowed=false`.

## Branch-protection handoff

Do not select a check until its exact name has appeared on GitHub and its hosted
runtime is acceptable. Replace the old `artifact-schemas` context with both new
shard names only after each has stayed below 20 minutes:

```text
artifact-schemas-hpo-prediction-campaign
artifact-schemas-preprocessing
artifact-schemas-forecasting-ganymede
artifact-schemas-forecasting-volve
artifact-schemas-forecasting-spe-berg
artifact-schemas-forecasting-inner-mongolia
ruff-delta
```

Do not add `typing-evidence`, `ruff-evidence`, the manual hosted measurement,
or a simulated hosted GPU check to required contexts. Branch protection is a
reviewed administrator action; no workflow edits repository protection.

## References

- [GitHub Actions workflow syntax](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax)
- [GitHub Actions workflow commands and job summaries](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-commands)
