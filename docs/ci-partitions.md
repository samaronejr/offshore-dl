# CI test partitions and lane-local baselines

**Status:** Phase 6 items 8 and 10 defined; workflow wiring is deferred.
**Campaign posture:** PAUSED; M4 outputs remain `exploratory_pre_gate`; full HPC is no-go; `promotion_allowed=false`.

This document defines which tests belong on a GitHub-hosted CPU runner and which require the measured CUDA/Mamba environment. It is written for the engineer who will later wire the lanes without turning an environment mismatch into an inherited failure.

## Non-negotiable boundary

The two partitions are different execution environments and must use different test selections, JUnit artifacts, and failed-node baselines.

| Partition | Required capability | Included scope | Excluded scope | Merge-gate status now |
| --- | --- | --- | --- | --- |
| `hosted-cpu` | GitHub-hosted Linux CPU runner, Python 3.11, no external datasets, no CUDA/Mamba toolchain | Synthetic/unit/contract tests that execute without repository-external data and without `mamba_ssm`/`causal_conv1d` | The Mamba module suites and every test scope listed under “Dataset exclusions” | **Not eligible to gate merges:** item 9 has not been measured on an actual hosted image |
| `gpu-mamba` | NVIDIA GPU, working CUDA runtime, `mamba_ssm==2.3.1`, `causal_conv1d==1.6.2.post1`, and the complete measured GPU lock | The complete FK-MAD and MambaSL module suites | Dataset-backed campaign/integration tests unless data are separately provided and fingerprinted | Self-hosted or local only; not a standard GitHub-hosted runner |

`requirements/gpu.lock.txt` is the exact measured GPU-environment freeze. `requirements/cpu.lock.txt` is only the measured CPU-capable shared subset of that environment; it is **not** a GitHub runner image measurement and cannot serve as item 9 evidence.

## `hosted-cpu` partition

The positive definition is: collect the repository test suite, then remove the capability scopes below before execution. All remaining tests are the hosted CPU candidate partition. Tests that use synthetic temporary files remain included; “dataset-backed” means a test reads one of the external 3W, CDF, Ganymede, SPE Berg, Volve, or Inner Mongolia datasets that are not committed.

### Mamba exclusions

Exclude these modules in full:

- `tests/test_fkmad.py`
- `tests/test_mambasl.py`

The whole-module boundary is intentional. `test_fkmad.py` imports `offshore_dl.models.fkmad` during collection (`tests/test_fkmad.py:9-15`), before its CUDA skip is evaluated (`tests/test_fkmad.py:17-18`). The implementation imports `Mamba` from `mamba_ssm` at module import time (`src/offshore_dl/models/fkmad.py:23-26`). A no-Mamba host therefore cannot safely collect a CPU-only subset of that file.

`test_mambasl.py` also imports the model module and symbols during collection (`tests/test_mambasl.py:28-35`). It defines both a CUDA skip and a Mamba-backend skip (`tests/test_mambasl.py:37-42`), while the implementation probes `mamba_ssm.ops.selective_scan_interface` (`src/offshore_dl/models/mambasl.py:26-31`). Keeping the entire model suite in one capability lane avoids a misleading partial result where helper tests run but the selective-scan model is unavailable.

There are currently no registered `gpu` or `mamba` pytest markers in `pyproject.toml`; the suites use file-local `CUDA_SKIP` and `MAMBA_BACKEND_SKIP` decorators. Until a later source change introduces reviewed markers, workflow wiring must select these two module paths explicitly rather than assuming `-m "not gpu"` exists.

`causal_conv1d` has no direct project import or dedicated test. It is the compiled CUDA companion resolved for the Mamba backend and is exercised indirectly by the two module suites. Its absence is therefore part of the same capability preflight, not a CPU inherited failure.

### Dataset exclusions

Exclude these exact scopes because they read repository-external datasets:

- `tests/test_hpo_artifact_history.py::test_failed_rerun_preserves_existing_legacy_bytes_and_uses_error_sidecar` — all parameterizations.
- `tests/test_hpo_artifact_history.py::test_nonfinite_failed_rerun_preserves_existing_legacy_bytes`.
- `tests/test_hpo_artifact_success_history.py` — the complete module.
- `tests/test_integration.py::TestDataLoaderFactory` — four real-data DataLoader tests. Keep `TestBalancedBatchSampler`, which is synthetic.
- `tests/test_production.py::TestGanymedeOutputNaming` — three nodes whose current selection path reads Ganymede metadata.
- `tests/test_production.py::TestGanymedePerWell` — two real-data integration nodes, even though they already carry a data-availability skip at `tests/test_production.py:940-943`.

This is 19 dataset-backed node instances under the current parameterization: 3 artifact-history nodes, 7 artifact-success-history nodes, 4 DataLoader nodes, and 5 Ganymede production/integration nodes. The atomic-write interruption test in `test_hpo_artifact_history.py` is synthetic and remains in `hosted-cpu`.

The selection must be captured as an explicit, reviewed manifest or equivalent exact `--ignore`/`--deselect` arguments when the workflow is wired. A broad expression such as `-k "not integration"` is insufficient because several data-backed tests do not carry an integration marker and would silently depend on test names.

### Hosted CPU preflight

Before pytest, the later lane must prove and record:

- Python and pip versions;
- runner OS, architecture, image label, and image version;
- `torch.cuda.is_available() == False`;
- `mamba_ssm` and `causal_conv1d` are absent;
- all six external dataset roots are absent;
- the exact selected-node manifest and its SHA-256;
- the installed-environment freeze and its SHA-256.

If the environment violates the partition—for example, a Mamba import leaks into collection—the lane fails as a partition/setup error. That node must not be added to an inherited-failure file.

## `gpu-mamba` partition

The defined test selection is the complete pair:

```text
tests/test_mambasl.py
tests/test_fkmad.py
```

The capability preflight must succeed before pytest:

1. `torch.cuda.is_available()` is true and the GPU/driver identity is recorded.
2. `import mamba_ssm` succeeds and resolves version `2.3.1`.
3. `from mamba_ssm.ops.selective_scan_interface import selective_scan_fn` succeeds.
4. `import causal_conv1d` succeeds and resolves version `1.6.2.post1`.
5. The installed freeze matches `requirements/gpu.lock.txt` after removing only the lockfile comment header.

Why these modules belong here is source-visible:

- FK-MAD states that all tests require CUDA because `mamba_ssm` has no CPU backend (`tests/test_fkmad.py:1-4`) and applies `CUDA_SKIP` for that reason (`tests/test_fkmad.py:17-18`).
- MambaSL states the same selective-scan CPU limitation (`tests/test_mambasl.py:1-4`) and applies both CUDA and backend guards (`tests/test_mambasl.py:37-42`).

Failure of a capability preflight means “GPU/Mamba environment unavailable,” not a model-test result. On a capable runner, test failures are real `gpu-mamba` lane results and are compared only with a baseline measured for this partition and exact environment.

## Item 10: Mamba failures cannot enter the hosted baseline

**Policy: failures caused by missing `mamba_ssm`, missing `causal_conv1d`, absent CUDA, or collection of the two Mamba module suites MUST NOT be folded into the `hosted-cpu` inherited-failure baseline.**

The current 44-node artifact is only a **provisional environment measurement**. It was measured with Mamba present, from a tree that matched no commit, and must be re-measured from a clean frozen SHA in Phase 2. Importing it wholesale into a no-Mamba hosted lane would silently relabel an environment incompatibility as “inherited.” The comparator would then permit that incompatibility to persist, defeating the no-new-red/no-masked-red rule.

The provisional lineage also has two class snapshots that must not be conflated: the earlier 50-node classification was `(a)=3`, `(b)=18`, `(c)=6`, `(d)=23`; six PyWavelets resolutions led to the later 44-node artifact and `(d)=17`. Neither snapshot is an item 9 hosted-image baseline, and neither is final campaign evidence.

The enforcement rule is:

1. Mamba modules are absent from the hosted selection, so their nodes cannot enter hosted JUnit.
2. Any Mamba-related hosted collection/setup error fails before baseline comparison.
3. Baseline files never grow to absorb a capability error.
4. The GPU lane uses its own selection and baseline; no baseline crosses lanes.

## Item 9 remains unmeasured

No hosted-image-specific baseline has been measured. This workstation cannot reproduce a GitHub-hosted runner image, and a local run must not be labelled as one. **The `hosted-cpu` lane cannot gate merges until the selected suite is run on the actual hosted image and the result is reviewed.**

### Capture and storage mechanism once a hosted run is available

Use a clean frozen source SHA and store two reviewed files:

```text
tests/baselines/inherited_failures.hosted-cpu-<image-os>-<image-version>.txt
tests/baselines/inherited_failures.hosted-cpu-<image-os>-<image-version>.md
```

The `.txt` header must record the partition name; exact pytest command; selected-node-manifest SHA-256; UTC timestamp; source commit and tree hash; clean-worktree proof; runner OS/architecture/image label/image version; Python and pip versions; CPU/GPU result; explicit Mamba/causal-conv1d absence; explicit dataset absence; pip-freeze SHA-256; lockfile SHA-256; collected/passed/failed/skipped/error counts and duration; and JUnit SHA-256. The body contains only failed node IDs from the selected partition. The `.md` companion classifies every node and records remediation without normalizing environment errors into inheritance.

`compare_failed_nodes.py` already accepts an explicit `--baseline` path (`scripts/ci/compare_failed_nodes.py:84-89`). Each lane must pass it explicitly:

```text
hosted-cpu: --baseline tests/baselines/inherited_failures.hosted-cpu-<image-os>-<image-version>.txt
gpu-mamba:  --baseline tests/baselines/inherited_failures.gpu-mamba-<environment-id>.txt
```

Do not rely on the comparator's current default, `tests/baselines/inherited_failures.txt` (`scripts/ci/compare_failed_nodes.py:12`), for either partition. The JUnit input and baseline must have the same partition ID, source SHA, environment identity, and selection-manifest hash. A mismatch is a configuration error and must fail closed.

Image-version drift creates a new measurement task; it is not an automatic baseline update. The hosted lane becomes merge-blocking only after its first actual-image measurement is reviewed and committed. Workflow wiring, baseline creation, and branch-protection changes remain later work.
