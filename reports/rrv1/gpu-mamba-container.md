# rrv1 GPU/Mamba container reproducibility evidence

> **Sections 1–8 below are SUPERSEDED ROUND-1 CANDIDATE — HISTORICAL BUILD
> EVIDENCE ONLY.** They describe the first candidate, which ran Python
> `3.11.0rc1`, resolved its runtime dynamically, and produced image
> `sha256:77e4e699…` with wheel hashes `bc864614…` / `a458143e…`. None of those
> identities describe the current candidate. The current evidence is the
> Round-2 addendum and the Round-3 section at the end of this file.

Bound to base `49cda23d0447cff275cb68247858e6852c7f02a4`, tree
`116a9932aa58d08ac9fe24b4af602f30a1240f18`. Addresses issue #12.
`promotion_allowed=false`. No benchmark or canary was executed.

This is a new evidence record. It does not replace or rewrite
`reports/rrv1/torch-cpu-bridge.md` or any earlier environment snapshot.

## 1. Reproduction of the original failure

| Field | Value |
|---|---|
| Docker | 29.7.1, build e9452d6 |
| BuildKit / buildx | 29.7.1 / v0.36.0 |
| Host architecture | x86_64 |
| Base image index digest | `sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6` |
| Base image amd64 digest | `sha256:0bb88834d973ca1b450fcc2a05333c6fe45510bee289912a5391274c351c4a4d` |
| Command | `docker build --target train -t offshore-dl:repro-49cda23d -f docker/Dockerfile .` |
| Target | `train` |
| Source SHA / tree | `49cda23d…` / `116a9932…` |
| Exit code | 1 |

Failing step:

```
RUN pip install --no-build-isolation "causal-conv1d>=1.4.0" "mamba-ssm>=2.2.0"
```

First error:

```
Preparing metadata (pyproject.toml) did not run successfully.
  File "setup.py", line 18, in <module>
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
ModuleNotFoundError: No module named 'wheel'
error: metadata-generation-failed  ->  causal-conv1d
```

Measured package state inside the unmodified base stage: `pip==26.2.1`,
`setuptools==59.6.0`, `packaging==26.3`, **`wheel` absent**, **`ninja` absent**.
`--no-build-isolation` provisions no build dependencies, and current pip no
longer seeds `wheel` into a venv, so metadata generation cannot run.

Consequence: the previously published local `offshore-dl:train` image contained
no `mamba_ssm`, `causal_conv1d` or `selective_scan_cuda` at all, so it could not
serve as the authoritative GPU environment.

## 2. Dependency and build impact

| Package | Measured before | Candidate | Why needed | Scope | Model families | Numerical runtime change |
|---|---|---|---|---|---|---|
| pip | 26.2.1 (unpinned upgrade) | `26.2.1` pinned | remove unpinned upgrade | build | all | no |
| setuptools | 59.6.0 | `80.9.0` | 59.6.0 predates modern extension metadata | build | MambaSL, FK-MAD | no |
| wheel | absent | `0.45.1` | direct cause of the failure | build | MambaSL, FK-MAD | no |
| packaging | 26.3 | `26.3` unchanged | version parsing during build | build | MambaSL, FK-MAD | no |
| ninja | absent | `1.13.0` | parallel CUDA extension compile | build | MambaSL, FK-MAD | no |
| numpy | absent in builder | `2.3.5` | torch extension build imports numpy | build | MambaSL, FK-MAD | no |
| torch | 2.5.1+cu124 | `2.5.1+cu124` unchanged | extensions must link the runtime torch | runtime | all | no |
| causal_conv1d | `>=1.4.0` (never installed) | `==1.6.2.post1` | lock-declared exact version | runtime | MambaSL, FK-MAD | first working install |
| mamba_ssm | `>=2.2.0` (never installed) | `==2.3.1` | lock-declared exact version | runtime | MambaSL, FK-MAD | first working install |
| CUDA runtime base | runtime image | unchanged | final image stays toolchain-free | runtime | all | no |
| CUDA devel base | not used | builder only | supplies nvcc | build | MambaSL, FK-MAD | no |

Version decisions come from `requirements/gpu.lock.txt` where declared
(`causal_conv1d==1.6.2.post1`, `mamba_ssm==2.3.1`, `packaging==26.3`,
`ninja==1.13.0`, `numpy==2.3.5`, `torch==2.5.1+cu124`) and from measurement in
the candidate build otherwise (`pip`, `setuptools`, `wheel`).

## 3. Route selection

**Route A — immutable prebuilt wheels: REJECTED on evidence.** torch
`2.5.1+cu124` reports `_GLIBCXX_USE_CXX11_ABI=False`, so it requires
`cu12torch2.5cxx11abiFALSE` artifacts. Published assets for the pinned versions
cover torch 2.6, 2.7, 2.8, 2.9 and 2.10 only:

| Package | torch2.5 assets for the pinned version |
|---|---|
| `causal_conv1d==1.6.2.post1` | 0 |
| `mamba_ssm==2.3.1` | 0 |

Older releases do ship torch2.5 wheels, but adopting them would silently change
the pinned Mamba versions; raising torch to 2.6 would invalidate the measured
2.5.1 runtime and the existing CPU-bridge evidence. Neither was done.

**Route B — pinned multi-stage source build: SELECTED.** A digest-pinned CUDA
devel builder compiles both extensions against the exact runtime torch; only the
resulting wheels are copied into the digest-pinned runtime image, which keeps no
compiler or CUDA development toolchain.

`CAUSAL_CONV1D_FORCE_BUILD=TRUE` and `MAMBA_FORCE_BUILD=TRUE` stop each
`setup.py` from downloading a prebuilt wheel, which would otherwise install a
differently-linked binary. `TORCH_CUDA_ARCH_LIST="8.0;8.6"` bounds compile time
to A100 and the RTX 3090 used for validation; `MAX_JOBS=4` bounds builder memory.

## 4. Image and artifact identities

| Item | Value |
|---|---|
| Builder base index digest | `sha256:622e78a1d02c0f90ed900e3985d6c975d8e2dc9ee5e61643aed587dcf9129f42` |
| Builder base amd64 digest | `sha256:0a1cb6e7bd047a1067efe14efdf0276352d5ca643dfd77963dab1a4f05a003a4` |
| Runtime base index digest | `sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6` |
| Candidate train image ID | `sha256:77e4e69971422b305a1cd9e0705067cfea6fc2d3fc3e2664217b67441870aee6` |
| Candidate train image size | 6,658,259,091 bytes |
| GPU lock SHA256 | `7c7447533063168134bf99316c219ad43ec82cccf40ea160e6f2797e717c294e` |
| CPU lock SHA256 | `31b1896af3fc9ca82629f4aa88936f23829313608fae6cee1abbbaaefd7bd2ea` |
| pip freeze SHA256 (train) | `0b90b8d95fd57316a1eaa13be8bfbf0353affa455e79d7d2a0b7e22a64a5e7c2` |

Generated wheels:

```
bc8646148973053a294fb71e95485ad06f29494b8bf3dc37848c52229838445f  causal_conv1d-1.6.2.post1-cp311-cp311-linux_x86_64.whl
a458143ec3701a55a54863e824ca9569236e4b69ed05a459e8480ddc54f37e3e  mamba_ssm-2.3.1-cp311-cp311-linux_x86_64.whl
```

The candidate image is local only; no immutable registry digest exists because
it has not been pushed.

## 5. Import matrix in the final runtime image

RTX 3090, driver 580.173.02, torch `2.5.1+cu124`, CUDA 12.4, cuDNN 90100,
`_GLIBCXX_USE_CXX11_ABI=False`, Python `3.11.0rc1`.

| Probe | Result |
|---|---|
| `torch.cuda.is_available()` | `True` |
| `transformers.PatchTSTForClassification` | ok (transformers 5.15.0) |
| `import einops` | ok (0.8.2) |
| `import causal_conv1d` | ok (1.6.2.post1) |
| `import mamba_ssm` | ok (2.3.1) |
| `import selective_scan_cuda` | ok (compiled `.so`) |
| `selective_scan_fn` | ok |
| `import tirex` | ok |
| `import chronos` | ok (2.3.1) |
| `import timesfm` | ok |
| `MODEL_REGISTRY` | `mambasl=True, fkmad=True` |

No stub was used. `selective_scan_cuda` resolves to
`/opt/venv/lib/python3.11/site-packages/selective_scan_cuda.cpython-311-x86_64-linux-gnu.so`.

## 6. Bounded real GPU execution

Registry-resolved construction, CUDA forward, scalar loss, backward, one AdamW
step, checkpoint save, and cross-process reopen. Synthetic tensors only; no
campaign dataset was loaded.

| Field | MambaSL | FK-MAD |
|---|---|---|
| Input shape / dtype | `[4, 32, 6]` float32 | `[4, 32, 6]` float32 |
| Forward shape / dtype | `[4, 4]` float32 | `[4, 4]` float32 |
| Forward finite | yes | yes |
| Loss (run 1 / run 2) | 1.37776542 / 1.37776542 | 1.37664866 / 1.37664866 |
| Gradient norm sum (run 1 / run 2) | 3.618265 / 3.618265 | 1.38988 / 1.38988 |
| All gradients finite | yes | yes |
| Peak GPU memory | 18,805,248 B | 17,912,320 B |
| Checkpoint SHA256 | `a56bf08c…` | `ca02b23b…` |
| Reopened state hash | `dc7bbf68…` | `8a0b26dc…` |
| Reopen matches saved | yes | yes |
| ABI / undefined symbol error | none | none |
| Selective-scan failure | none | none |

Loss, gradient norms, shapes, dtypes and peak memory reproduce exactly across
independent processes, and the checkpoint round-trip is bit-exact. The
post-optimizer parameter-state hash is **not** bit-stable between runs
(`dc7bbf68…` vs `c56fb178…` for MambaSL): ordinary CUDA reduction
non-determinism, not an ABI fault. Strict-determinism settings were not
requested for these probes.

## 7. Tests

Inside the candidate image: `tests/test_mambasl.py` 21 passed;
`tests/test_mambasl_availability.py` 3 passed; `tests/test_packaging_imports.py`
2 failed / 6 passed — both failures are already in
`tests/baselines/inherited_failures_hosted_cpu_py311.txt`;
`tests/test_fkmad.py` 2 failed / 24 passed.

`tests/test_docker_gpu_environment.py` adds 21 structural regressions: 21 passed.

**The two `tests/test_fkmad.py::TestFKMADInputNormModes` failures are
pre-existing source behaviour, not caused by this change.** They reproduce
identically on unmodified merge-commit source in a different environment
(local CPU virtualenv), asserting tensor closeness in FK-MAD input-normalization
modes. `tests/test_fkmad.py` is `ignore`d by the hosted partition, so these were
never measured by the hosted baseline. They were not absorbed into any baseline
and were not repaired here: correcting them would change FK-MAD numerical
behaviour and requires a separate reviewed scientific source pull request.

## 8. Limitations

- The candidate image is local; no registry digest exists.
- `TORCH_CUDA_ARCH_LIST` covers 8.0 and 8.6 only. Another HPC GPU class needs
  the list extended and the wheels rebuilt.
- The base image ships Python `3.11.0rc1`, a release candidate.
- Post-optimizer parameter state is not bit-reproducible without strict
  determinism settings.
- Issue #13 remains blocked: no Singularity/Apptainer and no SLURM client are
  available, so `sif_sha256` stays `null` and no real receipt exists.
- Issue #14 remains open: datasets are unchanged by this pull request.


---

# Addendum — enforced full-environment reproducibility

Independent review found the Mamba source-build repair valid but the image not
locked as a *complete* environment. This addendum records the corrections. It
does not restate or replace section 1–8 above.

## A. Interpreter is pinned, not distribution-supplied

The measured GPU snapshot is Python `3.11.14`; the first candidate reported
`3.11.0rc1` because Ubuntu 22.04 ships a release candidate as `python3.11`. The
interpreter is now compiled from a checksum-pinned python.org tarball in a
dedicated stage and copied into **both** the builder and the runtime.

| Field | Value |
|---|---|
| Version | `3.11.14` |
| Tarball SHA256 | `563d2a1b2a5ba5d5409b5ecd05a0e1bf9b028cf3e6a6f0c87a5dc8dc3f2d9182` |
| Size | 26,561,042 bytes |
| Enforcement | build fails unless the runtime reports exactly `3.11.14` |

Both stages consume one `COPY --from=pythonbuild`, so builder and runtime
cannot diverge.

## B. Runtime is installed from the lock, not resolved

`pip install -e ".[fm,dev]"`, `pip install aeon peft lightgbm` and the unpinned
TiRex Git URL are gone from the image. The runtime installs
`requirements/gpu-runtime.lock.txt`, derived from the measured snapshot by
`scripts/ci/derive_gpu_runtime_lock.py` and identical to it except that the two
CUDA extensions are removed (they are installed from locally built wheels,
because the toolchain-free runtime cannot compile them). The project itself is
installed with `pip install -e . --no-deps`.

`scripts/ci/verify_gpu_runtime_environment.py` runs at build time, normalizes
the realized freeze, and fails on any missing package, version drift, or
unlocked package. Only `pip`, `setuptools`, `wheel` and the local project are
exempt; the compiled extensions are deliberately **not** exempt, so their
versions are still enforced against the full snapshot.

Result: `python: 3.11.14 (expected 3.11.14)`, `locked entries: 156`,
`realized entries: 159`, `environment matches the committed GPU lock`.
TiRex resolves to `2226da4c9fa298ff34ad5af05369851674d622e5`.

## C. Sources are hash-pinned

`requirements/mamba-build.lock.txt` pins the sdists and the builder consumes it
with `--require-hashes`:

```
245e314ea21064ded7a5bf6b3b842b644aa6f92e45cecfe3e935629744c35ff4  causal_conv1d-1.6.2.post1.tar.gz
4d529477ad94753962216d583fc8f1c127c717b7d7c875d6bbb9376366d0d761  mamba_ssm-2.3.1.tar.gz
```

## D. Two independent builds

| Field | Build 1 | Build 2 | Equal |
|---|---|---|---|
| Python full version | 3.11.14 | 3.11.14 | yes |
| Interpreter build stamp | Aug 15 2026 22:08:06 | Aug 15 2026 22:08:06 | yes |
| causal_conv1d sdist SHA256 | `245e314e…` | `245e314e…` | yes |
| mamba_ssm sdist SHA256 | `4d529477…` | `4d529477…` | yes |
| causal_conv1d wheel SHA256 | `0265c4e5…` | `2b7f2364…` | **no** |
| mamba_ssm wheel SHA256 | `2bb7ab68…` | `e7582383…` | **no** |
| `causal_conv1d_cuda…so` SHA256 | `25802d5f…` | `25802d5f…` | yes |
| `selective_scan_cuda…so` SHA256 | `0807aca6…` | `0807aca6…` | yes |
| Normalized freeze SHA256 | `e7bd052e…` | `e7bd052e…` | yes |
| TiRex resolved commit | `2226da4c…` | `2226da4c…` | yes |
| Image ID | `sha256:9a4f8702…` | `sha256:fa3229d5…` | **no** |

**Classification: dependency-locked rebuild with byte-identical compiled
extensions. Not a byte-reproducible image.**

The wheel archives differ while the extension binaries inside them are
byte-identical, which points at archive metadata (member timestamps) rather than
at compiler nondeterminism. Image IDs differ for the same reason plus layer
metadata. `SOURCE_DATE_EPOCH` and a deterministic archive step were not
introduced here.

Caveat recorded rather than hidden: the two builds report the same interpreter
build stamp, so the `pythonbuild` layer was reused rather than independently
recompiled. Interpreter identity across the two builds is therefore established
by layer reuse, not by independent reproduction.

## E. Revalidation

Import matrix on the rebuilt image: all green, no stubs, `MODEL_REGISTRY`
reporting `mambasl=True, fkmad=True`, torch `2.5.1+cu124`, CUDA available on the
RTX 3090, Python `3.11.14`.

Bounded GPU probes reproduce the earlier numbers exactly under the new
interpreter: MambaSL loss `1.37776542` and gradient-norm sum `3.618265`;
FK-MAD loss `1.37664866` and gradient-norm sum `1.38988`; both
`reopen_matches_saved=true` across processes.

Tests in the rebuilt image: `test_mambasl.py` 21 passed;
`test_mambasl_availability.py` 3 passed; `test_packaging_imports.py` 2 failed /
6 passed with both failures already in the committed baseline. On the host,
`test_docker_gpu_environment.py` 34 passed; inside the image the module skips,
because the build context it inspects is not shipped.

## F. Documentation defect corrected

The runtime image table in `docs/environment.md` had lost its `linux/amd64`,
`linux/arm64` and `Resolved` rows behind the wheel-builder prose. The table is
restored and `test_environment_doc_has_no_detached_table_rows` fails if any
table row is ever separated from its header again.

## G. FK-MAD failures tracked separately

The two `tests/test_fkmad.py::TestFKMADInputNormModes` nodes are tracked in
issue #20 as pre-existing scientific source behaviour, reproduced at unmodified
`main` and in the container. They were not baselined and are out of scope here.


---

# Round 3 — fail-closed verifier and one genuinely uncached build

## A. Verifier is now fail-closed

`scripts/ci/verify_gpu_runtime_environment.py` previously skipped any line
beginning with `-`, so an unrecognized directive could hide a requirement. It
now rejects every nonempty, non-comment line that is not an explicitly supported
pip option, an exact `name==version`, or a structurally valid `name @ URL`.

- duplicate canonical names are rejected, including `foo-bar` / `foo_bar` / `foo.bar`;
- a conflicting duplicate is an error, never a silent overwrite;
- an exact duplicate line is an error;
- VCS requirements must carry a 40-character commit, and that commit is preserved verbatim;
- local wheel filenames are parsed with `packaging.utils.parse_wheel_filename`, not by splitting on hyphens;
- `pip freeze` failure or timeout is fail-closed;
- exemptions remain exactly `pip`, `setuptools`, `wheel`, and the local project;
- `causal-conv1d` and `mamba-ssm` are **not** exempt;
- the exact Python-version rejection is unchanged.

The uncached build immediately exercised this: inside the image `pip freeze`
renders the editable project as bare `-e /app` with no egg fragment. Rather than
allowing any editable, the verifier now accepts an editable only when its
`pyproject.toml` declares the local project name; a foreign editable, or one
with no manifest, is rejected.

`tests/test_verify_gpu_runtime_environment.py` covers 34 cases, the majority of
them rejections.

## B. Genuinely uncached build

```
docker build --no-cache --target train -t ol:train3-nocache -f docker/Dockerfile .
```

Source `03aeaaa…` plus the verifier correction, tree recorded in the PR body.
Docker 29.7.1, buildx v0.36.0, x86_64. Only 2 CACHED entries appeared, both base
image resolution; `pythonbuild` executed, verifying the tarball checksum and
compiling CPython, and the interpreter build stamp moved from
`Aug 15 2026 22:08:06` to `Aug 16 2026 00:45:09`.

| Field | Prior candidate | Uncached build | Equal |
|---|---|---|---|
| Python full version | 3.11.14 | 3.11.14 | yes |
| Interpreter build stamp | Aug 15 22:08:06 | Aug 16 00:45:09 | no |
| `python3.11` SHA256 | `ca252588…` | `0e6bd604…` | no |
| `libpython3.11.a` SHA256 | `a54d6499…` | `999d8191…` | no |
| SOABI | `cpython-311-x86_64-linux-gnu` | same | yes |
| EXT_SUFFIX | `.cpython-311-x86_64-linux-gnu.so` | same | yes |
| Runtime dpkg manifest SHA256 | `ac657308…` | `ac657308…` | yes |
| causal_conv1d sdist | `245e314e…` | `245e314e…` | yes |
| mamba_ssm sdist | `4d529477…` | `4d529477…` | yes |
| causal_conv1d wheel | `2b7f2364…` | `b7f162f6…` | no |
| mamba_ssm wheel | `e7582383…` | `6c0de88c…` | no |
| `causal_conv1d_cuda…so` | `25802d5f…` | `47ce0467…` | no |
| `selective_scan_cuda…so` | `0807aca6…` | `b8f7be9d…` | no |
| Version-only freeze | `26d99dcf…` | `26d99dcf…` | **yes** |
| TiRex commit | `2226da4c…` | `2226da4c…` | yes |
| MambaSL loss / grad | 1.37776542 / 3.618265 | identical | yes |
| FK-MAD loss / grad | 1.37664866 / 1.38988 | identical | yes |

Builder identities from the same build: gcc `11.4.0`, nvcc `12.4.131`, builder
dpkg manifest `7794cf49…` (231 packages), runtime dpkg manifest `ac657308…`
(164 packages). Builder and runtime report the same interpreter SHA256
(`0e6bd604…`), SOABI and EXT_SUFFIX.

## C. Classification

**Dependency-locked rebuild with unexplained binary drift.**

This is the conservative label and it is chosen deliberately. The compiled
extensions are *not* stable across independent builds, so
"dependency-locked rebuild with stable compiled extensions" would overclaim, and
"byte-reproducible image" is plainly false.

The mechanism is nevertheless identified rather than mysterious. Builds 1 and 2
shared a reused `pythonbuild` layer and produced byte-identical extensions;
build 3 recompiled CPython and produced different ones. The interpreter binary
differs because the source build embeds a timestamp, and every downstream
artifact inherits that. The drift is therefore traced but not eliminated, and no
stronger claim is made until a reproducible interpreter build removes it.

What did **not** drift is what the campaign depends on: every package version,
the Python ABI fields, the runtime package manifest, the TiRex commit, and both
model probes.

## D. Scope statements

- The environment is **exact-version / dependency locked**, enforced at build time.
- The **Python interpreter and both Mamba source artifacts are hash-pinned**.
- The complete runtime package set is **not** a universal `--require-hashes` lock:
  versions are pinned and verified, but per-artifact hashes are pinned only for
  CPython and the two extension sdists.
- A **final registry digest and a canonical SIF remain required campaign
  identities** and do not exist yet; issue #13 stays blocked.
- **This pull request validates no benchmark performance.** `promotion_allowed=false`.
