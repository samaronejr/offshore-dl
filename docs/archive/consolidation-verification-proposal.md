# Verification-only dependency and CI proposal

The 2026-10-04 CI-readiness approval adopts the four-wheel verification extension
below for the common hosted CPU installer. It is now implemented in
`requirements/verification-jsonschema.lock.txt` and
`scripts/ci/verification_environment.py`; the earlier proposal remains here as
the source of the approved wheel identities and compatibility limits.

Every required CPU job, and the manual hosted CPU measurement when separately
invoked, installs the unchanged historical CPU lock followed by this extension.
Both files determine the pip cache identity. The extension is retrieved only
from the recorded wheel URLs into a fresh owned directory, checked by SHA-256,
then installed once with `--no-index --no-cache-dir --no-deps
--only-binary=:all: --require-hashes`. No source build or resolver is involved.
Original versions and VCS origins must match before installation; a package
snapshot must remain unchanged except for the four additions. The helper then
checks every original pin, extension dependency compatibility, real
Draft202012Validator positive/negative behavior and native rpds loading in the
parent and a fresh child using the same interpreter and offline CPU controls.
Failed retrieval and installation evidence is retained in the owned directory.

The historical `cpu_lock_sha256` / `lockfile_sha256` fields keep their original
meaning. A separate `verification_lock_sha256` and, in baseline policy receipts,
`cpu_verification_lockset` identify the extension. Its exact file digest is
`54d7d966a65ae19a72babc0765d6dfcfc6dd646d0402d73d7c1ef7b9d7301c6c`.
This layer does not modify execution locks, production requirements, historical
environment identities, failure baselines, or original-artifact requirements.
The existing local verification environment is reused with `--preflight` only.

## Historical proposal (superseded; do not execute these commands)

The remainder preserves the original pre-approval proposal. Its separate-job
design, statements that CI is unchanged, and installation commands are archival;
the adopted common-installer procedure above replaces them.

This is a proposal for later approval, not an applied dependency or workflow
change. The approved local environment already exists and must not be installed
again. Its results do not certify the existing hosted CPU partition.

The proposed first publication step is a separate, manually dispatched,
non-required verification job. It would measure the four-package extension and
paired source arms without changing the historical CPU/GPU execution locks or
the existing required CI contract. Making existing required jobs use that
extension would be a subsequent explicit contract change with fresh hosted
baseline measurements. A passing additional job cannot override a failing
required job.

## Exact proposed file scope

| Future file | Proposed change |
| --- | --- |
| `requirements/verification-jsonschema.lock.txt` | New four-line, hash-required verification extension shown below. No original pin is replaced. |
| `.github/workflows/forecasting-verification.yml` | New `workflow_dispatch` job, `forecasting-verification-only`, on `ubuntu-24.04`, timeout 45 minutes. Reuse the existing CPU installer in a fresh job environment, retrieve only the four listed extra wheels, install them offline, then preflight and run declared bounded groups. |
| `docs/ci.md` | Explain the separate environment identity, partial historical coverage, artifact/object prerequisites and that existing blocking gates remain authoritative. |

No implementation of these changes is included in this finalization. In
particular, `requirements/cpu.lock.txt`, `requirements/gpu.lock.txt`,
`pyproject.toml`, `.github/workflows/ci.yml`, the inherited-failure baselines,
hosted partition and `verify_locked_cpu_jobs.py` retain their existing bytes.
The existing installer and structural verifier must not acquire an exception
that lets a required job silently install arbitrary extras.

## Four approved distributions, sources and hashes

The extension must contain these exact bytes, including the final newline.
They match the approved local `additions.requirements.txt`, SHA256
`54d7d966a65ae19a72babc0765d6dfcfc6dd646d0402d73d7c1ef7b9d7301c6c`:

```text
jsonschema==4.26.0 --hash=sha256:d489f15263b8d200f8387e64b4c3a75f06629559fb73deb8fdfb525f2dab50ce
jsonschema-specifications==2025.9.1 --hash=sha256:98802fee3a11ee76ecaca44429fda8a41bff98b00a0f2838151b113f210cc6fe
referencing==0.37.0 --hash=sha256:381329a9f99628c9069361716891d34ad94af76e461dcb0335825aecc7692231
rpds-py==0.30.0 --hash=sha256:33f559f3104504506a44bb666b93a33f5d33133765b0c216a5bf2f1e1503af89
```

| Wheel | Sole approved distribution URL |
| --- | --- |
| `jsonschema-4.26.0-py3-none-any.whl` | <https://files.pythonhosted.org/packages/69/90/f63fb5873511e014207a475e2bb4e8b2e570d655b00ac19a9a0ca0a385ee/jsonschema-4.26.0-py3-none-any.whl> |
| `jsonschema_specifications-2025.9.1-py3-none-any.whl` | <https://files.pythonhosted.org/packages/41/45/1a4ed80516f02155c51f51e8cedb3c1902296743db0bbc66608a0db2814f/jsonschema_specifications-2025.9.1-py3-none-any.whl> |
| `referencing-0.37.0-py3-none-any.whl` | <https://files.pythonhosted.org/packages/2c/58/ca301544e1fa93ed4f80d724bf5b194f6e4b945841c5bfd555878eea9fcb/referencing-0.37.0-py3-none-any.whl> |
| `rpds_py-0.30.0-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` | <https://files.pythonhosted.org/packages/f8/1e/372195d326549bb51f0ba0f2ecb9874579906b97e08880e7a65c3bef1a99/rpds_py-0.30.0-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl> |

The native wheel is restricted to CPython 3.11, Linux x86_64 and a compatible
manylinux/glibc ABI. A different platform requires a separately reviewed wheel
and hash. Do not allow a source build, substitute another version, or request
`format` / `format-nongpl` extras.

The recorded metadata comparison evaluated 302 active requirements with zero
original or proposed conflicts and zero original pin changes. Existing
`attrs==26.1.0` satisfies both `attrs>=22.2.0` requirements; existing
`typing-extensions==4.16.0` satisfies `>=4.4.0` on Python 3.11. The four
new pins close `jsonschema`'s specifications/referencing/rpds requirements,
including specifications' `referencing>=0.31.0`. This is compatibility with
the recorded original pins, not permission to update them. Exact metadata is
retained in compatibility.json (`.omo/evidence/consolidation-continuation/env-proposal/compatibility.json`, private archive).

## Installation and retrieval boundary for a future fresh CI job

Reuse these existing action identities without upgrades:

- `actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1`, explicit immutable tested revision, `fetch-depth: 0`, `persist-credentials: false`.
- `actions/setup-python@5fda3b95a4ea91299a34e894583c3862153e4b97`, CPython `3.11.14`, x64.

Create a new job-owned environment and wheel directory with absent-path
preconditions under `RUNNER_TEMP`. Bind `python` and `python3` to that selected
interpreter. Run the existing
`bash scripts/ci/install_locked_cpu_environment.sh` once for this new job; it
retains the original CPU pins, CPU wheel index and editable `--no-deps` install.
This proposed network/bootstrap step is for a future fresh runner only. It is
not an instruction to reinstall or modify either borrowed environment or the
already-created local verification environment.

Retrieve each extra wheel only from its table URL into the new wheel directory,
with exact filename, byte/hash verification and a finite retrieval deadline.
Total approved extra-wheel bytes are 526,661. Disable an index-based resolution
fallback. For example, the future offline extension installation has this form
after all four verified wheels are present (`VERIFICATION_PYTHON` and
`VERIFICATION_WHEELS` are the job's recorded absolute paths):

```sh
PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 \
  "$VERIFICATION_PYTHON" -m pip install \
  --no-index --no-cache-dir --no-deps --only-binary=:all: --require-hashes \
  --find-links "$VERIFICATION_WHEELS" \
  -r requirements/verification-jsonschema.lock.txt
```

Hash-required, binary-only installation is supported by
[pip's secure-install documentation](https://pip.pypa.io/en/stable/topics/secure-installs/).
No resolver may upgrade original pins. Record interpreter/installer identity,
both lock digests, all wheel hashes, original-before/additions-after inventories,
direct URLs/VCS commit identities, installation argv and status. A guard failure
or partial creation retains its evidence and stops; there is no overwrite,
delete/retry or pin-relaxation path.

Initially do not share the additional-wheel or extended-environment cache. If a
later cache is proposed, its key must include original CPU-lock hash,
extension-lock hash, interpreter implementation/version/ABI, OS/architecture
and measured native compatibility; reused contents must be rehashed. Keeping
only the old CPU-lock key would conflate two different environments.

## Runtime preflight and declared coverage

Measure both baseline `3d2cee59ae8a06e1f4630c8508cd36174d55f03e` and the
published integration revision in the same new job environment. Each arm must
have its own explicit `PYTHONPATH=<arm>/src:<arm>:<arm>/scripts`; do not rebind
the editable installation between arms. Keep CPU-only, offline, no-bytecode,
single-thread settings and owned outputs, deadlines and fake external-command
boundaries from the accepted local harness.

Require actual parent, fresh-child, pytest and relevant spawn-worker interpreter
and module origins. Exercise real Draft202012Validator acceptance and all four
recorded refusal shapes, plus real `rpds.rpds`, NumPy and SQLite/native loading.
No stubs or collection-error baseline entries are allowed. Prove temporary
fixture interpreter aliases work before depending on them: the local copied uv
interpreter failed through an external symlink, and the accepted final run used
an explicitly recorded owned exec wrapper for three complete Stage-2 modules.
Hosted interpreter portability must be measured rather than inferred.

Use the exact existing bounded cross-track union (53 baseline / 124 candidate
selectors, 108 declared external requirements unrun), with M4, storage-signal
and manifest output isolation. Keep exact inherited failure/skip identities;
do not edit baselines or selections to turn the result green. Preserve the
900-second baseline and 1,800-second cumulative candidate bounds, including
retries. Keep overlapping counts and storage subtests separate.

The six audited launch groups are 49 / 467 / 16 / 24 / 19 / 1 cases (576),
with their recorded source/dependency/spawn bindings. The separately available
historical group has 24 cases; the recovered original-input groups have eleven
staging and one manifest case. These are separate claims, not a combined
repository pass total. Reuse receipts only if immutable source, dependency,
fixture and invocation bindings remain valid; a fresh hosted environment needs
its own runtime proofs and test measurements.

Eight original-input cases remain identity-held. The full 620-case audited
family and existing full hosted CPU partition cannot be claimed accepted until
their required original artifacts are independently authenticated and safely
available. Do not drop those cases or add blanket skips. The proposed initial
job declares bounded coverage; it does not replace the current blocking
partition or certify its collection/runtime requirements.

## Historical Git objects and local assumptions

[consolidation-source-map.json](../consolidation-source-map.json) tracks the 25
exact M4 pin/path/blob/SHA256 pairs. The required carrier is currently published
as `work/resumable-3w-hpo-sdumont2` at
`b5800be082cb2b1d5e3cf6df53ffa91cc199b219`; four original pins are ancestors of
that carrier, and `8c66094380ad0f19792dd207015f9b71e8fe659c` is retained through
authoritative main. The existing full-history all-branches checkout can retain
this closure; default shallow checkout or fetching only the integration line
cannot be assumed equivalent. See the pinned
[checkout documentation](https://github.com/actions/checkout/blob/3d3c42e5aac5ba805825da76410c181273ba90b1/README.md).

A future runner must validate every required original object and byte hash
before historical cases; missing objects are a failure, not permission to repin
or fall back to current source. Current read-only branch metadata plus local
ancestry proves a retention association, not a fresh-clone execution certificate.
The original FHPO producer objects are also present in the two independently
verified original bundles; a future job needs authenticated distribution of
those actual bundles and original inputs. Tracking their metadata does not
distribute them or the eight still-held snapshots/accounting/receipts.

The local environment uses this exact CPython binary hash:
`6ff97f602038740073dca96714310a30e303332326268e0f1bb2767edc820944`.
Its base standard library remains at
`/home/samarone/.local/share/uv/python/cpython-3.11.14-linux-x86_64-gnu`.
The physical installed inventory has 149 names; normal discovery also sees a
duplicate unchanged editable distribution through the preserved RAM `.pth`.
The local absolute paths, editable hook and binary provenance are not a portable
hosted image. A hosted CPython of the same version may have another binary hash;
measure and report it, and keep its results distinct from this local environment.

## Gates this proposal does not close

The local main-relative Ruff delta has 408 additions (396 audited-donor and
twelve earlier donor findings). The required hosted Ruff is 0.16.3; the local
authorized checker was 0.16.4. Current required collection still lacks the
jsonschema chain. Required hosted/fresh-clone execution, eight original-input
identities, task-13 original-helper provenance/distribution, checkpoint 9 and
the other recorded scientific/lifecycle gates remain unresolved. The extension
must not weaken any of them or turn informational type debt into a false pass.
