# rrv1 post-merge preflight — e1abd6d1

**Final status: `M4_HOLD`**

Authoritative source `e1abd6d1ad5c4b99e80775637ba372ab0e911f70`, tree
`9c6ab030b1a6010def471701e387fbad6b1f2bef`. `promotion_allowed=false`,
`performance_status=unknown`. No M4 canary, no negative probe, no M5–M10, no
benchmark metric, no claim promoted.

Evidence only. This document records identities and gate outcomes; it changes no
source, model, metric, tolerance, dataset, or baseline.

## Gate table

| # | Gate | Status | Evidence | Owner | Reason |
|---|---|---|---|---|---|
| 1 | Exact main SHA | PASS | `e1abd6d1…` via API and `ls-remote` | technical | matches authority |
| 2 | Exact tree | PASS | `9c6ab030…` | technical | matches authority |
| 3 | Merge ancestry | PASS | parents `49cda23d…`, `d674541b…` | technical | exactly two parents |
| 4 | Automatic Blocking CI | PASS | run 31951606337 | technical | completed/success; 27 success, 2 skipped (`baseline-vs-head`, `ruff-delta` are pull_request-only), 0 failed |
| 5 | Automatic Informational CI | PASS (by design) | run 31951606329 | technical | completed/failure, only the two documented non-blocking lanes |
| 6 | Manual exact-SHA hosted baseline | PASS | run 31952375382 | technical | verdict pass; source/tree exact; 28≡28; new 0; resolved 0; undeclared 0; collection errors 0; selected 3700 |
| 7 | Branch protection | PASS | `branches/main/protection` read-back | environment | 29 required contexts, strict, enforce_admins, force-push and deletion blocked, no informational context required |
| 8 | Independent reviewer governance | NON_PASS | issue #17 | governance | no eligible independent reviewer; approvals remain 0; not changed here |
| 9 | Clean execution worktree | PASS | `/home/samarone/Documents/final_msc_prh-rrv1-postmerge-e1abd6d1` | technical | HEAD/tree exact, porcelain empty, ancestor of origin/main, detached |
| 10 | CPU lock identity | PASS | `31b1896a…` | environment | run digest equals committed `requirements/cpu.lock.txt` |
| 11 | GPU lock identity | PASS | `7c744753…` | environment | committed `requirements/gpu.lock.txt` |
| 12 | Registry digest | **NON_PASS** | GHCR unauthenticated | environment | no `ghcr.io` entry in Docker config; token scopes lack `write:packages`; API returns 403 for packages. No digest exists, so no campaign container identity exists |
| 13 | OCI source-revision label | PASS (local only) | local image labels | environment | `org.opencontainers.image.revision=e1abd6d1…` present, but on a local image with no registry digest |
| 14 | Canonical SIF SHA256 | **NON_PASS** | `sif_sha256=null` | environment | neither `singularity` nor `apptainer` is installed |
| 15 | Real SLURM job and receipt | **NON_PASS** | none | environment | no `sbatch`/`squeue`/`sacct`/`sinfo`, no SLURM env, no cluster config. No local process was substituted |
| 16 | GPU/Mamba ABI and execution | PASS (local image) | merge-SHA image probes | technical | verifier executed uncached at the merge SHA; python 3.11.14; 156 locked / 159 realized; lock matched; MambaSL and FK-MAD CUDA forward/backward/optimizer/checkpoint reopen |
| 17 | PatchTST import | PASS | transformers 5.15.0 | technical | ok |
| 18 | TiRex import | PASS | container probe | technical | ok |
| 19 | Chronos import | PASS | chronos 2.3.1 | technical | ok |
| 20 | TimesFM import | PASS | container probe | technical | ok |
| 21 | 3W dataset fingerprint | NOT_APPLICABLE | — | data | Phase 7 requires an authoritative registry digest (gate 12); not attempted |
| 22 | Ganymede dataset fingerprint | NOT_APPLICABLE | — | data | same |
| 23 | Volve dataset fingerprint | NOT_APPLICABLE | — | data | same |
| 24 | CDF dataset fingerprint | NOT_APPLICABLE | — | data | same |
| 25 | Dataset roots read-only | NOT_APPLICABLE | — | data | no new roots produced |
| 26 | Historical-root protection | PASS | `data/`, prior roots, `results/*` untouched | data | nothing written or overwritten this task |
| 27 | Absolute result-root guard | PASS | rejection matrix | technical | rejects empty, relative, `results/`, `pre_fix`, `post_fix`, `hpo`, traversal; accepts the absolute campaign root |
| 28 | Disk headroom and M4 budget | PASS | 127 GiB free, ext4 | environment | above the 24 GiB entry threshold |
| 29 | M4 positive cells defined | NOT_APPLICABLE | — | campaign | Phase 10 cancelled: technical prerequisites 12, 14, 15 are NON_PASS |
| 30 | Negative probes defined | NOT_APPLICABLE | — | campaign | same |
| 31 | Protected worktree unchanged | PASS | `fkmad-improvement` / `d2c91de3…` / 1114 | technical | read-only verification before and after |
| 32 | Issue #20 scientific limitation disclosed | PASS | issue #20 | governance | unchanged, open; see below |

## Hosted baseline detail — run 31952375382

`source_commit=e1abd6d1…`, `repository_tree_hash=9c6ab030…`, verdict `pass`,
`errors=[]`. collected 3719 / selected 3700 / deselected 19 / passed 3667 /
failed 28 / skipped 5; `collection_errors=0`; exit 1. Measured 28 ≡ committed 28
byte-for-byte; new 0; resolved 0; undeclared resolved 0. CPU lock `31b1896a…`
and partition manifest `00ac2396…` equal the committed files. Runner
`ubuntu-24.04` `20260810.271.1` X64, Python 3.11.15, torch `2.5.1+cpu`, CUDA
unavailable, `causal_conv1d`/`mamba_ssm`/`selective_scan_cuda` all absent, no
external dataset root present. `tests/test_fkmad.py` and `tests/test_mambasl.py`
are `ignore`d by the partition, so no Mamba/CUDA test is part of it.

## Bounded GPU evidence — merge-SHA image

Local image only; there is no registry digest, so this is supporting evidence and
not a campaign container identity. The verifier layer executed uncached at the
merge SHA and reported `python: 3.11.14 (expected 3.11.14)`, `locked entries:
156`, `realized entries: 159`, `environment matches the committed GPU lock`.
Import matrix complete with no stub and no fallback: PatchTST (transformers
5.15.0), einops 0.8.2, causal_conv1d 1.6.2.post1, mamba_ssm 2.3.1,
`selective_scan_cuda`, `selective_scan_fn`, TiRex, Chronos 2.3.1, TimesFM, and
`MODEL_REGISTRY` reporting `mambasl=True, fkmad=True`. GPU lock `7c744753…`.

| Field | MambaSL | FK-MAD |
|---|---|---|
| Forward shape / dtype | `[4, 4]` float32 | `[4, 4]` float32 |
| Forward finite | yes | yes |
| Loss | 1.37776542 | 1.37664866 |
| Gradient-norm sum | 3.618265 | 1.38988 |
| Peak GPU memory | 18,805,248 B | 17,912,320 B |
| Checkpoint reopen (fresh process) | matches | matches |
| Undefined symbol / selective-scan failure | none | none |

RTX 3090, driver 580.173.02, torch `2.5.1+cu124`, CUDA 12.4. Values are identical
to the previously reviewed bounded evidence. No campaign dataset was loaded and
no benchmark metric was produced.

## Blocking dependency chain

1. **Gate 12 registry digest — NON_PASS.** GHCR is not authenticated and the
   token lacks `write:packages`. No credential was invented. Without an
   immutable registry digest there is no campaign container identity.
2. **Gates 14 and 15 SIF and SLURM — NON_PASS.** No Singularity or Apptainer and
   no SLURM client exists here. `sif_sha256` stays `null` and no local process
   was substituted for a scheduler receipt.
3. **Gates 21–25 datasets — not attempted.** Phase 7 requires a valid
   authoritative registry digest, so regeneration was not started and no root was
   created or overwritten.
4. **Gates 29–30 manifests — cancelled.** Phase 10 is legal only when every
   technical prerequisite passes.
5. **Gate 8 governance — NON_PASS.** No eligible independent reviewer exists.

## FK-MAD scientific boundary (issue #20)

Unchanged and open. The two `tests/test_fkmad.py::TestFKMADInputNormModes` nodes
were not caused by PR #19, and they do not invalidate the environment ABI probe:
FK-MAD constructs, runs a CUDA forward and backward, steps an optimizer, and
reopens a checkpoint in this image. They do block confident FK-MAD scientific
interpretation and later FK-MAD campaign work. No FK-MAD source, assertion,
tolerance, or baseline was touched, no FK-MAD confirmation was run, and no
promotion decision was made. The planned M4 positive canary cells do not include
FK-MAD.

---

# Addendum — registry push attempt at e1abd6d1

Status unchanged: **`M4_HOLD`**. This addendum records a second attempt at the
registry gate and its outcome. No gate was reclassified after the fact.

## What was attempted

The authoritative train image was rebuilt from the clean detached worktree at
`e1abd6d1` for `linux/amd64`, target `train`, with the verifier forced to
execute rather than resolve from cache.

| Field | Value |
|---|---|
| Build command | `docker build --platform linux/amd64 --no-cache-filter train --target train --label …revision=e1abd6d1… -t ghcr.io/samaronejr/offshore-dl:rrv1-e1abd6d1 -t ghcr.io/samaronejr/offshore-dl:sha-e1abd6d1ad5c -f docker/Dockerfile .` |
| Source commit | `e1abd6d1ad5c4b99e80775637ba372ab0e911f70` |
| Repository tree | `9c6ab030b1a6010def471701e387fbad6b1f2bef` |
| Local image ID | `sha256:7854e5ee62240174f695ebee67aa47d4ac37bbe5880a63edaf7314c49dff6e0b` |
| Image size | 6,698,179,561 bytes |
| Build log SHA256 | `c587ac52c060ac51518531f442e6b8dbc36723affce0a7ddd8b7709bc0fd0359` |
| GPU lock SHA256 | `7c7447533063168134bf99316c219ad43ec82cccf40ea160e6f2797e717c294e` |

Verifier executed at this tree, **not cached**, reporting `python: 3.11.14
(expected 3.11.14)`, `locked entries: 156`, `realized entries: 159`,
`--expected-local-project-root /app`, and `environment matches the committed GPU
lock`. The Mamba stack imported during the build.

OCI labels present on the built image:

```
org.opencontainers.image.source   = https://github.com/samaronejr/offshore-dl
org.opencontainers.image.revision = e1abd6d1ad5c4b99e80775637ba372ab0e911f70
org.opencontainers.image.version  = rrv1-e1abd6d1
org.opencontainers.image.title    = offshore-dl
```

## Outcome — registry gate remains NON_PASS

Both pushes were refused by the registry:

```
error from registry: denied
```

Connectivity and client were isolated as healthy: an anonymous read of a public
GHCR image succeeds from this host, so the refusal is authorization, not
network. Neither `rrv1-e1abd6d1` nor `sha-e1abd6d1ad5c` exists remotely
afterwards, so nothing was published, retagged, or deleted, and `latest` was
never referenced.

No credential, token, Docker configuration, credential-helper record, or
authorization header was read, printed, logged, or committed at any point.

**Consequences, applied without reinterpretation:**

- no immutable registry manifest digest exists;
- no `linux/amd64` platform digest or image config digest exists;
- the digest-pull revalidation could not be performed;
- there is still no campaign container identity, because a local tag is not one.

## Dataset regeneration — deliberately not performed

Regeneration is legal only once the immutable registry digest and the
digest-pull validation pass, because each dataset's provenance must bind the
container identity that produced it. That identity does not exist, so no
preprocessing was run.

Verified unchanged afterwards: the four prior dataset roots remain exactly four,
all mode `555`; no new root was created; no prior root or provenance manifest
was overwritten; `data/raw`, `data/processed` and every historical result root
were untouched.

## SIF, SLURM and governance — unchanged

`apptainer`, `singularity`, `sbatch`, `squeue`, `sacct`, `sinfo` and `scontrol`
are all absent, with zero SLURM environment variables and no cluster
configuration. `sif_sha256` stays `null`, `slurm_job_id` stays `null`, and no
local process was substituted. Issue #13 remains NON_PASS.

Governance is unchanged: the repository still has a single collaborator who is
also the pull-request author, and required approvals remain `0`. No collaborator
was invited or added. Issue #17 remains open and NON_PASS.

Plan-only M4 manifests remain cancelled; none exist.

## Revised gate rows

| # | Gate | Status | Reason |
|---|---|---|---|
| 12 | Registry digest | **NON_PASS** | push refused with `denied`; no digest exists |
| 13 | OCI source-revision label | PASS (local only) | correct labels on an unpublished image |
| 14 | Canonical SIF SHA256 | **NON_PASS** | no apptainer or singularity |
| 15 | Real SLURM job and receipt | **NON_PASS** | no scheduler client; nothing substituted |
| 21–24 | Four dataset fingerprints | NOT_APPLICABLE | blocked by gate 12; not attempted |
| 25 | Dataset roots read-only | NOT_APPLICABLE | no new roots produced |
| 29–30 | M4 cells and negative probes | NOT_APPLICABLE | cancelled while technical gates fail |
| 8 | Independent reviewer governance | **NON_PASS** | no eligible reviewer |

All other rows recorded earlier in this report are unchanged and still bound to
`e1abd6d1` evidence.

---

# Addendum 2 — second registry publication attempt

Status unchanged: **`M4_HOLD`**. The registry gate was retried after the owner
reported authenticating Docker to `ghcr.io` with a classic personal access token
carrying `write:packages`. The attempt was refused again. No gate was
reclassified after observing the result.

## Identity verified before pushing

The existing local merge-SHA image was verified rather than rebuilt, because it
matched every required identity:

| Field | Value | Result |
|---|---|---|
| Local image ID | `sha256:7854e5ee62240174f695ebee67aa47d4ac37bbe5880a63edaf7314c49dff6e0b` | matches expected prefix |
| Image size | 6,698,179,561 bytes | unchanged |
| `org.opencontainers.image.source` | `https://github.com/samaronejr/offshore-dl` | OK |
| `org.opencontainers.image.revision` | `e1abd6d1ad5c4b99e80775637ba372ab0e911f70` | OK |
| `org.opencontainers.image.version` | `rrv1-e1abd6d1` | OK |
| `org.opencontainers.image.title` | `offshore-dl` | OK |

Re-running the verifier inside that image reported `python: 3.11.14 (expected
3.11.14)`, `locked entries: 156`, `realized entries: 159`, and `environment
matches the committed GPU lock`.

Source and worktree identity were confirmed first: `origin/main` at
`e1abd6d1…`, tree `9c6ab030…`, the detached execution worktree clean at the same
commit and tree, and the protected worktree at `fkmad-improvement` /
`d2c91de3…` / 1114.

## Outcome

Both authorized tags were refused:

```
error from registry: denied
```

Per the standing instruction the attempt stopped there. No credential file,
credential-helper record, token, authorization header, or Docker configuration
was inspected, and no further permission probing was performed.

Whether an interactive `docker login` previously returned success cannot be
asserted from inside this task: that login was performed externally, and
confirming it would require reading credential state, which is prohibited. The
only observable fact is the registry's response to the push.

Verified after the attempt: `rrv1-e1abd6d1`, `sha-e1abd6d1ad5c` and `latest` are
all **absent** remotely. Nothing was published, retagged, or deleted, and
`latest` was never referenced.

## Consequences, applied unchanged

- no immutable manifest digest, platform digest, or config digest exists;
- the digest-addressed pull and its GPU probe receipt cannot be produced;
- there is still no campaign container identity;
- dataset regeneration remains blocked, because each dataset's provenance must
  bind the container identity that produced it.

Re-verified afterwards: exactly four prior dataset roots, all mode `555`, with
no new root, no overwrite of any root or provenance manifest, and no write to
`data/raw`, `data/processed`, or any historical result root. No M4 manifest
exists.

## Unresolved external gates

`apptainer`, `singularity`, `sbatch`, `squeue`, `sacct`, `sinfo` and `scontrol`
remain absent, so `sif_sha256` and `slurm_job_id` stay `null` and issue #13
stays NON_PASS. Nothing was installed, simulated, or substituted.

Governance is unchanged: a single collaborator who is also the pull-request
author, required approvals `0`, issue #17 open and NON_PASS.

Plan-only M4 manifests remain cancelled.
