# RRV1 schema-v3 impact map and google-auth lock feasibility

**Status:** `SCHEMA_V3_PR_A_PASS` — analysis only. No implementation began.

| Field | Value |
|---|---|
| Analyzed main commit | `2ffbed8aaa91567dd45a70e108481946df860cc3` |
| Analyzed main tree | `157b2b1be38bb94385878a46d36d76d16ef7bf0e` |
| Post-merge Blocking CI | run `32221190757`, `completed/success` |
| Merged policy source | PR #26, commit `32e82ddf943da7e1149c4816269d25da91e58b4a` |
| Active manifest schema | `2` (`src/offshore_dl/campaigns/manifest.py:21`) |
| Active receipt schema | `2` (`scripts/ci/emit_receipt.py:35`) |
| `effective` | `false` |
| `m4_authorized` / `promotion_allowed` | `false` / `false` |

This report is the deliverable of PR A. It changes no source, no test, no
dependency and no lock file. It adds exactly two files under `reports/rrv1/`.

---

## 1. Headline findings

1. **`google-auth` is already locked at `2.56.3`, identically, in every lock
   that executes receipts.** Making it a direct dependency requires **no version
   change and no lock delta**. There is no critical-package drift because no
   dependency resolution is triggered at all.
2. **`google-auth==2.56.3` exposes exactly the verification API the contract
   needs** — `verify_token` with an explicit `audience` and a
   `clock_skew_in_seconds` allowance — without using the forbidden
   `fetch_id_token` helper.
3. **The repository has four independent manifest-schema namespaces and two
   independent receipt-schema namespaces.** Only one of each is the v3 target.
   A repository-wide rename would corrupt the others.
4. **No active campaign manifest or receipt producer was omitted** from the
   merged proposal in a way that forces a hold. One small surface
   (`src/offshore_dl/campaigns/__init__.py`) was unnamed and is assigned to PR B.
5. **PR D should be split into D1 and D2.** As specified it spans two
   independently reviewable concerns with different rollback boundaries.

---

## 2. Impact map — active campaign surfaces

| Path | Classification | v3 effect | Risk | Owner |
|---|---|---|---|---|
| `src/offshore_dl/campaigns/manifest.py` | producer, reader, validator | schema dispatch, `execution_contract` (21 fields) + hash, `gcp` venue, revision gating | high | B + D |
| `scripts/ci/emit_receipt.py` | producer, reader, validator | manifest-driven venue, measured identity, expected/observed environment, two-phase drift | high | C + D |
| `scripts/campaign_ctl.py` | controller, producer | `--manifest-schema-version`, `--execution-contract`, explicit v2→v3 | medium | E |
| `src/offshore_dl/campaigns/__init__.py` | reader (re-export) | new typed errors must be re-exported for API parity | low | B |
| `tests/test_campaign_manifest.py` (39 tests) | validator | must stay green unchanged; v3 cases added | medium | B |
| `tests/test_emit_receipt.py` (9 tests) | validator | must stay green unchanged; v3 cases added | medium | C/D |
| `docs/environment.md` (lines 112, 222) | documentation | documents venue inference; will contradict v3 unless updated | low | D |

### The venue defect this fixes

`scripts/ci/emit_receipt.py:448` infers venue as `"hpc"` if any SLURM variable is
present, else `"local"`. **A GCP run is therefore silently recorded as `local`**,
and line 377 additionally requires local receipts to carry null SLURM fields. This
is the concrete correctness defect that motivates a manifest-driven venue.

### Environment contract today

`_ENVIRONMENT_FIELDS` (`manifest.py:106-108`) is exactly
`{container_digest, sif_sha256, pip_freeze_sha256}`, and additional fields are
rejected. The 21-field execution contract cannot be expressed under schema 2.

---

## 3. Namespaces deliberately excluded

| Path | Symbol | Verdict |
|---|---|---|
| `scripts/ci/hosted_baseline_policy.py:475` | `receipt_schema_version: 1`, `gate="hosted-cpu-baseline"` | **Different namespace.** Imports neither `emit_receipt` nor `CampaignManifest`; zero `venue` references. Not a campaign receipt. |
| `src/offshore_dl/data/preprocessing_schema.py:33` | `PREPROCESSING_MANIFEST_SCHEMA_VERSION=1` | Different namespace |
| `src/offshore_dl/evaluation/prediction_artifacts.py:18` | `ENSEMBLE_MANIFEST_SCHEMA_VERSION=1` | Different namespace |
| `src/offshore_dl/evaluation/three_w_prediction_contract.py:11` | `ENSEMBLE_MANIFEST_SCHEMA_VERSION=2` | Different namespace; the `2` is a name collision only |
| `src/offshore_dl/data/forecasting_manifest_builder.py` | `run.contract.manifest_schema_version` | Different namespace |
| `src/offshore_dl/evaluation/three_w_campaign_registry.py` | ensemble `manifest_schema_version` | Different namespace |
| `reports/rrv1_canary_receipts/rrv1-canary-fc-20260814T053527Z.json` | `receipt_schema_version=1` | **Historical only.** Read only by prose; the active v2 validator already rejects schema 1 (`emit_receipt.py:272`) and `tests/test_emit_receipt.py:328` pins that rejection. v3 must not resurrect schema 1. |

---

## 4. Dependency and lock analysis

### Current state

| Property | Value |
|---|---|
| Declared directly in `pyproject.toml` | **no** |
| Present transitively | yes, via `databricks-sdk==0.128.0` ← `mlflow==3.15.1` |
| `requirements/cpu.lock.txt` | `google-auth==2.56.3` |
| `requirements/gpu.lock.txt` | `google-auth==2.56.3` |
| `requirements/gpu-runtime.lock.txt` | `google-auth==2.56.3` |
| `requirements/mamba-build.lock.txt` | absent (wheel-build lock; executes no receipts) |
| CPU and GPU agree | **yes** |
| Auth family locked | `cachetools==7.1.7`, `pyasn1==0.6.4`, `pyasn1_modules==0.4.2` |
| Locks record hashes | no |

**Risk being closed:** because `google-auth` is transitive-only today, it would
silently disappear if `mlflow` or `databricks-sdk` dropped it. A fail-closed
identity path must not depend on another package's transitive graph. This is
precisely why the direct declaration is required.

### Candidate change and lock delta

The only change PR C needs is adding `"google-auth>=2.56,<3"` to
`pyproject.toml`. The installed and locked version already satisfies that bound.

| Lock | before | after | delta |
|---|---|---|---|
| `requirements/cpu.lock.txt` | 2.56.3 | 2.56.3 | **none** |
| `requirements/gpu.lock.txt` | 2.56.3 | 2.56.3 | **none** |
| `requirements/gpu-runtime.lock.txt` | 2.56.3 | 2.56.3 | **none** |
| `requirements/mamba-build.lock.txt` | absent | absent | **none** |

**Critical-package drift verdict: `NO_CRITICAL_DRIFT`.** Checked `torch`,
`numpy`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `lightgbm`, `mlflow`,
`optuna`, `transformers`, `peft`, `aeon`, the foundation-model packages, and the
CUDA/NVIDIA families. Observed CPU-lock versions are unchanged
(`torch==2.5.1+cpu`, `numpy==2.3.5`, `pandas==2.3.3`, `pyarrow==25.0.1`,
`scipy==1.17.1`, `scikit-learn==1.8.0`, `lightgbm==4.7.0`, `mlflow==3.15.1`,
`optuna==4.9.0`, `transformers==5.15.0`, `peft==0.20.0`, `aeon==1.5.0`).

### Lock-generation route — an important qualification

The locks are **not** resolver output. `requirements/cpu.lock.txt` declares in
its own header that it is *"Derived by `PYTHONPATH=src .venv/bin/python -m pip
freeze`, excluding only the measured GPU/Mamba-only distributions named below"*,
and `requirements/gpu-runtime.lock.txt` is derived from `gpu.lock.txt` by
`python scripts/ci/derive_gpu_runtime_lock.py` (CI fails if stale).

Consequently a resolver-style scratch candidate resolution **cannot** be
produced, and fabricating one would misrepresent the repository's model. This is
**not a blocker here**, because the required version is already present in every
measured environment, so no lock regeneration is needed at all. Regenerating a
lock would mean re-measuring the real CPU and GPU environments, which is out of
scope for PR A and unnecessary for this change.

---

## 5. `google-auth` verification API feasibility — FEASIBLE

At the locked version `2.56.3`:

```
google.oauth2.id_token.verify_token(
    id_token, request, audience=None,
    certs_url='https://www.googleapis.com/oauth2/v1/certs',
    clock_skew_in_seconds=0)
```

| Requirement | Satisfied |
|---|---|
| Explicit audience | yes — `audience` parameter |
| Signature and expiry verification | yes — performed by the library |
| Documented clock-skew allowance | yes — `clock_skew_in_seconds` |
| Injectable certificate transport | yes — `google.auth.transport.requests.Request` |
| Extra crypto extra required | no |
| Acquisition separable from verification | yes |

**Issuer and instance claims remain repository responsibility** when using
`verify_token`: the issuer allow-list, `project_id`, `zone`, `instance_id`,
`instance_name`, and a re-assertion of audience equality must all be checked
explicitly by our code.

**`google.oauth2.id_token.fetch_id_token` exists at this version and must not be
used.** It can discover credentials from sources other than the GCE metadata
server, which would break the fail-closed guarantee.

The certificate transport must be dependency-injected so that tests never reach
Google endpoints.

---

## 6. Mock-only limit and the real-runtime gate (Task F)

PRs B–E can only be verified against injected or mocked metadata, token, GPU,
container-runtime and subprocess interfaces, because the authorization boundary
forbids contacting the metadata server, acquiring a real token, running
`nvidia-smi`/CUDA, and executing Apptainer/Singularity.

That is necessary and sufficient for implementation review, and **insufficient
for contract activation**. Two prior SIF probe failures — host `/tmp` shadowing,
then an in-image script at mode `0700` unreadable under setuid Singularity —
were both real-container semantics that reasoning did not predict and only
execution revealed.

**Task F** must therefore run once on a real VM, after B–E are reviewed and
before `effective=true`, dataset regeneration, or M4. It must prove strict
metadata token acquisition, real signature and claim verification, metadata
normalization, **runtime binary path and SHA256**, actual SIF SHA256, pip-freeze
measured through the actual Apptainer binary and SIF, actual GPU identity, and
start/finish identity stability — with no scientific workload. It is also what
resolves `container_runtime_binary_path` and `container_runtime_binary_sha256`,
which remain null and activation-blocking in the merged policy evidence.

---

## 7. Recommended PR sequence

| PR | Scope | After | Activation impact |
|---|---|---|---|
| **A** | this report | — | none |
| **B** | manifest v2/v3 dispatch, strict v3 contract validation, **v2 golden-byte fixtures** | A | none |
| **C** | audience function, strict metadata transport, token verification, identity/runtime probes, direct `google-auth` | A | none |
| **D1** | receipt v3 start/finish, expected/observed environment, two-phase drift | B, C | none |
| **D2** | `CampaignManifest`/worker integration for v3 receipts | D1 | none |
| **E** | `campaign_ctl` revision support | B | none |
| **F** | one real GCP/SIF integration validation | B–E | **prerequisite for `effective=true`** |

**Go/no-go:** A complete; B, C, E go; D1 after B and C; D2 after D1; **F blocked**
until B–E are reviewed and explicit VM authorization is granted — which no
implementation PR carries.

Every implementation PR must land `effective=false`, must not create a
production v3 manifest, and must not alter `SIF_SLURM_HOLD`, `M4_HOLD`,
`m4_authorized=false`, or `promotion_allowed=false`.

**Order-critical rule:** the v2 golden-byte fixtures in PR B must be written
*before* any dispatch refactor, so that v2 byte-stability is pinned by a test
that predates the change it protects against.
