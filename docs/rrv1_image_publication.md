# rrv1 campaign image publication

`promotion_allowed=false`. Publishing an image validates no benchmark result and
authorizes no campaign phase.

## Two different identities

The commit that *publishes* the image and the commit whose tree *becomes* the
image are deliberately different, and conflating them would corrupt provenance.

| Identity | Value | Meaning |
|---|---|---|
| Campaign source commit | `e1abd6d1ad5c4b99e80775637ba372ab0e911f70` | the reviewed tree that is built and shipped |
| Campaign source tree | `9c6ab030b1a6010def471701e387fbad6b1f2bef` | the exact content of that image |
| Publishing workflow commit | whatever commit carries `.github/workflows/publish-rrv1-image.yml` | only the mechanism that performs the push |

The publisher and the source are **two separate checkouts**, because the helper
that records evidence is introduced by the publisher pull request and does **not
exist at `e1abd6d1`**. Checking the source into the workspace root and then
calling that helper from it could never work.

| Path | Ref | Purpose |
|---|---|---|
| `publisher/` | `${{ github.sha }}` | the workflow and `scripts/ci/record_image_publication.py` |
| `source/` | `e1abd6d1…` | the tree that is built and published |

Both are verified separately: the publisher HEAD must equal `GITHUB_SHA` and be
clean; the source HEAD and tree must equal the campaign values and be clean. The
helper is executed only from `$PUBLISHER_ROOT`, the image is built only with
`-f "$SOURCE_ROOT/docker/Dockerfile" "$SOURCE_ROOT"`, and the helper is told to
read lock files from `--repository-root "$SOURCE_ROOT"`. The helper is never
copied into the published tree.

**The campaign container identity is the immutable registry digest, never a
tag.** `rrv1-e1abd6d1` and `sha-e1abd6d1ad5c` are conveniences that must both
resolve to that one digest; the workflow fails if they diverge. `latest` is
prohibited and is never referenced.

Changing the publisher later does not change the campaign source. Republishing
the same tree should reach the same content; if a future publisher produces a
different digest for the same source commit, that is a finding to investigate,
not a new campaign identity to adopt.

## Why the credential is repository-scoped

Publication uses the automatically provisioned `GITHUB_TOKEN` with
`packages: write`, not a personal access token. The token is repository-scoped,
expires with the run, and is passed to `docker login` through stdin so it never
appears in a process argument or a log line. No PAT secret is defined, and the
structural tests fail if any secret other than `GITHUB_TOKEN` is referenced.

## Runner threat model — read this before registering anything

**`workflow_dispatch` protects this workflow. It does not protect the runner.**

Runner labels are *routing*, not authorization. Any workflow in this repository
can request `self-hosted`, `linux`, `x64`, `rrv1-gpu`, including a workflow file
altered inside a pull request. A persistent self-hosted runner attached to a
public repository is therefore reachable by code that has not been reviewed,
regardless of how this workflow is triggered. Nothing in this file changes that.

The only supported operating model is an ephemeral runner that exists for one
dispatched job:

- register the runner **only after this pull request has merged**;
- register it **immediately before** the owner dispatches the workflow;
- run it with the runner's `--ephemeral` mode so it accepts exactly one job;
- give it a dedicated OS user, VM, or comparably isolated execution environment;
- give it **no access to `/home/samarone/Documents/final_msc_prh`**;
- give it **no** personal GitHub, SSH, cloud, or unrelated-repository
  credentials;
- remove or destroy it automatically once the single job finishes;
- never leave it online while pull-request workflows can queue jobs.

If the runner is left registered, a pull request can schedule work on it. Treat
that as the primary risk of this feature.

### Defense in depth inside the workflow

These reduce the blast radius; they are **not** runner isolation and must not be
described as such:

```yaml
if: >-
  github.event_name == 'workflow_dispatch' &&
  github.repository == 'samaronejr/offshore-dl' &&
  github.ref == 'refs/heads/main' &&
  github.actor == github.repository_owner
environment: rrv1-image-publication
```

The job is additionally bound to the `rrv1-image-publication` environment. **The
owner must configure that environment to permit only the `main` branch**, and may
add a required reviewer. Environment protection is another layer, not a
substitute for the ephemeral runner above.

`tests/test_publish_rrv1_image_workflow.py` asserts that **no other workflow in
this repository requests `self-hosted` or `rrv1-gpu`**, so a second workflow
cannot quietly acquire the same runner.

### Credential isolation

Docker authentication is confined to `DOCKER_CONFIG` under `runner.temp`,
created with mode `0700` before login. An `if: always()` cleanup logs out of
`ghcr.io` and removes that directory. Its contents are never read or printed,
and no persistent per-user Docker configuration is written.

## Evidence produced

Evidence is created **before** any mutating registry operation and rewritten at
each stage, so a run that dies during authentication, build or push still leaves
a readable artifact naming the stage it reached. Both the JSON and `build.log`
are uploaded with `if: always()`, so the recorded log hash can be reopened
against the actual bytes.

## Context scope: runner.* is illegal in workflow and job env

The `runner` context is unavailable in workflow-level `env` and in
`jobs.<id>.env`. Using it there does not degrade gracefully. GitHub rejects the
**entire workflow file** and creates a run record with **zero jobs**, so the
workflow can never be dispatched. `.github/workflows/hosted-cpu-baseline.yml`
already records this exact failure and uses `${{ github.workspace }}` instead.

The publisher reintroduced it by declaring three paths at `jobs.publish.env`.
Four push-event records were produced as a result, at `2e059b1`, `9a78e30`,
`87acd82` and `d85f1dd`. All four are zero-job startup-validation failures. None
was a publication: no runner was allocated, no login, build or push step ran,
and no registry mutation occurred.

`DOCKER_CONFIG`, `EVIDENCE_JSON` and `BUILD_LOG` are therefore declared in the
`env:` block of each step that needs them, where the runner context is legal.
They are deliberately **not** published through `GITHUB_ENV`: the finalizer and
the cleanup run under `if: always()` and must still have their paths when an
earlier step failed or was skipped, which a `GITHUB_ENV` write from a skipped
step would not provide.

`DOCKER_CONFIG` stays under `runner.temp` and is never moved into
`github.workspace`, so credentials remain outside both the publisher and source
checkouts. A repository-wide guard parses every `*.yml` and `*.yaml` workflow and
rejects any `${{ runner.` expression in workflow-level or job-level `env`, while
leaving step-level `env`, `with` and `run` untouched.

## Every stage outcome is required

`if: always()` means the finalizer runs during cancellation, when step outcomes
are missing and the push never happened. If an absent or non-success outcome
were treated as permission to continue, tags left in the registry by an earlier
publication would certify a publication that this run did not perform.

The only route to `pass` is therefore exact:

```
source_outcome == success
login_outcome  == success
build_outcome  == success
push_outcome   == success
primary_push_exit == 0
sha_tag_push_exit == 0
```

Anything else is terminal before remote validation is allowed to influence the
verdict: a non-success or missing source is `validation_failed`, login is
`authentication_failed`, build is `build_failed`, and a push that was skipped,
cancelled, missing, or failed before complete capture is `push_failed`. A
captured nonzero push is `partial_publication` only when exactly one remote tag
exists, and `push_failed` when zero or two do.

Remote tags are still inspected and recorded after a failure, cancellation or
skipped step, because their presence is useful evidence. They are supplemental
only and can never override the root cause. An exhaustive test sweeps all 625
stage-outcome combinations and asserts that exactly one reaches `pass`.

## The runner's shell contract

GitHub executes a step declared `shell: bash` as:

```
bash --noprofile --norc -eo pipefail {0}
```

`errexit` therefore comes from the runner. Omitting the literal text `set -e`
from a step body does **not** disable it, so a step that needs to observe a
failing command must say `set +e` explicitly.

Two steps depend on this. The push step disables errexit around the two
`docker push` commands so that a failing first push cannot terminate the step
before the second push runs and before either exit code reaches
`GITHUB_OUTPUT`; errexit is restored before the outputs are written. The
finalize step disables errexit around the helper, which returns nonzero for
every status except `pass`, so that `status=$?` and the step summary still run;
the step then exits with the helper's real code. A failing summary cannot
preempt that verdict, and `pipefail` and `nounset` stay enabled throughout.

Because a text search for `set -e` proves nothing here, this contract is tested
by executing the extracted step bodies under the real wrapper with a temporary
fake `docker` and a temporary `GITHUB_OUTPUT`.

If the push step fails before both exit codes are captured, the evidence records
`push_failed` with `push step failed before complete exit-code capture`. Two
absent remote tags in that situation mean the push never completed and must not
be softened into `partial_publication`.

`status` moves through a fixed vocabulary: `not_started`,
`authentication_failed`, `build_failed`, `push_failed`, `partial_publication`,
`digest_divergence`, `remote_inspection_failed`, `validation_failed`, `pass`.

**Status is decided by root cause, not by the last thing that ran.** Real step
outcomes are passed to the finalizer, and precedence is: source identity failure
→ `validation_failed`; authentication failure → `authentication_failed`; build
failure → `build_failed`; a push that actually ran and failed → `push_failed` or
`partial_publication`; otherwise the remote checks decide. A step that was
skipped keeps a null push exit and can never be reported as a push failure.
Remote tags are still inspected after an earlier failure, but only as
supplemental evidence that must not overwrite the root cause.

Evidence writes are atomic (temporary sibling, flush, `fsync`, `os.replace`), and
`mark`/`finalize` **fail closed**: a missing or corrupt evidence file produces a
`validation_failed` document naming the corruption rather than a fresh
optimistic one. Subprocess timeouts and a missing executable are converted into
result objects, so a JSON artifact is always produced instead of a traceback. A partial publication is never automatically deleted or
retagged; it is left for a human to inspect. The job fails unless `status` is
`pass`.

Validation is remote-first. Every digest must match
`sha256:<64 lowercase hex>`; the image is pulled by
`${REGISTRY_REPO}@${MANIFEST_DIGEST}`; and the OCI labels, `linux/amd64`
platform, config digest and the merged environment verifier are all read from
that **digest-addressed** image. `manifest_digest` is only used as the platform
digest once the pulled object is confirmed to be a single-platform `linux/amd64`
manifest. Local image ID and size are retained as supplemental fields only and
are never presented as the remote identity.

Image layers, Docker configuration, credentials, SIF binaries, datasets,
checkpoints and authorization output are never uploaded.

## What this does not do

Publishing does not clear the canonical SIF gate, the real SLURM receipt gate,
the regenerated-dataset gate, or the independent human-governance gate. M4
remains `M4_HOLD` until those are satisfied by their own evidence.
