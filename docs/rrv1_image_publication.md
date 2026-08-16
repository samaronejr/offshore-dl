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

`.github/workflows/publish-rrv1-image.yml` therefore checks out the campaign
commit explicitly rather than the ref it happens to be running from. It refuses
to continue unless `git rev-parse HEAD` and `git rev-parse HEAD^{tree}` equal the
values above and the working tree is clean.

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

## Why the trigger surface is one event

The job runs on a dedicated self-hosted GPU runner in a **public** repository. A
self-hosted runner executes whatever the workflow tells it to, on hardware that
persists between jobs, so any trigger reachable by an outside contributor would
hand that hardware to untrusted code.

`workflow_dispatch` is therefore the only trigger, and only accounts with write
access can fire it. `pull_request`, `pull_request_target`, `issue_comment`,
`workflow_call` and `repository_dispatch` are each asserted absent by
`tests/test_publish_rrv1_image_workflow.py`. Adding any of them to this file
should be treated as a security regression rather than a convenience.

Every action is pinned to a full commit SHA, and the workflow uses only
`actions/checkout` and `actions/upload-artifact` — both already pinned elsewhere
in this repository — so the Docker steps introduce no additional third-party
action into the supply chain.

## Evidence produced

A compact JSON artifact records the manifest digest, the `linux/amd64` platform
digest, the image config digest, the campaign source commit and tree, the
publishing workflow commit, the OCI labels, the GPU and CPU lock digests, the
normalized pip-freeze digest, and the build-log digest. Image layers, SIF
binaries, datasets, checkpoints and credentials are never uploaded.

## What this does not do

Publishing does not clear the canonical SIF gate, the real SLURM receipt gate,
the regenerated-dataset gate, or the independent human-governance gate. M4
remains `M4_HOLD` until those are satisfied by their own evidence.
