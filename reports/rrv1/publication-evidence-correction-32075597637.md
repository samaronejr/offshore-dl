# rrv1 publication evidence correction — run 32075597637

**Status: `corrected_pass`.** This is a read-only correction of one evidence field.
It is **not** a new publication.

## What was and was not wrong

The image publication **succeeded**. Tag and index identity were **correct**:
both `rrv1-e1abd6d1` and `sha-e1abd6d1ad5c` resolve to the same immutable index
digest, `latest` is absent, and the registry holds exactly those two tags.

One field was wrong. The original schema-version-1 artifact recorded:

```
image_config_digest = sha256:53162c78059c35b0529bdd7a7d6b4960f05dcb1fc78f567c2e757cb13f5d0677
```

That value is the **top-level index digest**, not an image config digest. The
correct value, read from the registry and independently confirmed by the build
log's `exporting config` line, is:

```
image_config_digest = sha256:ec3c7df8c74e739d3b0cfa2301f2958e8cb392d9dc0c59db1d6851252ee27e52
```

## Root cause

The schema-1 helper computed:

```python
config_digest = (manifest.get("config") or {}).get("digest") or image.get("Id")
```

The top-level object of a BuildKit push is an **OCI index**
(`application/vnd.oci.image.index.v1+json`). An index contains `manifests` and
has **no `config` descriptor** — the config belongs to the selected platform
manifest. So the first term was always `None`, and the expression fell back to
`docker image inspect .Id`, which for a buildx push equals the index digest.
The field was therefore populated by a fallback rather than by the object it
names.

## Actual object hierarchy

| level | digest | media type |
|---|---|---|
| top-level index | `sha256:53162c78059c35b0529bdd7a7d6b4960f05dcb1fc78f567c2e757cb13f5d0677` | `application/vnd.oci.image.index.v1+json` |
| linux/amd64 platform manifest | `sha256:8f850bf6db995b2d5cfbe4ffa6f1df30df656d6b4d275c4db4040a6ef33c2d99` | `application/vnd.oci.image.manifest.v1+json` |
| **image config** | `sha256:ec3c7df8c74e739d3b0cfa2301f2958e8cb392d9dc0c59db1d6851252ee27e52` | `application/vnd.oci.image.config.v1+json` |
| attestation manifest (`unknown/unknown`) | `sha256:9fbc2611c4f0d70c62e2717a7f9ada58872310eca28775772156a2d12b0b3c2b` | `application/vnd.oci.image.manifest.v1+json` |

The platform manifest carries 29 layers and its own config descriptor.

## Original artifact remains immutable

The original artifact was downloaded and hash-verified, **not modified**:

| object | sha256 |
|---|---|
| ZIP | `2b12cf4e28ca7a6b0410ed28c013d6fb4e719b8cddc96925b62d525b16b37718` |
| `rrv1-image-publication.json` | `ef998f48bc4978befcc25f1acd1de046cb7999066d543fbe64b6460187fb9d90` |
| `build.log` | `768ec0a4a77f8c566feb6daa741e49739da5c5fb80240ca9c3e075ad9d4178ad` |

All three matched their recorded values. The schema-1 artifact is **not**
retroactively edited, and the erroneous field is **not** claimed to have been
correct.

## Correction, not republication

- no publisher rerun; no `workflow_dispatch` was created
- no runner registered; no registration token requested
- **no registry mutation**: no push, retag, delete, or visibility change
- `latest` was not created and remains absent
- the correction was derived only from immutable public registry objects, the
  original workflow metadata, the original artifact, and the pinned repository
  source

## Schema revision

`schema_version` is now **2**. Version 1 may have derived `image_config_digest`
from a local image ID fallback; version 2 requires `config.digest` read from the
raw, digest-addressed **selected image manifest**, with no fallback of any kind.
`local_image_id` remains a separate supplemental field and is never reinterpreted
as the config digest. All other publication identities keep their existing
meanings.

## Scope

This corrects an **evidence field only**. It validates **no benchmark
performance** and promotes **no scientific claim**. The canonical SIF, real SLURM
receipt, dataset regeneration, and independent human governance all remain
outstanding.

**M4 remains `M4_HOLD`. `promotion_allowed=false`.**
