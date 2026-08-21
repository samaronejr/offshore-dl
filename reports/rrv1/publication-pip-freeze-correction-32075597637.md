# Publication pip-freeze evidence correction

**Gate:** `publication-pip-freeze-evidence-correction`
**Status:** `corrected_pass`
**Classification:** `PUBLICATION_HASH_UNREPRODUCIBLE`

## Proven facts

The immutable digest-addressed OCI image and the immutable SIF were measured
independently with the authoritative algorithm
`pip-freeze-all-sorted-nonempty-no-terminal-newline-v1`, command
`/opt/venv/bin/python -s -m pip freeze --all`.

| | OCI `sha256:53162c78…0677` | SIF `sha256:58725317…1d42b` |
|---|---|---|
| raw stdout sha256 | `sha256:85cb869a…2de9` | `sha256:85cb869a…2de9` |
| normalized sha256 | `sha256:f0613068…c9d5` | `sha256:f0613068…c9d5` |
| non-empty entries | 161 | 161 |

The raw byte streams are identical. `oci_only_lines` and `sif_only_lines` are
both empty and there are zero semantic package differences, so **no OCI-to-SIF
drift exists**. The image and the SIF describe the same Python environment.

The value recorded by the publication workflow,
`sha256:d58ddbae…1668d`, is **not reproducible** from the immutable image under
any combination of `--all` and terminal-newline handling:

| variant | digest |
|---|---|
| `--all`, no terminal newline (authoritative) | `sha256:f0613068…c9d5` |
| `--all`, terminal newline | `sha256:323cb7d7…05a2` |
| no `--all`, no terminal newline | `sha256:ef2cc36a…b3ce` |
| no `--all`, terminal newline | `sha256:cffcb1c0…41b2` |

## What is not known

The retained artifact `rrv1-image-publication-32075597637-1` contains only
`rrv1-image-publication.json` and `build.log`. **It does not retain the raw or
normalized pip-freeze listing**, so the exact mechanism that produced
`d58ddbae…` cannot be reconstructed from the evidence that exists. No root
cause is asserted here. `exact_original_hash_failure_mechanism_known=false`.

The original artifact remains immutable and is not modified. The earlier
config-digest correction receipt is not modified. No registry mutation, no SIF
mutation and no publisher rerun were performed.

## Corrected value and contract consequence

The corrected environment identity is `sha256:f0613068…c9d5`, derived
independently from both immutable sources.

```json
{
  "container_digest": "sha256:53162c78059c35b0529bdd7a7d6b4960f05dcb1fc78f567c2e757cb13f5d0677",
  "pip_freeze_sha256": "sha256:f0613068a56e7d6a408d2ce7c67ba39cf3926e177c428a0c61443537e621c9d5",
  "sif_sha256": "sha256:58725317720bdc94b9debadfcc3abddd81d1e231b9237ba87a2b38b693a1d42b"
}
```

Corrected `environment_contract_sha256` = `sha256:157525bb…5f07`.
Corrected proposal `execution_contract_sha256` (runtime-binary fields still
null) = `sha256:ed267e1b…ce98`.

Activation is unchanged and still blocked: `container_runtime_binary_path` and
`container_runtime_binary_sha256` remain null,
`activation_blocked_by_unmeasured_fields=true`,
`all_execution_contract_fields_measured=false`, `effective=false`,
`m4_authorized=false`, `promotion_allowed=false`. Task F has not resumed;
public schema-v3 start and finish invocations remain 0/0.
