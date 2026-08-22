# M4 build reproducibility hardening backlog

The following work is **non-blocking** build-reproducibility hardening. These
items do not gate this PR and do not alter the functional-smoke measurement or
claim contract.

1. **dependency hash-locking** — produce and verify hashes for every resolved
   dependency in the build lock so package retrieval is byte-pinned.
2. **apt snapshot** — pin operating-system package indexes and packages to a
   dated, immutable apt snapshot used by the image build.
3. **SBOM** — generate, retain, and verify a software bill of materials for the
   completed image and its packaged dependencies.

Completion of this backlog may strengthen later build reproduction evidence,
but it is explicitly not a prerequisite for merging this PR.
