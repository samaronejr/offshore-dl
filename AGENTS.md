# Working on offshore-dl

Use [docs/PROJECT_MAP.md](docs/PROJECT_MAP.md) to choose the classification,
forecasting, or retained CDF workflow. Shared implementations stay in the
existing data, models, training, evaluation, campaigns, analysis, and utils
modules. Keep supported scripts and import paths compatible.

For consolidation work, read [docs/consolidation-record.md](docs/consolidation-record.md)
before editing. It records approved scope, source identities, verification,
pending scientific decisions, and preservation dependencies.

- Work in the authorized integration checkout. Preserve the older local main,
  the protected primary checkout, other worktree contents/indexes, and active
  processes. Read port sources from immutable Git commits.
- Keep original producing commits, evidence bytes, manifests, configuration
  pins, environment locks, and validity labels. Record integration mappings
  separately. Verify historical evidence against its original source; exercise
  maintained behavior against the current checkout.
- Keep Stage 1 and Stage 2, fixed-config and HPO, feature/window variants,
  preprocessing profiles, target scales, and evaluation populations distinct.
  Scientific-policy alternatives require their own explicit decision.
- Use the existing pinned environment unchanged. Verify parent and subprocess
  interpreters and import roots. Tests must be bounded, synthetic, CPU-only,
  offline, and write temporary outputs outside evidence.
- Inspect launchers and fixtures before execution. Job launches, real training,
  downloads, dataset regeneration, cloud operations, and DVC reproduction are
  separate actions requiring authorization.
- Stage exact paths and commit one verified capability at a time. Commit
  messages follow the user-specified Lore decision trailers. Keep inherited
  failures separate; fix introduced regressions before dependent ports.
- Remote writes, history rewrites, dependency changes, evidence relocation,
  branch/worktree removal, pruning, and garbage collection are outside the
  local consolidation approval. Retirement remains a path/ref-specific proposal.
