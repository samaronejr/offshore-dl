# Local data

Only this placement guide is tracked in Git; raw and processed datasets stay gitignored locally. Supply each dataset under the paths expected by [configs/data/](../configs/data/), relative to the repository root.

| Dataset | Under `data/raw/` | Under `data/processed/` | Status |
| --- | --- | --- | --- |
| 3W v2.0.0 | `3w/` (including `folds/folds_clf_02.csv`) | `3w/` (grouped by class) | Active (dissertation) |
| Ganymede | `NSTA_datasets/cleaned/DC_COP_SNS Field GANYMEDE.csv` | `ganymede/` | Active (dissertation) |
| Volve | `volve/` | `volve/` | Active (dissertation) |
| SPE Berg | `spe_berg/` | `spe_berg/` | Retained outside final dissertation |
| Inner Mongolia | `inner_mongolia/` | `inner_mongolia/` | Retained outside final dissertation |
| CDF | `CogniteDataFusion/23-KA-9101_2019-09-01_2020-03-01_1h.csv` | `cdf/` | Abandoned |

Evaluation well counts can differ from raw source well counts (for instance, [inner_mongolia.yaml](../configs/data/inner_mongolia.yaml) excludes `56-14X`, and sparse long-horizon exclusions are listed in [dissertation_sparse_exclusions_2026-05.csv](../reports/dissertation_sparse_exclusions_2026-05.csv)). Leave missing wells absent rather than inserting placeholder files.

Keep raw files unmodified and verify processed inputs against their producing commit, configuration, and manifest before comparing results. See [docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md).
