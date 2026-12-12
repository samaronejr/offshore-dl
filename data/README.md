# Local data

Only this placement guide belongs in Git. Supply legally obtained inputs separately. Use the filenames and column definitions in [dataset YAML](../configs/data/), with paths relative to the repository root.

| Benchmark | Under `data/raw/` | Under `data/processed/` |
| --- | --- | --- |
| 3W | `3w/` including `folds/folds_clf_02.csv` | `3w/` by class |
| Ganymede | `NSTA_datasets/cleaned/DC_COP_SNS Field GANYMEDE.csv` | `ganymede/` |
| CDF | `CogniteDataFusion/23-KA-9101_2019-09-01_2020-03-01_1h.csv` | `cdf/` |
| Volve | `volve/` | `volve/` |
| SPE Berg | `spe_berg/` | `spe_berg/` |
| Inner Mongolia | `inner_mongolia/` | `inner_mongolia/` |

A source well count is not an evaluation population. For example, [Inner Mongolia](../configs/data/inner_mongolia.yaml) excludes `56-14X`; sparse long-horizon scenarios have [separate exclusions](../reports/dissertation_sparse_exclusions_2026-05.csv). Do not create empty files for missing wells.

Keep raw files unchanged. Match processed assets to their producing code, configuration and manifest before comparing results. A copy with matching file hashes is not a reconstructed historical preprocessing run. See [reproducibility](../docs/REPRODUCIBILITY.md).
