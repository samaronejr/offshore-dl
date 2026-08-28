# Forecasting screening SLURM plan

Planning artifact only; no jobs are submitted by this file.

- Source commit: `41029fcc1d1413fa09608660c46a7541de2b84b8`
- Repository tree: `55de6ad59ad59b626e27a0f0a23fa43b7cecb543`
- Mandatory local cells: 40
- Santos Dumont confirmation cells: 8
- Optional Santos Dumont TCN cells: 20
- Per cell: 1 GPU, 8 CPUs, 40 GiB RAM, 04:00:00
- Checkpoints: none (ExperimentRunner does not pass checkpoint_dir; Trainer.save_checkpoint unreached)
- Array mapping: CSV row order, zero-based task index = data-row index.
