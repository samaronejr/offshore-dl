# Santos Dumont inventory

Source: `recorded_fixture_not_sd_measurement`. Operational fixture only; no performance claim.

| Field | Status | Value |
| --- | --- | --- |
| `login_host` | `measured` | `login.sd.example` |
| `scheduler_version` | `measured` | `slurm 24.05.2` |
| `gpu_partitions` | `measured` | `gpu-a100 a100:4 2-00:00:00 8 mix` |
| `gpu_node_types` | `measured` | `gpu-a100-[01-08]` |
| `gpu_model` | `measured` | `NVIDIA A100-SXM4-40GB` |
| `gpus_per_node` | `measured` | `4` |
| `vram` | `measured` | `40960 MiB` |
| `host_ram` | `measured` | `515000 MiB` |
| `cpus` | `measured` | `128` |
| `wall_time_limits` | `measured` | `gpu-a100=2-00:00:00` |
| `queue_state` | `measured` | `RUNNING=7 PENDING=3` |
| `expected_delay` | `measured` | `2026-08-28T09:15:00Z` |
| `account_project_allocation` | `measured` | `forecasting project-x gpu-a100` |
| `container_runtime_version` | `measured` | `apptainer version 1.3.5` |
| `cuda` | `measured` | `12.4` |
| `nvidia_driver` | `measured` | `550.54.15` |
| `scratch_fs` | `measured` | `/scratch 8.0T 2.5T 5.5T` |
| `persistent_project_fs` | `measured` | `/project/x 20T 11T 9T` |
| `local_nvme` | `measured` | `/local 1.8T 0.2T 1.6T` |
| `shared_data_visibility` | `measured` | `/project/x/data/processed readable` |
| `outbound_connectivity` | `measured` | `HTTPS proxy configured` |
| `transfer_speed` | `measured` | `104857600 bytes in 1.25 s (80.00 MiB/s)` |
| `max_job_array_size` | `measured` | `MaxArraySize = 1001` |
| `max_concurrent_jobs` | `measured` | `MaxSubmitJobs=200 MaxJobs=100` |

## Governed environment parity

Verdict: `match`.
