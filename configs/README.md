# Configuration

Configurations layer in order: [base.yaml](base.yaml), one dataset file under `configs/data/`, and one model file under `configs/models/`, with later layers overriding earlier ones. The Python loader ([config.py](../src/offshore_dl/utils/config.py)) also accepts a final dotlist override list, while the CLI exposes only its declared flags.

```python
from offshore_dl.utils.config import load_merged_config

cfg = load_merged_config(
    "configs/base.yaml",
    "configs/data/ganymede.yaml",
    "configs/models/lstm.yaml",
    overrides=["training.batch_size=128"],
)
```

| Layer | Files and notes |
| --- | --- |
| Standard 3W | [3w.yaml](data/3w.yaml) (720-step classification with file-grouped splits). |
| 3W Stage 2 variants | [3w_window_360.yaml](data/3w_window_360.yaml), [3w_window_1440.yaml](data/3w_window_1440.yaml), [3w_physics.yaml](data/3w_physics.yaml) (process features), and [3w_wavelet.yaml](data/3w_wavelet.yaml). Historical multiscale runs have no maintained YAML here. |
| Forecasting (dissertation) | [ganymede.yaml](data/ganymede.yaml) and [volve.yaml](data/volve.yaml). Check units, horizons, masks, and well lists (note Volve stores `BORE_OIL_VOL` on log scale `ln(y + 1e-8)`). |
| Forecasting (retained fields) | [spe_berg.yaml](data/spe_berg.yaml) and [inner_mongolia.yaml](data/inner_mongolia.yaml) (retained in codebase outside the final dissertation chapters). |
| CDF (abandoned) | [cdf.yaml](data/cdf.yaml) — legacy config from the abandoned CDF anomaly-detection track, retained for reference only. |
| Models and ensembles | [configs/models/](models/) (default hyperparameters and HPO search spaces) and [3w_stacking.yaml](ensembles/3w_stacking.yaml). |
| Trust roots | [configs/trust/](trust/) — pinned identity roots used by admission checks; leave unmodified. |

Related guides: [data/README.md](../data/README.md) · [scripts/README.md](../scripts/README.md) · [docs/CAMPAIGNS_AND_PROVENANCE.md](../docs/CAMPAIGNS_AND_PROVENANCE.md)
