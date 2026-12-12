# Configuration

Start with [base.yaml](base.yaml), then supply one data contract and one model definition. Later layers override earlier ones. The [Python loader](../src/offshore_dl/utils/config.py) accepts a final dotlist; the CLI accepts only its declared flags.

```python
from offshore_dl.utils.config import load_merged_config

cfg = load_merged_config(
    "configs/base.yaml",
    "configs/data/ganymede.yaml",
    "configs/models/lstm.yaml",
    overrides=["training.batch_size=128"],
)
```

| Layer | Where to look |
| --- | --- |
| Standard 3W | [720-step classification](data/3w.yaml). Keep grouped splits and the held-out population fixed. |
| 3W follow-ups | [360](data/3w_window_360.yaml), [1440](data/3w_window_1440.yaml), [physics](data/3w_physics.yaml) and [wavelet](data/3w_wavelet.yaml). Historical multiscale results do not supply a maintained multiscale YAML. |
| Forecasting | [Ganymede](data/ganymede.yaml), [Volve](data/volve.yaml), [SPE Berg](data/spe_berg.yaml), [Inner Mongolia](data/inner_mongolia.yaml). Check units, horizons, masks and eligible wells. |
| Anomaly detection | [CDF](data/cdf.yaml). Preserve the temporal gap and residual definition. |
| Models and ensembles | [Model parameters and search spaces](models/) · [3W stacking](ensembles/3w_stacking.yaml). A search space is not a fixed, validated model. |
| Trust | [Identity roots](trust/). Do not substitute local credentials or change pins to make admission succeed. |

[Input layout](../data/README.md) · [Launchers](../scripts/README.md) · [Campaign protocols](../docs/CAMPAIGNS_AND_PROVENANCE.md)
