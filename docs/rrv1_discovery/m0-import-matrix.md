# M0 Import Matrix

Measured on `2026-08-13T22:15:47-03:00` in the clean campaign worktree at commit `c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86`.

This document records observed installation and import behavior. It does not infer availability from dependency declarations alone.

## 🧰 Environment bootstrap

| Step | Exact command | Outcome | Observed evidence |
|---:|---|---|---|
| 0 | `/home/samarone/.local/bin/python3.11 -m venv .venv` | OK | `.venv/bin/python --version` printed `Python 3.11.14`. |
| 1 | `.venv/bin/python -m pip install --upgrade pip setuptools wheel` | OK | `Successfully installed packaging-26.3 pip-26.2.1 setuptools-84.0.0 wheel-0.48.0`. |
| 2 | `.venv/bin/python -m pip install -e ".[dev,stats]"` | OK | Editable `offshore-dl==0.1.0` installed; blocking baseline succeeded with `torch==2.5.1`, `pytest==9.1.1`, and `statsmodels==0.14.6`. |
| 3 | `.venv/bin/python -m pip install -e ".[aeon]"` | OK | `aeon==1.5.0` installed. Its constraints resolved `numpy` from `2.4.6` to `2.3.5` and `scikit-learn` from `1.9.0` to `1.8.0`. |
| 4 | `.venv/bin/python -m pip install -e ".[fm]"` | OK | Installed `transformers==5.15.0`, `chronos-forecasting==2.3.1`, `timesfm==2.0.2`, and `tirex-ts==1.4.2`; no individual-member retry was needed. |
| 5 | `.venv/bin/python -m pip install -e ".[mamba]"` | FAILED (allowed) | `ERROR: Failed to build 'mamba-ssm' when getting requirements to build wheel`; root exception `ModuleNotFoundError: No module named 'torch'`. |

`.venv/` is ignored by the repository's existing `.gitignore` entry on line 27; `.gitignore` was not modified.

## 🧪 Import matrix

| Module | Import target probed | Result (OK / MISSING / ERROR) | Installed version | Model family it gates |
|---|---|---|---|---|
| `torch` | `import torch`; `torch.cuda.is_available()`; `torch.version.cuda` | OK (`True`; `12.4`) | `2.5.1` (`2.5.1+cu124` at runtime) | Core trained deep models; CUDA execution |
| `transformers` | `import transformers` | OK | `5.15.0` | Hugging Face model infrastructure |
| `transformers.PatchTSTForClassification` | `from transformers import PatchTSTForClassification` | OK | `5.15.0` | PatchTST classification |
| `sklearn` | `import sklearn` | OK | `1.8.0` | Random Forest, metrics, preprocessing, TiRex embedding classifier |
| `lightgbm` | `import lightgbm` | OK | `4.7.0` | Gradient-boosted tree family |
| `optuna` | `import optuna` | OK | `4.9.0` | HPO campaigns across model families |
| `mlflow` | `import mlflow` | OK | `3.15.1` | Experiment tracking |
| `omegaconf` | `import omegaconf` | OK | `2.3.1` | Configuration for all model families |
| `pytest` | `import pytest` | OK | `9.1.1` | Test/contract validation |
| `numpy` | `import numpy` | OK | `2.3.5` | Numerical substrate for all families |
| `pandas` | `import pandas` | OK | `2.3.3` | Dataset ingestion and tabular processing |
| `scipy` | `import scipy` | OK | `1.17.1` | Scientific/statistical utilities |
| `statsmodels` | `import statsmodels` | OK | `0.14.6` | Statistical comparison/reporting |
| `aeon` | `import aeon` | OK | `1.5.0` | InceptionTime and HydraRocket |
| `chronos` | `import chronos` | OK | `2.3.1` | Chronos-2 zero-shot forecasting/anomaly |
| `timesfm` | `import timesfm` | OK | `2.0.2` | TimesFM zero-shot forecasting/anomaly |
| `tirex` | `import tirex` | OK | `1.4.2` | TiRex zero-shot forecasting/anomaly and embeddings |
| `mamba_ssm` | `import mamba_ssm` | MISSING | NOT INSTALLED | MambaSL state-space family |
| `mamba_ssm.ops.selective_scan_interface.selective_scan_fn` | `from mamba_ssm.ops.selective_scan_interface import selective_scan_fn` | MISSING | NOT INSTALLED | Mamba selective-scan CUDA kernel |

The missing probes produced exactly `ModuleNotFoundError: No module named 'mamba_ssm'`.

## 🎛️ CUDA evidence

```text
3.11.14 (main, Feb 12 2026, 00:42:50) [Clang 21.1.4 ]
torch 2.5.1+cu124
cuda_available True
torch_cuda 12.4
device_count 1
device_name NVIDIA GeForce RTX 3090
```

## 📌 Exact headline versions

| Distribution | Resolved version |
|---|---:|
| `torch` | `2.5.1` (`2.5.1+cu124` at runtime) |
| `transformers` | `5.15.0` |
| `optuna` | `4.9.0` |
| `mlflow` | `3.15.1` |
| `scikit-learn` | `1.8.0` |
| `numpy` | `2.3.5` |

## 🔗 TiRex source provenance

The unpinned `tirex-ts` dependency resolved successfully to commit:

```text
2226da4c9fa298ff34ad5af05369851674d622e5
```

Observed `direct_url.json`:

```json
{"url": "https://github.com/NX-AI/tirex", "vcs_info": {"commit_id": "2226da4c9fa298ff34ad5af05369851674d622e5", "vcs": "git"}}
```

## ⚠️ Installation and import failures

| Package or probe | Exact error class | One-line diagnosis |
|---|---|---|
| `mamba-ssm>=2.2` through `.[mamba]` | pip surface: `subprocess-exited-with-error`; root: `ModuleNotFoundError: No module named 'torch'` | PEP 517's isolated build environment did not contain PyTorch, so requirement discovery failed before the build could reach CUDA-toolchain detection. |
| `import mamba_ssm` | `ModuleNotFoundError: No module named 'mamba_ssm'` | Consequence of the failed `mamba-ssm` installation. |
| selective-scan import | `ModuleNotFoundError: No module named 'mamba_ssm'` | The Mamba package and its selective-scan extension were not installed. |

No other requested install step failed. The FM aggregate install succeeded, so no per-member fallback installation was performed. `pip check` reported `No broken requirements found.`

Exact Mamba failure excerpt:

```text
Getting requirements to build wheel: finished with status 'error'
error: subprocess-exited-with-error
...
File "<string>", line 19, in <module>
ModuleNotFoundError: No module named 'torch'
...
ERROR: Failed to build 'mamba-ssm' when getting requirements to build wheel
```

## 📦 Full resolved environment (`pip freeze`)

The following is the complete output of `.venv/bin/python -m pip freeze` after all five install attempts:

```text
accelerate==1.14.0
aeon==1.5.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.3
aiosignal==1.4.0
alembic==1.19.1
annotated-doc==0.0.5
annotated-types==0.8.0
antlr4-python3-runtime==4.9.3
anyio==4.14.2
attrs==26.1.0
blinker==1.9.0
cachetools==7.1.7
certifi==2026.7.22
cffi==2.1.1
charset-normalizer==3.5.0
chronos-forecasting==2.3.1
click==8.4.2
cloudpickle==3.1.2
colorlog==6.12.0
contourpy==1.3.3
coverage==7.15.4
cryptography==49.0.0
cycler==0.12.1
databricks-sdk==0.128.0
Deprecated==1.3.1
docker==7.2.0
einops==0.8.2
fastapi==0.141.1
filelock==3.32.3
Flask==3.1.3
flask-cors==6.0.5
fonttools==4.63.0
frozenlist==1.8.0
fsspec==2026.7.0
gitdb==4.0.12
GitPython==3.1.59
google-auth==2.56.3
graphene==3.4.3
graphql-core==3.2.11
graphql-relay==3.2.0
greenlet==3.5.5
gunicorn==26.0.0
h11==0.16.0
hf-xet==1.6.0
httpcore==1.0.9
httpx==0.28.1
huey==3.3.4
huggingface_hub==1.27.0
idna==3.18
importlib_metadata==9.0.0
iniconfig==2.3.0
itsdangerous==2.2.0
Jinja2==3.1.6
joblib==1.5.3
kiwisolver==1.5.0
lightgbm==4.7.0
llvmlite==0.46.0
Mako==1.4.1
markdown-it-py==4.2.0
MarkupSafe==3.0.3
matplotlib==3.11.1
mdurl==0.1.2
mlflow==3.15.1
mlflow-skinny==3.15.1
mlflow-tracing==3.15.1
mpmath==1.3.0
multidict==6.7.1
narwhals==2.24.0
networkx==3.6.1
numba==0.63.1
numpy==2.3.5
nvidia-cublas-cu12==12.4.5.8
nvidia-cuda-cupti-cu12==12.4.127
nvidia-cuda-nvrtc-cu12==12.4.127
nvidia-cuda-runtime-cu12==12.4.127
nvidia-cudnn-cu12==9.1.0.70
nvidia-cufft-cu12==11.2.1.3
nvidia-curand-cu12==10.3.5.147
nvidia-cusolver-cu12==11.6.1.9
nvidia-cusparse-cu12==12.3.1.170
nvidia-nccl-cu12==2.21.5
nvidia-nvjitlink-cu12==12.4.127
nvidia-nvtx-cu12==12.4.127
-e git+https://github.com/samaronejr/offshore-dl.git@c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86#egg=offshore_dl&subdirectory=../../../final_msc_prh-rrv1-main
omegaconf==2.3.1
opentelemetry-api==1.44.0
opentelemetry-proto==1.44.0
opentelemetry-sdk==1.44.0
opentelemetry-semantic-conventions==0.65b0
optuna==4.9.0
packaging==26.3
pandas==2.3.3
patsy==1.0.2
peft==0.20.0
pillow==12.3.0
pluggy==1.6.0
prettytable==3.18.0
propcache==0.5.2
properscoring==0.1
protobuf==6.33.6
psutil==7.2.2
pyarrow==25.0.1
pyasn1==0.6.4
pyasn1_modules==0.4.2
pycparser==3.0
pydantic==2.13.4
pydantic_core==2.46.4
Pygments==2.20.0
pyparsing==3.3.2
pytest==9.1.1
pytest-cov==7.1.0
python-dateutil==2.9.0.post0
python-dotenv==1.2.2
pytz==2026.3.post1
PyYAML==6.0.3
regex==2026.7.19
requests==2.34.2
rich==15.0.0
safetensors==0.8.0
scikit-learn==1.8.0
scipy==1.17.1
seaborn==0.13.2
shellingham==1.5.4
six==1.17.0
skops==0.14.0
smmap==5.0.3
SQLAlchemy==2.0.52
sqlparse==0.6.0
starlette==1.6.0
statsmodels==0.14.6
sympy==1.13.1
threadpoolctl==3.6.0
timesfm==2.0.2
tirex-ts @ git+https://github.com/NX-AI/tirex@2226da4c9fa298ff34ad5af05369851674d622e5
tokenizers==0.22.2
torch==2.5.1
tqdm==4.70.0
transformers==5.15.0
triton==3.1.0
typer==0.27.1
typing-inspection==0.4.4
typing_extensions==4.16.0
tzdata==2026.3
urllib3==2.7.0
uvicorn==0.52.3
wcwidth==0.8.2
Werkzeug==3.1.8
wrapt==2.3.0
yarl==1.24.5
zipp==4.1.0
```


## ✅ Required verification evidence

Required import command:

```text
$ .venv/bin/python -c "import offshore_dl, torch, sklearn; print('offshore_dl OK', torch.__version__)"
offshore_dl OK 2.5.1+cu124
```

Required collection command and its complete five-line output:

```text
$ .venv/bin/python -m pytest --collect-only -q tests 2>&1 | tail -5
ERROR tests/test_optuna_aggregate_objective.py
ERROR tests/test_optuna_objective_provenance.py
ERROR tests/test_production.py
!!!!!!!!!!!!!!!!!!! Interrupted: 6 errors during collection !!!!!!!!!!!!!!!!!!!!
=================== 3288 tests collected, 6 errors in 4.74s ====================
```

**Collected test count: 3,288. Collection-error count: 6.** No collection error was fixed or suppressed.

Because the mandated `tail -5` intentionally retained only the last three error-file lines, the pytest cache was read without rerunning pytest. Its file-level collection-error keys were:

```text
tests/test_campaign_manifest.py
tests/test_fkmad.py
tests/test_forecasting_target_scale.py
tests/test_optuna_aggregate_objective.py
tests/test_optuna_objective_provenance.py
tests/test_production.py
```

A supplemental direct-import diagnostic (not a second pytest invocation) observed `ModuleNotFoundError: No module named 'mamba_ssm'` for `tests/test_fkmad.py`, and `ImportError: cannot import name 'override' from 'typing'` under Python 3.11 for `tests/test_forecasting_target_scale.py`, `tests/test_optuna_aggregate_objective.py`, `tests/test_optuna_objective_provenance.py`, and `tests/test_production.py`. `tests/test_campaign_manifest.py` imported successfully when checked after collection; the mandated five-line tail did not retain its original exception text, so no unobserved diagnosis is asserted. The original six-error pytest result above remains the authoritative captured result.
