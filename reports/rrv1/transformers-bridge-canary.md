# Phase 6 item 5 — paired Transformers / PatchTST bridge canary

**Date:** 2026-08-14  
**Venue:** local workstation, CPU probe  
**Repository:** `/home/samarone/Documents/final_msc_prh-rrv1-main`  
**Python:** 3.11.14  
**PyTorch:** 2.5.1+cu124  
**Seed:** 42, applied with `set_global_seed(42, strict=True)`  
**Campaign posture:** PAUSED; `promotion_allowed=false`; `performance_status=unknown`

This is a library-behaviour probe, not a scientific-performance run. It used no
copied processed dataset, launched no M4 canary, and performed no training.

## Environment snapshot and restoration

Before changing the environment, the following snapshot was written:

```text
/home/samarone/rrv1/campaigns/evidence/phase6-environment/freeze-before-bridge.txt
SHA256 6079790274f62ed389b2ca6808f3a20f7a164d4fe49cded2b509290623c3eb24
```

The paired order was the requested order: measure the installed
`transformers==5.15.0`, install `transformers==4.57.3`, repeat the same probe,
then restore. Installing 4.57.3 also changed its required transitive
`huggingface_hub` from 1.27.0 to 0.36.2; that compatible transitive movement is
part of the measured 4.57.3 environment rather than being hidden.

At the end, `transformers==5.15.0` and `huggingface_hub==1.27.0` were
reinstalled. A fresh final `pip freeze` was byte-for-byte equal to the original
snapshot (`cmp -s` exit 0) and had the same SHA256:

```text
FINAL INSTALLED STATE: RESTORED TO THE PRE-BRIDGE SNAPSHOT
transformers=5.15.0
huggingface_hub=1.27.0
pip freeze SHA256=6079790274f62ed389b2ca6808f3a20f7a164d4fe49cded2b509290623c3eb24
final pip check: No broken requirements found.
```

## Instrument

The probe imported `MODEL_REGISTRY` from
`offshore_dl.run_experiment`, asserted that `patchtst` was registered, and
constructed `MODEL_REGISTRY["patchtst"]` through the normal project wrapper.
The model was placed on CPU in evaluation mode. The deliberately small fixed
classification configuration was:

```text
task=classification, n_vars=3, window_size=16,
patch_len=4, stride=2, d_model=16, n_heads=4,
n_layers=2, d_ff=32, dropout=0.0, n_classes=5,
horizon=7, lr=0.0001, weight_decay=0.01
```

The fixed input was
`torch.linspace(-1, 1, steps=2*16*3, dtype=float32).reshape(2,16,3)`.
Its SHA256 was
`bec8275c380ceaab276bb100845c42404c1fa9f374128ff51356bb409eca6f64`
under both versions.

The primary parameter hash iterated `model.named_parameters()` sorted by name
and hashed each UTF-8 name, float32 CPU tensor shape, and contiguous C-order
float32 bytes with length delimiters. A second value-only SHA256 over the same
ordered float32 bytes was recorded as a cross-check. The forward hash is SHA256
over the contiguous CPU float32 output bytes. Warnings were captured with
Python's warning recorder, and stderr was redirected and inspected.

## Paired comparison

| Measurement | transformers 5.15.0 | transformers 4.57.3 | identical? |
|---|---|---|---|
| `transformers.__version__` | `5.15.0` | `4.57.3` | No, by design |
| `from transformers import PatchTSTForClassification` | Success | Success | Yes |
| Project registry path | `offshore_dl.models.patchtst.PatchTSTModel` | same | Yes |
| Parameter tensors | 37 tensors; 4,885 parameters | 37 tensors; 4,885 parameters | Yes |
| Parameter name/shape/float32 SHA256 | `99543c64f818c12e6e06142d390616039a960a4f4812e890b271a578862f5a31` | `99543c64f818c12e6e06142d390616039a960a4f4812e890b271a578862f5a31` | **Yes, bitwise** |
| Parameter value-only float32 SHA256 | `56c92f51ac8fc931e9e7a61a8a3d4255189e75e44a50b2117ddb4c9f14ad0205` | `56c92f51ac8fc931e9e7a61a8a3d4255189e75e44a50b2117ddb4c9f14ad0205` | **Yes, bitwise** |
| Forward output shape | `[2, 5]` | `[2, 5]` | Yes |
| Forward output float32 SHA256 | `269219fcb4190ce71bc4fc2e2026b648dc0635542b123680aab7dcc477e40143` | `269219fcb4190ce71bc4fc2e2026b648dc0635542b123680aab7dcc477e40143` | **Yes, bitwise** |
| Output max absolute difference | `0.0` | reference | **Yes: zero difference** |
| Output max relative difference | `0.0` | reference | **Yes: zero difference** |
| First eight logits | `[-0.0134133389, -0.0152413417, 0.0104522025, -0.0100262826, 0.0036430520, -0.0134133399, -0.0152413426, 0.0104522016]` | same | **Yes, bitwise** |
| PatchTST runtime config fields | Values below | Values below | **Yes** |
| Full `config.to_dict()` SHA256 | `41c4d1f7b313e518fa4c6a18246270878e88d999f18b70846e4e0b74d83101e8` | `59c9ccf0d4a59d71d4ea0d8c4f677b3e1f2e530da4ed88502387774052696f0c` | No; serialization schema differs |
| Python warnings | None | None | Yes |
| Captured stderr / deprecation messages | Empty | Empty | Yes |

### Resolved project/Hugging Face PatchTST configuration

The project-explicit values and the PatchTST defaults left implicit by the
project resolved identically:

| Config field(s) | 5.15.0 | 4.57.3 | identical? |
|---|---|---|---|
| `num_input_channels`, `context_length` | `3`, `16` | `3`, `16` | Yes |
| `patch_length`, `patch_stride` | `4`, `2` | `4`, `2` | Yes |
| `d_model`, `num_attention_heads`, `num_hidden_layers`, `ffn_dim` | `16`, `4`, `2`, `32` | same | Yes |
| `dropout`, `head_dropout` | `0.0`, `0.0` | same | Yes |
| `prediction_length`, `num_targets`, `loss` | `0`, `5`, `mse` | same | Yes |
| `scaling`, `init_std`, `pooling_type` | `std`, `0.02`, `mean` | same | Yes |
| `norm_type`, `norm_eps`, `pre_norm` | `batchnorm`, `1e-5`, `true` | same | Yes |
| `use_cls_token`, `channel_attention`, `bias` | `false`, `false`, `true` | same | Yes |
| `activation_function`, `attention_dropout`, `ff_dropout` | `gelu`, `0.0`, `0.0` | same | Yes |
| `path_dropout`, `positional_dropout`, `positional_encoding_type` | `0.0`, `0.0`, `sincos` | same | Yes |
| `share_embedding`, `share_projection`, `random_mask_ratio` | `true`, `true`, `0.5` | same | Yes |
| `distribution_output`, `num_parallel_samples` | `student_t`, `100` | same | Yes |
| `do_mask_input`, `channel_consistent_masking` | `null`, `false` | same | Yes |
| `mask_type`, `mask_value`, `num_forecast_mask_patches` | `random`, `0`, `[2]` | same | Yes |
| `output_range`, `unmasked_channel_indices` | `null`, `null` | same | Yes |

Across all 40 PatchTST-specific/runtime fields compared, there were zero value
differences. The full serialized config hashes differ for a non-numerical
reason: 4.57.3 includes 43 generic text-generation/`PretrainedConfig` keys that
5.15.0 no longer emits. Among keys common to both serialized dictionaries, the
only differing value was the expected `transformers_version`. Therefore the
full-config hash difference is not evidence of a changed PatchTST runtime
configuration.

## Finding

**The version change produced no detected PatchTST numerical change in this
paired instrument.** Initial parameter names, shapes, and every float32 byte
were identical. The deterministic classification logits were also bitwise
identical: output hashes matched, `numpy.array_equal` was true, and both maximum
absolute and relative differences were exactly zero.

This is a valuable negative result. It does not support the impact table's
prior that the v5 initialization implementation necessarily moves this
project's seeded PatchTST initialization. For the measured project path and
configuration, a down-pin is unnecessary for numerical equivalence.

The claim is deliberately bounded: it is equivalence of the measured CPU,
from-scratch classification initialization and one evaluation forward pass,
not equivalence of every possible PatchTST operation or of scientific end
metrics.

## 4.57.3 compatibility with the shared FM stack

Under `transformers==4.57.3`:

| Check | Result |
|---|---|
| `.venv/bin/python -m pip check` | `No broken requirements found.` |
| `import chronos` | Success; module reports `2.3.1` |
| `import timesfm` | Success; installed distribution is `timesfm==2.0.2` |
| `import tirex` | Success; installed distribution is `tirex-ts==1.4.2` at commit `2226da4c9fa298ff34ad5af05369851674d622e5` |
| Warnings or stderr from those imports | None |

Installed metadata was inspected rather than assumed. The binding requirement
is `chronos-forecasting==2.3.1: transformers>=4.41,<6`, which 4.57.3 satisfies.
The project extra declares `transformers>=4.40`; `mamba_ssm==2.3.1` and
`peft==0.20.0` declare unbounded Transformers dependencies. No installed
metadata required Transformers 5.x or rejected 4.57.3.

## Recommendation for Phase 6 item 6

**Recommendation: freeze the single current environment on
`transformers==5.15.0`; do not down-pin and do not split containers by model
family on the evidence available here.**

Reasoning:

1. The empirical risk that motivated the targeted down-pin was changed
   PatchTST initialization/forward numerics. The paired hashes falsified that
   risk for the measured project path: parameters and logits are bitwise equal.
2. 4.57.3 is compatible with the installed FM stack, but it supplies no
   measured numerical advantage here and requires moving the Hugging Face Hub
   transitive from 1.27.0 to 0.36.2. Making that additional environment change
   would add churn without an observed benefit.
3. Container splitting is not supported by this canary: both Transformers
   versions load PatchTST, 4.57.3 passes `pip check`, and Chronos, TimesFM, and
   TiRex all import under 4.57.3. There is no measured incompatibility that a
   family split would solve, while a split would create two dependency and
   provenance surfaces.
4. The reference venv has therefore been restored exactly to the current
   5.15.0 freeze. Item 6 should turn this measured freeze into the explicit
   lock/container contract rather than introducing an evidence-free down-pin.

This recommendation governs environment selection only. It does not authorize
M4 or later campaign execution, promote any result, or imply known scientific
performance.

## Measurements not made / limits

All measurements explicitly requested for this bridge canary were made. The
following broader questions were not measured and must not be inferred from
this result:

- No training step, backward pass, optimizer update, convergence trajectory,
  or end metric was run.
- No CUDA PatchTST attention backend was exercised; this CPU probe does not
  establish equivalence of SDPA/Flash/Flex/eager dispatch on the RTX 3090.
- Forecasting and anomaly heads were not separately instantiated; the probe
  used the requested classification symbol and classification project path.
- No real or copied dataset was read, so no scientific-performance or
  preprocessing claim is available.
- The exact May/June 2026 historical Transformers/Hugging Face environment is
  unknown; this probe compares 4.57.3 with 5.15.0 and does not reconstruct that
  historical environment.
- Remote foundation-model weights and cache revisions were not loaded or
  compared; the FM-stack check here is import/metadata compatibility only.
