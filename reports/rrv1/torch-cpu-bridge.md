# Owner Decision 3 — PyTorch 2.5.1 cu124-vs-CPU bridge

**Verdict: PASS**

**Generated (UTC):** `2026-08-14T16:36:51.202230+00:00`  
**Source:** `git archive 6d92d05e4d6d35339976acdac8908208b6c4bbf4` (tree `0b053ca47cc754fca0cd1d27e89e4feaa3edc58b`; live worktree edits excluded)  
**Generator:** `/home/samarone/rrv1/campaigns/evidence/phase6-environment/generate_torch_cpu_bridge.py`  
**Generator SHA256:** `868cd8eb541693834f9b1c6c3bf8409e7b09ac03da02e3438b2b62a702cbc4dd`  
**Campaign posture:** M4 paused; M5–M10 no-go; `promotion_allowed=false`; `performance_status=unknown`.

This is a deterministic environment/API/numerical bridge on CPU paths. It is not a training sweep, benchmark rerun, throughput comparison, or scientific-performance validation. CUDA was disabled in both arms, and MambaSL/FK-MAD numerical execution was excluded. No requirement, workflow, source, test, or project metadata file was changed.

## Fixed design and acceptance criteria

- Python 3.11; seed `42`; `torch.set_num_threads(1)`; `torch.set_num_interop_threads(1)`; `OMP_NUM_THREADS=1`; deterministic algorithms enabled.
- A: `torch==2.5.1+cu124` from the official `cu124` index; B: `torch==2.5.1+cpu` from the official `cpu` index.
- The exact `requirements/cpu.lock.txt` content minus its single torch line was installed with `--no-deps` into both environments. Each torch wheel was also installed with `--no-deps`; this is necessary to preserve the mandated one-distribution difference instead of allowing the cu124 wheel to add `nvidia-*` distributions absent from the CPU lock.
- The project was installed with `pip install --no-deps -e .` from a `/tmp` `git archive` snapshot of the frozen SHA.
- Both arms received the same `LD_LIBRARY_PATH` pointing at the read-only CUDA shared-library directories in the reference venv. This allows the cu124 wheel to import on this host without installing extra distributions into either arm; CUDA execution remained disabled.
- Float32 acceptance threshold was fixed before execution at max absolute difference `<= 1e-07`; predicted labels must be identical.
- The focused test subset is selected entirely from the hosted-CPU partition. The full hosted partition was not run.

## Exact commands

The top-level rerun command is:

```bash
python3.11 /home/samarone/rrv1/campaigns/evidence/phase6-environment/generate_torch_cpu_bridge.py
```

Commands executed by that generator (absolute paths retained):

```text
cd /tmp/rrv1-torch-cpu-bridge/source && /home/samarone/.local/bin/python3.11 -m venv /tmp/rrv1-torch-cpu-bridge/venv-cu124
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cu124/bin/python -m pip install --no-deps --requirement /tmp/rrv1-torch-cpu-bridge/cpu-non-torch.lock.txt
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cu124/bin/python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1+cu124
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cu124/bin/python -m pip install --no-deps -e .
cd /tmp/rrv1-torch-cpu-bridge/source && /home/samarone/.local/bin/python3.11 -m venv /tmp/rrv1-torch-cpu-bridge/venv-cpu
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cpu/bin/python -m pip install --no-deps --requirement /tmp/rrv1-torch-cpu-bridge/cpu-non-torch.lock.txt
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cpu/bin/python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cpu/bin/python -m pip install --no-deps -e .
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cu124/bin/python -m pip freeze
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cpu/bin/python -m pip freeze
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cu124/bin/python /home/samarone/rrv1/campaigns/evidence/phase6-environment/generate_torch_cpu_bridge.py --measure-arm A --output-json /home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-A-raw.json --checkpoint-dir /tmp/rrv1-torch-cpu-bridge/checkpoints-A
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cpu/bin/python /home/samarone/rrv1/campaigns/evidence/phase6-environment/generate_torch_cpu_bridge.py --measure-arm B --output-json /home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-B-raw.json --checkpoint-dir /tmp/rrv1-torch-cpu-bridge/checkpoints-B
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cu124/bin/python -m pytest -q --tb=short -ra -p no:cacheprovider -p torch_bridge_pytest_plugin tests/test_packaging_imports.py tests/test_lstm.py::TestLSTMClassification::test_forward_shape tests/test_lstm.py::TestLSTMClassification::test_training_step_returns_scalar_loss tests/test_lstm.py::TestLSTMForecasting::test_forward_shape tests/test_lstm.py::TestLSTMModelSummary::test_configure_optimizers tests/test_convtimenet.py::TestConvTimeNetClassificationFeatures::test_forward_shape tests/test_convtimenet.py::TestConvTimeNetClassificationFeatures::test_training_step_returns_scalar_loss tests/test_convtimenet.py::TestConvTimeNetModelConfig::test_configure_optimizers_returns_adamw tests/test_convtimenet.py::TestConvTimeNetImport tests/test_deeponet.py::TestDeepONetClassification::test_forward_shape tests/test_deeponet.py::TestDeepONetClassification::test_training_step_returns_scalar_loss tests/test_deeponet.py::TestDeepONetForecasting::test_forward_shape tests/test_deeponet.py::TestDeepONetMisc::test_configure_optimizers tests/test_patchtst.py::TestPatchTSTClassification::test_forward_shape tests/test_patchtst.py::TestPatchTSTClassification::test_training_step_returns_scalar_loss tests/test_patchtst.py::TestPatchTSTForecasting::test_forward_shape tests/test_patchtst.py::TestPatchTSTMisc::test_configure_optimizers tests/test_tcn.py::TestForwardShape::test_forward_h7 tests/test_tcn.py::TestOptimizer::test_returns_optimizer
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cpu/bin/python -m pytest -q --tb=short -ra -p no:cacheprovider -p torch_bridge_pytest_plugin tests/test_packaging_imports.py tests/test_lstm.py::TestLSTMClassification::test_forward_shape tests/test_lstm.py::TestLSTMClassification::test_training_step_returns_scalar_loss tests/test_lstm.py::TestLSTMForecasting::test_forward_shape tests/test_lstm.py::TestLSTMModelSummary::test_configure_optimizers tests/test_convtimenet.py::TestConvTimeNetClassificationFeatures::test_forward_shape tests/test_convtimenet.py::TestConvTimeNetClassificationFeatures::test_training_step_returns_scalar_loss tests/test_convtimenet.py::TestConvTimeNetModelConfig::test_configure_optimizers_returns_adamw tests/test_convtimenet.py::TestConvTimeNetImport tests/test_deeponet.py::TestDeepONetClassification::test_forward_shape tests/test_deeponet.py::TestDeepONetClassification::test_training_step_returns_scalar_loss tests/test_deeponet.py::TestDeepONetForecasting::test_forward_shape tests/test_deeponet.py::TestDeepONetMisc::test_configure_optimizers tests/test_patchtst.py::TestPatchTSTClassification::test_forward_shape tests/test_patchtst.py::TestPatchTSTClassification::test_training_step_returns_scalar_loss tests/test_patchtst.py::TestPatchTSTForecasting::test_forward_shape tests/test_patchtst.py::TestPatchTSTMisc::test_configure_optimizers tests/test_tcn.py::TestForwardShape::test_forward_h7 tests/test_tcn.py::TestOptimizer::test_returns_optimizer
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cpu/bin/python /home/samarone/rrv1/campaigns/evidence/phase6-environment/generate_torch_cpu_bridge.py --cross-check-arm B --origin-arm A --origin-json /home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-A-raw.json --checkpoint-dir /tmp/rrv1-torch-cpu-bridge/checkpoints-A --output-json /home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-B-loads-A.json
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cu124/bin/python /home/samarone/rrv1/campaigns/evidence/phase6-environment/generate_torch_cpu_bridge.py --cross-check-arm A --origin-arm B --origin-json /home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-B-raw.json --checkpoint-dir /tmp/rrv1-torch-cpu-bridge/checkpoints-B --output-json /home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-A-loads-B.json
cd /tmp/rrv1-torch-cpu-bridge/source && /tmp/rrv1-torch-cpu-bridge/venv-cpu/bin/python /home/samarone/rrv1/campaigns/evidence/phase6-environment/generate_torch_cpu_bridge.py --compare-checkpoints --checkpoint-a /tmp/rrv1-torch-cpu-bridge/checkpoints-A --checkpoint-b /tmp/rrv1-torch-cpu-bridge/checkpoints-B --output-json /home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-checkpoint-comparison.json
```

## Provenance and environment identity

| Measurement | A — cu124 wheel | B — CPU wheel |
|---|---|---|
| Python | `3.11.14` | `3.11.14` |
| torch.__version__ | `2.5.1+cu124` | `2.5.1+cpu` |
| Semantic version | `2.5.1` | `2.5.1` |
| torch.version.cuda | `12.4` | `None` |
| torch git version | `a8d6afb511a69687bbb2b7e88a3cf67917e1697e` | `a8d6afb511a69687bbb2b7e88a3cf67917e1697e` |
| CUDA available | `False` | `False` |
| Torch build-config SHA256 | `2c661cb8e43ea13d3627c08e500c583a048b9d63bc40373df95716c46a87ccbe` | `ece527338e8b75c5f451a57d5f188b56ebd6a6a3a60075ee1a5c467823127ec0` |
| `pip freeze` SHA256 | `d0e40dcb26673cb375c91baec12f9553583f312351316a8e0685ee5d2518e36c` | `b452682251685bb8e06012d80c31cd1c6601ae84df787597a2be9a606474108c` |
| non-torch freeze SHA256 | `4f2eff1ba8b6578bef2e92f2f434151911c18a7006a69d10d7b6753cca80a3ba` | `4f2eff1ba8b6578bef2e92f2f434151911c18a7006a69d10d7b6753cca80a3ba` |
| `pip freeze` artifact | `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-A-pip-freeze.txt` | `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-B-pip-freeze.txt` |

- Source archive SHA256: `1b090d7f9c733181052a81bbd5a1ddb6d790b86d2e808d92db2b10cc25654e36`
- Live checkout status entries excluded from the archive: `12` (porcelain SHA256 `887b47fea126aea08b5f673429e0f138ce8985022bb88d7f81d00fceaf73499f`)
- Shared read-only CUDA library-path manifest SHA256: `21066ad042064e3b310184b600eafd9c6002a256a67daa7689a88e91f4ddacce`
- Shared read-only CUDA library directories: `/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/lib/python3.11/site-packages/nvidia/cublas/lib`, `/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/lib/python3.11/site-packages/nvidia/cuda_cupti/lib`, `/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib`, `/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/lib/python3.11/site-packages/nvidia/cuda_runtime/lib`, `/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/lib/python3.11/site-packages/nvidia/cudnn/lib`, `/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/lib/python3.11/site-packages/nvidia/cufft/lib`, `/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/lib/python3.11/site-packages/nvidia/curand/lib`, `/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/lib/python3.11/site-packages/nvidia/cusolver/lib`, `/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/lib/python3.11/site-packages/nvidia/cusparse/lib`, `/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/lib/python3.11/site-packages/nvidia/nccl/lib`, `/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/lib/python3.11/site-packages/nvidia/nvjitlink/lib`, `/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/lib/python3.11/site-packages/nvidia/nvtx/lib`
- CPU lock SHA256: `29efdaa7ec6c48b1a388bd02794e9f44a4324c2a74ca05db31b46ca7c52c0893`
- Derived non-torch lock SHA256: `61f17a3e92a43adfa10c92672a1c02cd18c595a312b53cc458ded90d5a8e9d1a`

## Tensor creation and serialization/reopen

| Check | A | B | Max absolute delta | Result |
|---|---|---|---:|---|
| Tensor value SHA256 | `8ff2bc9000a8321dbe164e77488f156bce8836d8166a40551b4e2d073860a94c` | `8ff2bc9000a8321dbe164e77488f156bce8836d8166a40551b4e2d073860a94c` | `0` | PASS |
| Serialized bytes SHA256 | `3f125f438cc33f73cfa18d9be36cb180b9d1cb95fbe390e5eafc2f3dfef6fb3f` | `3f125f438cc33f73cfa18d9be36cb180b9d1cb95fbe390e5eafc2f3dfef6fb3f` | n/a | PASS |
| In-arm reopen exact | `True` | `True` | `0` | PASS |

## Per-check A-vs-B comparison

Hashes are SHA256 over canonical ordered key/shape/dtype payloads or raw contiguous tensor bytes. A hash difference is accompanied by the measured maximum absolute tensor/output/loss delta where applicable.

| Check | A hash/value | B hash/value | Numeric delta | Result |
|---|---|---|---:|---|
| `lstm_classification initial_state state keys` | `b9e13b6fff216da489645c549c4d511f31e217c8e51bda6149fa8d3c42f26556` | `b9e13b6fff216da489645c549c4d511f31e217c8e51bda6149fa8d3c42f26556` | `n/a` | PASS |
| `lstm_classification initial_state state shapes` | `2d97d75871f47f7cd147c704601da0234339b10a7b4ebfc8f4d17874ba7e4fbf` | `2d97d75871f47f7cd147c704601da0234339b10a7b4ebfc8f4d17874ba7e4fbf` | `n/a` | PASS |
| `lstm_classification initial_state state values` | `c929b7d9c067d1ee386316517a991929aa2a3f9ad42b08aff6d824da74e8d376` | `c929b7d9c067d1ee386316517a991929aa2a3f9ad42b08aff6d824da74e8d376` | `0` | PASS |
| `lstm_classification checkpoint_state state keys` | `b9e13b6fff216da489645c549c4d511f31e217c8e51bda6149fa8d3c42f26556` | `b9e13b6fff216da489645c549c4d511f31e217c8e51bda6149fa8d3c42f26556` | `n/a` | PASS |
| `lstm_classification checkpoint_state state shapes` | `2d97d75871f47f7cd147c704601da0234339b10a7b4ebfc8f4d17874ba7e4fbf` | `2d97d75871f47f7cd147c704601da0234339b10a7b4ebfc8f4d17874ba7e4fbf` | `n/a` | PASS |
| `lstm_classification checkpoint_state state values` | `e0a157eeb8c249066b2fec5916ccab078323ee02273498c8309ebfd946948bf5` | `e0a157eeb8c249066b2fec5916ccab078323ee02273498c8309ebfd946948bf5` | `0` | PASS |
| `lstm_classification pre output` | `31798089e2873f57013587b8ade0e855ced4f2eb08255441675a0df5014dd3df` | `31798089e2873f57013587b8ade0e855ced4f2eb08255441675a0df5014dd3df` | `0` | PASS |
| `lstm_classification pre loss` | `1136139f61a84adcab7c004b8d20706d85b452bf748bd1da0625169d87428ff0` | `1136139f61a84adcab7c004b8d20706d85b452bf748bd1da0625169d87428ff0` | `0` | PASS |
| `lstm_classification post output` | `d1fe5b069bc9b0d87dce19d5675342bca0d3e9aef372b966baeb7fb82f78530d` | `d1fe5b069bc9b0d87dce19d5675342bca0d3e9aef372b966baeb7fb82f78530d` | `0` | PASS |
| `lstm_classification post loss` | `634974e0843653c30a2b741e39bf09e0e711e45ee52b99251b24247745edd763` | `634974e0843653c30a2b741e39bf09e0e711e45ee52b99251b24247745edd763` | `0` | PASS |
| `lstm_classification checkpoint_eval output` | `d1fe5b069bc9b0d87dce19d5675342bca0d3e9aef372b966baeb7fb82f78530d` | `d1fe5b069bc9b0d87dce19d5675342bca0d3e9aef372b966baeb7fb82f78530d` | `0` | PASS |
| `lstm_classification checkpoint_eval loss` | `634974e0843653c30a2b741e39bf09e0e711e45ee52b99251b24247745edd763` | `634974e0843653c30a2b741e39bf09e0e711e45ee52b99251b24247745edd763` | `0` | PASS |
| `lstm_classification gradients` | `70b7f1ba9dc42da135f05082d6f41d4f7d065bbea93981241d188e0c37f4652f` | `70b7f1ba9dc42da135f05082d6f41d4f7d065bbea93981241d188e0c37f4652f` | `n/a` | PASS |
| `lstm_classification checkpoint bytes` | `1005c8f80aee437e021121b5ea91ae268b23e60abd4644582749c82d6c52bd9f` | `1005c8f80aee437e021121b5ea91ae268b23e60abd4644582749c82d6c52bd9f` | `n/a` | PASS |
| `convtimenet_classification initial_state state keys` | `5ecaa8e52d09c9b192632afac5acb6510c47b6e0d98e6a83f5fbf064dcc4b9e3` | `5ecaa8e52d09c9b192632afac5acb6510c47b6e0d98e6a83f5fbf064dcc4b9e3` | `n/a` | PASS |
| `convtimenet_classification initial_state state shapes` | `c0e18c4f08e05aa3c56001b42a79c3b21fdbbb4ddba84ce4f82297f680abc996` | `c0e18c4f08e05aa3c56001b42a79c3b21fdbbb4ddba84ce4f82297f680abc996` | `n/a` | PASS |
| `convtimenet_classification initial_state state values` | `55aef3df735d506fa7e390a3f3c490ac31630c86e7752ce24037334f81419c7a` | `55aef3df735d506fa7e390a3f3c490ac31630c86e7752ce24037334f81419c7a` | `0` | PASS |
| `convtimenet_classification checkpoint_state state keys` | `5ecaa8e52d09c9b192632afac5acb6510c47b6e0d98e6a83f5fbf064dcc4b9e3` | `5ecaa8e52d09c9b192632afac5acb6510c47b6e0d98e6a83f5fbf064dcc4b9e3` | `n/a` | PASS |
| `convtimenet_classification checkpoint_state state shapes` | `c0e18c4f08e05aa3c56001b42a79c3b21fdbbb4ddba84ce4f82297f680abc996` | `c0e18c4f08e05aa3c56001b42a79c3b21fdbbb4ddba84ce4f82297f680abc996` | `n/a` | PASS |
| `convtimenet_classification checkpoint_state state values` | `9cc05a104b1b1adffe7222420d500bbf00ad280596f02738640a1ce9a7f7227f` | `9cc05a104b1b1adffe7222420d500bbf00ad280596f02738640a1ce9a7f7227f` | `0` | PASS |
| `convtimenet_classification pre output` | `8c78442d2d7818e1df2c4040d2345563ca2e2deb6090f357ca28d5c2ac0b034c` | `8c78442d2d7818e1df2c4040d2345563ca2e2deb6090f357ca28d5c2ac0b034c` | `0` | PASS |
| `convtimenet_classification pre loss` | `957b67418bd178f0a9b7e6ae674a7e80d25a7f02f20af982e54b1948556a86ed` | `957b67418bd178f0a9b7e6ae674a7e80d25a7f02f20af982e54b1948556a86ed` | `0` | PASS |
| `convtimenet_classification post output` | `47a59b6a3128bfa5a273eb86bc690a6da53d9ba2dc6d29e2b4e923f3bdb2ddb8` | `47a59b6a3128bfa5a273eb86bc690a6da53d9ba2dc6d29e2b4e923f3bdb2ddb8` | `0` | PASS |
| `convtimenet_classification post loss` | `759840d928fb455dc9188a970fb253964c2037e441af3eb6a11e70a88d791307` | `759840d928fb455dc9188a970fb253964c2037e441af3eb6a11e70a88d791307` | `0` | PASS |
| `convtimenet_classification checkpoint_eval output` | `6c46303fc69eb59b09dfbd74ce1c0af808ceee553cb77eaac8970fae7aec21c2` | `6c46303fc69eb59b09dfbd74ce1c0af808ceee553cb77eaac8970fae7aec21c2` | `0` | PASS |
| `convtimenet_classification checkpoint_eval loss` | `926905cc4e5c595d0df07e11b505e4576b8582b2613e18b854a8d56696c8602e` | `926905cc4e5c595d0df07e11b505e4576b8582b2613e18b854a8d56696c8602e` | `0` | PASS |
| `convtimenet_classification gradients` | `7b557bb9d4168fc780bbe68ac8eae46128d1cef45a80fdadb68b56439e632ff9` | `7b557bb9d4168fc780bbe68ac8eae46128d1cef45a80fdadb68b56439e632ff9` | `n/a` | PASS |
| `convtimenet_classification checkpoint bytes` | `496d5905c448abc723b7b90fcd91dd2ffa88a8e24b96229270f84af4e50d4ba0` | `496d5905c448abc723b7b90fcd91dd2ffa88a8e24b96229270f84af4e50d4ba0` | `n/a` | PASS |
| `deeponet_forecasting initial_state state keys` | `e11c84c14001227a312d1106bd5920858fd034fa0b362b645106d5180ebe5d8b` | `e11c84c14001227a312d1106bd5920858fd034fa0b362b645106d5180ebe5d8b` | `n/a` | PASS |
| `deeponet_forecasting initial_state state shapes` | `4677f901215e779e68c180c35e69b55b052392192c71bcdd3ee77a33b528d6fc` | `4677f901215e779e68c180c35e69b55b052392192c71bcdd3ee77a33b528d6fc` | `n/a` | PASS |
| `deeponet_forecasting initial_state state values` | `99f29400164e980f5adfd129fd020a10097683805fc2d5b0f94a2c919aa3e112` | `99f29400164e980f5adfd129fd020a10097683805fc2d5b0f94a2c919aa3e112` | `0` | PASS |
| `deeponet_forecasting checkpoint_state state keys` | `e11c84c14001227a312d1106bd5920858fd034fa0b362b645106d5180ebe5d8b` | `e11c84c14001227a312d1106bd5920858fd034fa0b362b645106d5180ebe5d8b` | `n/a` | PASS |
| `deeponet_forecasting checkpoint_state state shapes` | `4677f901215e779e68c180c35e69b55b052392192c71bcdd3ee77a33b528d6fc` | `4677f901215e779e68c180c35e69b55b052392192c71bcdd3ee77a33b528d6fc` | `n/a` | PASS |
| `deeponet_forecasting checkpoint_state state values` | `dfcc02359fcba35462ccdc9d8c7784bb389963bc66f7f524113cb8bb910596be` | `dfcc02359fcba35462ccdc9d8c7784bb389963bc66f7f524113cb8bb910596be` | `0` | PASS |
| `deeponet_forecasting pre output` | `718c58f61a85ee02fe92ac1783a7675014a59f7148e391a5c393e96d39e7c6d2` | `718c58f61a85ee02fe92ac1783a7675014a59f7148e391a5c393e96d39e7c6d2` | `0` | PASS |
| `deeponet_forecasting pre loss` | `b422aa5a729d2ae42ea5229dd25a55b2e87fb5c6a042ed5acc892a6b1a19a0cc` | `b422aa5a729d2ae42ea5229dd25a55b2e87fb5c6a042ed5acc892a6b1a19a0cc` | `0` | PASS |
| `deeponet_forecasting post output` | `22a36b759d5533576c86d44a2f608e6894567ce5885a768191bb9614300a62b6` | `22a36b759d5533576c86d44a2f608e6894567ce5885a768191bb9614300a62b6` | `0` | PASS |
| `deeponet_forecasting post loss` | `31493c2883caf4e42c2fe1833819c15676f85347696bf96d9fa6af5b595105dd` | `31493c2883caf4e42c2fe1833819c15676f85347696bf96d9fa6af5b595105dd` | `0` | PASS |
| `deeponet_forecasting checkpoint_eval output` | `22a36b759d5533576c86d44a2f608e6894567ce5885a768191bb9614300a62b6` | `22a36b759d5533576c86d44a2f608e6894567ce5885a768191bb9614300a62b6` | `0` | PASS |
| `deeponet_forecasting checkpoint_eval loss` | `31493c2883caf4e42c2fe1833819c15676f85347696bf96d9fa6af5b595105dd` | `31493c2883caf4e42c2fe1833819c15676f85347696bf96d9fa6af5b595105dd` | `0` | PASS |
| `deeponet_forecasting gradients` | `071435f54224bdc5b302df2eaeb6d514d13a6eab6775c2c35515b95ca82d1f84` | `071435f54224bdc5b302df2eaeb6d514d13a6eab6775c2c35515b95ca82d1f84` | `n/a` | PASS |
| `deeponet_forecasting checkpoint bytes` | `2bad124c98fff8e32ff2fc0bafdb80d0013be0f3e07d988f26e11c2680942616` | `2bad124c98fff8e32ff2fc0bafdb80d0013be0f3e07d988f26e11c2680942616` | `n/a` | PASS |
| `patchtst_classification initial_state state keys` | `37c4a3f74ee9438f3135fab6930a254dec493b56e4603cb59b79f206cd991521` | `37c4a3f74ee9438f3135fab6930a254dec493b56e4603cb59b79f206cd991521` | `n/a` | PASS |
| `patchtst_classification initial_state state shapes` | `280295ae608e45b7530a98f9cb3b11eb5a1937e8bf46fd9dff7f73d282baaa9b` | `280295ae608e45b7530a98f9cb3b11eb5a1937e8bf46fd9dff7f73d282baaa9b` | `n/a` | PASS |
| `patchtst_classification initial_state state values` | `53625feb0bd39644458733f35e2b113d51d8604c87dd354cc9525c2dc2c70ef2` | `53625feb0bd39644458733f35e2b113d51d8604c87dd354cc9525c2dc2c70ef2` | `0` | PASS |
| `patchtst_classification checkpoint_state state keys` | `37c4a3f74ee9438f3135fab6930a254dec493b56e4603cb59b79f206cd991521` | `37c4a3f74ee9438f3135fab6930a254dec493b56e4603cb59b79f206cd991521` | `n/a` | PASS |
| `patchtst_classification checkpoint_state state shapes` | `280295ae608e45b7530a98f9cb3b11eb5a1937e8bf46fd9dff7f73d282baaa9b` | `280295ae608e45b7530a98f9cb3b11eb5a1937e8bf46fd9dff7f73d282baaa9b` | `n/a` | PASS |
| `patchtst_classification checkpoint_state state values` | `f82dbe2935272997e923fe7e6af54e8a0582976b352dd8fb2d14f165ab54650d` | `f82dbe2935272997e923fe7e6af54e8a0582976b352dd8fb2d14f165ab54650d` | `0` | PASS |
| `patchtst_classification pre output` | `b5b549b296e475ee54726df4a5c05d3258eb7d2f6028b3bc48838b914deb7815` | `b5b549b296e475ee54726df4a5c05d3258eb7d2f6028b3bc48838b914deb7815` | `0` | PASS |
| `patchtst_classification pre loss` | `4af82cade36e0d3be56e26b1c6f2f63151063865f5fbdbdc912d89c9da6b424d` | `4af82cade36e0d3be56e26b1c6f2f63151063865f5fbdbdc912d89c9da6b424d` | `0` | PASS |
| `patchtst_classification post output` | `a68f2ba7892e860ff7cc4b341de3fd3a3c13dc4bcb235864cb359f9b690ef3d2` | `a68f2ba7892e860ff7cc4b341de3fd3a3c13dc4bcb235864cb359f9b690ef3d2` | `0` | PASS |
| `patchtst_classification post loss` | `77d431e11167ca19d10fee504407b97f5beb0be6fed944be51cd9f984027d815` | `77d431e11167ca19d10fee504407b97f5beb0be6fed944be51cd9f984027d815` | `0` | PASS |
| `patchtst_classification checkpoint_eval output` | `4a6c9437538ef3b0a33414d48cf0bab049c4f96de691c057f207ecb30585f7e8` | `4a6c9437538ef3b0a33414d48cf0bab049c4f96de691c057f207ecb30585f7e8` | `0` | PASS |
| `patchtst_classification checkpoint_eval loss` | `c17905502f4fc612e0c1069ef087a94352e5a426b94be9c059354b8265319bed` | `c17905502f4fc612e0c1069ef087a94352e5a426b94be9c059354b8265319bed` | `0` | PASS |
| `patchtst_classification gradients` | `56cdd3ece63a82c9aab18fe1ea91002c83ad4e641e226f03b3d139e68d50edec` | `56cdd3ece63a82c9aab18fe1ea91002c83ad4e641e226f03b3d139e68d50edec` | `n/a` | PASS |
| `patchtst_classification checkpoint bytes` | `32a7653fa27f329c812219594f21d1c60b2ba6344514c8318eec2cc54f134fad` | `32a7653fa27f329c812219594f21d1c60b2ba6344514c8318eec2cc54f134fad` | `n/a` | PASS |
| `tcn_forecasting initial_state state keys` | `75d3a2fbe609474af9464be09c9a6c5f377fd308699a3446684cba3fb3387d73` | `75d3a2fbe609474af9464be09c9a6c5f377fd308699a3446684cba3fb3387d73` | `n/a` | PASS |
| `tcn_forecasting initial_state state shapes` | `a1317f8e488e617dac1e2f6d93f63833053ec0a313df9c6e584f2eb449613a3c` | `a1317f8e488e617dac1e2f6d93f63833053ec0a313df9c6e584f2eb449613a3c` | `n/a` | PASS |
| `tcn_forecasting initial_state state values` | `e6ed8188b0d86196ae0719c6cea5481ad43ed073844c7b95b35022ffdcbbdc16` | `e6ed8188b0d86196ae0719c6cea5481ad43ed073844c7b95b35022ffdcbbdc16` | `0` | PASS |
| `tcn_forecasting checkpoint_state state keys` | `75d3a2fbe609474af9464be09c9a6c5f377fd308699a3446684cba3fb3387d73` | `75d3a2fbe609474af9464be09c9a6c5f377fd308699a3446684cba3fb3387d73` | `n/a` | PASS |
| `tcn_forecasting checkpoint_state state shapes` | `a1317f8e488e617dac1e2f6d93f63833053ec0a313df9c6e584f2eb449613a3c` | `a1317f8e488e617dac1e2f6d93f63833053ec0a313df9c6e584f2eb449613a3c` | `n/a` | PASS |
| `tcn_forecasting checkpoint_state state values` | `cc3ef3030b1c0540f62308435c58add7f04ea0b5722f60bbb6910699f64f47fa` | `cc3ef3030b1c0540f62308435c58add7f04ea0b5722f60bbb6910699f64f47fa` | `0` | PASS |
| `tcn_forecasting pre output` | `1c1110502a0a9a03a960acc8bb170d813600017fdc4b483c94663d7df7d76787` | `1c1110502a0a9a03a960acc8bb170d813600017fdc4b483c94663d7df7d76787` | `0` | PASS |
| `tcn_forecasting pre loss` | `d3d3682b54883703885db1ef6c5837573eac551eee13f704a4f56757b5015b3b` | `d3d3682b54883703885db1ef6c5837573eac551eee13f704a4f56757b5015b3b` | `0` | PASS |
| `tcn_forecasting post output` | `e023f461871cd5a3dd4252984c06f6a08b96dbdfed46e8dc904f8635482baed7` | `e023f461871cd5a3dd4252984c06f6a08b96dbdfed46e8dc904f8635482baed7` | `0` | PASS |
| `tcn_forecasting post loss` | `5dedb72e45d10c9ce08652d5646a0f6cceafb22dde227893e08afdb955f3b203` | `5dedb72e45d10c9ce08652d5646a0f6cceafb22dde227893e08afdb955f3b203` | `0` | PASS |
| `tcn_forecasting checkpoint_eval output` | `d7832090db46c14c309129d130d09071a468f83bc2db627f85a63cedcf0c053f` | `d7832090db46c14c309129d130d09071a468f83bc2db627f85a63cedcf0c053f` | `0` | PASS |
| `tcn_forecasting checkpoint_eval loss` | `87e00d340264670fe3608531049000a9869139a5f4c6a2345bd37913c8a72a8d` | `87e00d340264670fe3608531049000a9869139a5f4c6a2345bd37913c8a72a8d` | `0` | PASS |
| `tcn_forecasting gradients` | `b7d90574825ea808c3027dabef49142d32d03e0f9443c859405a1adf33e0025e` | `b7d90574825ea808c3027dabef49142d32d03e0f9443c859405a1adf33e0025e` | `n/a` | PASS |
| `tcn_forecasting checkpoint bytes` | `80cb2fc4b5bf6adc620d63ff1e4b87ed37b6efb27ea1fc88200ff8ab46ef9558` | `80cb2fc4b5bf6adc620d63ff1e4b87ed37b6efb27ea1fc88200ff8ab46ef9558` | `n/a` | PASS |

## Output API, shape, dtype, labels, and optimizer summary

| Model path | Task | Output shape/dtype (A / B) | Predicted labels (A / B) | Optimizer |
|---|---|---|---|---|
| `lstm_classification` | `classification` | `[2, 4]/torch.float32` / `[2, 4]/torch.float32` | `[1, 2]` / `[1, 2]` | `torch.optim.adamw.AdamW` |
| `convtimenet_classification` | `classification` | `[2, 4]/torch.float32` / `[2, 4]/torch.float32` | `[1, 3]` / `[1, 3]` | `torch.optim.adamw.AdamW` |
| `deeponet_forecasting` | `forecasting` | `[2, 4]/torch.float32` / `[2, 4]/torch.float32` | `None` / `None` | `torch.optim.adamw.AdamW` |
| `patchtst_classification` | `classification` | `[2, 4]/torch.float32` / `[2, 4]/torch.float32` | `[3, 3]` / `[3, 3]` | `torch.optim.adamw.AdamW` |
| `tcn_forecasting` | `forecasting` | `[2, 4]/torch.float32` / `[2, 4]/torch.float32` | `None` / `None` | `torch.optim.adamw.AdamW` |

## Focused hosted-CPU import and smoke tests

This is not the full hosted partition and not an actual GitHub runner image baseline. It is the same focused, dataset-free node selection under both wheels.

| Measurement | A | B |
|---|---:|---:|
| Selected nodes | 27 | 27 |
| Passed nodes | 25 | 25 |
| Failed nodes | 2 | 2 |
| Skipped nodes | 0 | 0 |
| Collection errors | 0 | 0 |
| Selected-node manifest SHA256 | `bf1d092565965892fd279673cb8d52354522d16c084b7109235036a407856fbf` | `bf1d092565965892fd279673cb8d52354522d16c084b7109235036a407856fbf` |

- A failed node IDs: `['tests/test_packaging_imports.py::test_build_experiment_forwards_label_smoothing', 'tests/test_packaging_imports.py::test_patchtst_build_experiment_sanitizes_short_window_kwargs']`
- B failed node IDs: `['tests/test_packaging_imports.py::test_build_experiment_forwards_label_smoothing', 'tests/test_packaging_imports.py::test_patchtst_build_experiment_sanitizes_short_window_kwargs']`
- New B failed node IDs relative to A: `none`

## Checkpoint round-trip and cross-wheel reopen

Each model checkpoint contains the initial state, post-step model state, optimizer state, exact model kwargs, and fixed input/target. It was reopened in-arm, then loaded by the opposite wheel.

| Direction | Status | Outputs within 1e-7 | Labels identical |
|---|---|---|---|
| B loads A checkpoints | `ok` | `True` | `True` |
| A loads B checkpoints | `ok` | `True` | `True` |

## Acceptance decision

| Criterion | Result | Evidence |
|---|---|---|
| both arm measurements completed | **PASS** | A=ok; B=ok |
| semantic version remains 2.5.1 | **PASS** | A=2.5.1+cu124; B=2.5.1+cpu |
| CUDA disabled in both arms | **PASS** | CUDA_VISIBLE_DEVICES=''/'' |
| used API surface identical | **PASS** | 5710b1f6f28f921f798bbe34c50fbd01fd230baddcc141b1aaa1564617d4775b / 5710b1f6f28f921f798bbe34c50fbd01fd230baddcc141b1aaa1564617d4775b |
| non-torch pip freeze identical | **PASS** | SHA256=4f2eff1ba8b6578bef2e92f2f434151911c18a7006a69d10d7b6753cca80a3ba / 4f2eff1ba8b6578bef2e92f2f434151911c18a7006a69d10d7b6753cca80a3ba |
| tensor creation and serialization/reopen | **PASS** | max_abs=0 |
| identical model API/state schemas | **PASS** | keys, shapes, dtypes, output shapes |
| state values equivalent | **PASS** | checkpoint comparator status=ok |
| optimizer creation and one step | **PASS** | AdamW class/LR and step completion |
| predictions and losses within fixed threshold | **PASS** | float32 max-absolute threshold=1e-07 |
| predicted labels identical | **PASS** | all classification stages |
| checkpoint round-trip and A/B state comparison | **PASS** | in-arm reopen plus cross-arm schema/value check |
| focused hosted-CPU node set identical | **PASS** | A=27; B=27 |
| no new focused failed node IDs in B | **PASS** | none |
| focused collection has no errors | **PASS** | both arms |
| no missing CPU operator detected | **PASS** | model probes and focused pytest logs |
| cross-wheel checkpoint loading | **PASS** | A loads B and B loads A |

## Verdict — PASS

**PASS.** Under the fixed CPU-only instrument, changing only the PyTorch wheel build from `2.5.1+cu124` to `2.5.1+cpu` produced no acceptance-breaking API, state-schema, prediction, loss, label, optimizer-step, checkpoint, or focused-test difference. This authorizes only the later owner-controlled lock-pin step; it does not itself change a lock or workflow.

## Scope limits

- No CUDA kernel/backend equivalence was measured; both runs had `CUDA_VISIBLE_DEVICES=""`.
- MambaSL and FK-MAD numerical execution were excluded as required.
- No external dataset, `data/` path, M4 canary, training sweep, or full hosted suite was used.
- This result cannot be cited as model-quality, convergence, performance, throughput, or campaign-promotion evidence.
- The host is local, not a GitHub-hosted image; the hosted-image baseline remains a separate measurement.

## Raw generated artifacts

- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-A-focused-tests.json` — SHA256 `7c7143dd51ac1acc736b51573044b85a302bb3e87c31c25320c92714a5661da2`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-A-focused-tests.log` — SHA256 `0717e0af5fd4a3461f2951c652f124c9508dff56bc7ba323d83b1bdcfcc3b937`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-A-loads-B.json` — SHA256 `aba7df77d38463cfc45b2679627180c39527a06050452f3c23ec95b6398e5d21`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-A-loads-B.log` — SHA256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-A-measurement.log` — SHA256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-A-pip-freeze.txt` — SHA256 `d0e40dcb26673cb375c91baec12f9553583f312351316a8e0685ee5d2518e36c`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-A-raw.json` — SHA256 `1a0b5a74986606c2779ba74ab34291644259619b87aee762863e8df695f1d027`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-A-setup.log` — SHA256 `112a691793894e53531cedc201e3b4d6c9e4e24e3319e75ff5f22881f5bb1394`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-B-focused-tests.json` — SHA256 `17bd53f0dab538c38e118f59a90ab006011adb2d3bce9fea3675ee9e1a874bde`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-B-focused-tests.log` — SHA256 `55aa5bcf3bf816470b3f9ea52aca7f6be1fa702524e062039a7106ea61cee753`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-B-loads-A.json` — SHA256 `ccfbe138095ee36486b9ee0ab7226c101e4d94aedbda204e1891ac19de668a15`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-B-loads-A.log` — SHA256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-B-measurement.log` — SHA256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-B-pip-freeze.txt` — SHA256 `b452682251685bb8e06012d80c31cd1c6601ae84df787597a2be9a606474108c`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-B-raw.json` — SHA256 `ad3f71fee4ceaba6f2cc3894fa0c3850f887298987c0eb2a49b033ba84d068f8`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-B-setup.log` — SHA256 `41979cda73407d7ce45d24d3da9af0613c12b287091a2b18fa8c8cc09f4920a8`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-checkpoint-comparison.json` — SHA256 `1f1e6cd25a0fd14460bc8b49de8aec7e4ec9a1e3d1f7d5a7e8e09561a785a44e`
- `/home/samarone/rrv1/campaigns/evidence/phase6-environment/torch-cpu-bridge-checkpoint-comparison.log` — SHA256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
