#!/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/bin/python
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True

import torch
import transformers

from offshore_dl.run_experiment import MODEL_REGISTRY
from offshore_dl.utils.reproducibility import set_global_seed


REPO = Path("/home/samarone/Documents/final_msc_prh-rrv1-main")
EXPECTED = {
    "transformers": "5.15.0",
    "input_sha256": "bec8275c380ceaab276bb100845c42404c1fa9f374128ff51356bb409eca6f64",
    "parameter_sha256": "99543c64f818c12e6e06142d390616039a960a4f4812e890b271a578862f5a31",
    "parameter_values_sha256": "56c92f51ac8fc931e9e7a61a8a3d4255189e75e44a50b2117ddb4c9f14ad0205",
    "forward_sha256": "269219fcb4190ce71bc4fc2e2026b648dc0635542b123680aab7dcc477e40143",
    "config_sha256": "41c4d1f7b313e518fa4c6a18246270878e88d999f18b70846e4e0b74d83101e8",
    "parameter_tensors": 37,
    "parameters": 4_885,
    "output_shape": (2, 5),
}
MODEL_KWARGS = {
    "task": "classification",
    "n_vars": 3,
    "window_size": 16,
    "patch_len": 4,
    "stride": 2,
    "d_model": 16,
    "n_heads": 4,
    "n_layers": 2,
    "d_ff": 32,
    "dropout": 0.0,
    "n_classes": 5,
    "horizon": 7,
    "lr": 0.0001,
    "weight_decay": 0.01,
}
EXPECTED_RESOLVED_CONFIG = {
    "num_input_channels": 3,
    "context_length": 16,
    "patch_length": 4,
    "patch_stride": 2,
    "d_model": 16,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "ffn_dim": 32,
    "dropout": 0.0,
    "head_dropout": 0.0,
    "prediction_length": 0,
    "num_targets": 5,
    "loss": "mse",
}


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_float32_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().cpu().to(torch.float32).contiguous().numpy().tobytes(order="C")


def parameter_hashes(model: torch.nn.Module) -> tuple[str, str, int, int]:
    identity_hasher = hashlib.sha256()
    value_hasher = hashlib.sha256()
    named_parameters = sorted(model.named_parameters(), key=lambda item: item[0])
    parameter_count = 0
    for name, parameter in named_parameters:
        values = tensor_float32_bytes(parameter)
        shape = json.dumps(list(parameter.shape), separators=(",", ":")).encode("utf-8")
        for payload in (name.encode("utf-8"), shape, values):
            identity_hasher.update(len(payload).to_bytes(8, "little"))
            identity_hasher.update(payload)
        value_hasher.update(values)
        parameter_count += parameter.numel()
    return (
        identity_hasher.hexdigest(),
        value_hasher.hexdigest(),
        len(named_parameters),
        parameter_count,
    )


def check(label: str, actual: object, expected: object) -> bool:
    passed = actual == expected
    print(f"CHECK {label}: {'PASS' if passed else 'FAIL'} (actual={actual!r}, expected={expected!r})")
    return passed


def main() -> int:
    script = Path(__file__).resolve()
    print("Phase 6 Transformers/PatchTST bridge canary regeneration")
    print(f"script={script}")
    print(f"script_sha256={sha256_file(script)}")
    print(f"repo={REPO}")
    print(f"git_head={subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()}")
    print(f"git_tree={subprocess.run(['git', 'rev-parse', 'HEAD^{tree}'], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()}")
    porcelain = subprocess.run(
        ["git", "status", "--porcelain=v1"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    print(f"git_porcelain_entries={len(porcelain)}")
    print(f"python_executable={sys.executable}")
    print(f"python={platform.python_version()}")
    print(f"platform={platform.platform()}")
    print(f"torch={torch.__version__}")
    print(f"transformers={transformers.__version__}")
    print(f"cublas_workspace_config={os.environ['CUBLAS_WORKSPACE_CONFIG']}")
    for relative in (
        "src/offshore_dl/run_experiment.py",
        "src/offshore_dl/models/patchtst.py",
        "src/offshore_dl/utils/reproducibility.py",
    ):
        print(f"source_sha256[{relative}]={sha256_file(REPO / relative)}")
    print("model_registry_key=patchtst")
    print("model_kwargs=" + json.dumps(MODEL_KWARGS, sort_keys=True, separators=(",", ":")))
    print("parameter_hash_encoding=name/shape/value each prefixed by uint64-little-endian byte length")

    registry_has_patchtst = "patchtst" in MODEL_REGISTRY
    if not registry_has_patchtst:
        print("RESULT transformers-bridge-canary: FAIL (patchtst absent from MODEL_REGISTRY)")
        return 1

    set_global_seed(42, strict=True)
    model = MODEL_REGISTRY["patchtst"](**MODEL_KWARGS).cpu().eval()
    registry_class = f"{model.__class__.__module__}.{model.__class__.__name__}"
    print(f"registry_class={registry_class}")

    parameter_sha256, parameter_values_sha256, tensor_count, parameter_count = (
        parameter_hashes(model)
    )
    sample = torch.linspace(-1, 1, steps=2 * 16 * 3, dtype=torch.float32).reshape(2, 16, 3)
    input_sha256 = sha256_bytes(tensor_float32_bytes(sample))
    with torch.no_grad():
        output = model(sample)
    output_bytes = tensor_float32_bytes(output)
    forward_sha256 = sha256_bytes(output_bytes)
    output_shape = tuple(output.shape)
    output_finite = bool(torch.isfinite(output).all().item())

    config = model.backbone.config.to_dict()
    config_bytes = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    config_sha256 = sha256_bytes(config_bytes)
    resolved_config = {key: config[key] for key in EXPECTED_RESOLVED_CONFIG}

    print(f"input_sha256={input_sha256}")
    print(f"parameter_tensors={tensor_count}")
    print(f"parameters={parameter_count}")
    print(f"parameter_name_shape_float32_sha256={parameter_sha256}")
    print(f"parameter_value_only_float32_sha256={parameter_values_sha256}")
    print(f"output_shape={list(output_shape)}")
    print(f"output_finite={output_finite}")
    print(f"forward_output_float32_sha256={forward_sha256}")
    print(f"first_eight_logits={output.detach().cpu().flatten()[:8].tolist()}")
    print(f"config_sha256={config_sha256}")
    print("resolved_config=" + json.dumps(resolved_config, sort_keys=True, separators=(",", ":")))

    checks = (
        check("transformers version", transformers.__version__, EXPECTED["transformers"]),
        check("registry contains patchtst", registry_has_patchtst, True),
        check(
            "registry class",
            registry_class,
            "offshore_dl.models.patchtst.PatchTSTModel",
        ),
        check("input SHA256", input_sha256, EXPECTED["input_sha256"]),
        check("parameter tensor count", tensor_count, EXPECTED["parameter_tensors"]),
        check("parameter count", parameter_count, EXPECTED["parameters"]),
        check("parameter name/shape/value SHA256", parameter_sha256, EXPECTED["parameter_sha256"]),
        check(
            "parameter value-only SHA256",
            parameter_values_sha256,
            EXPECTED["parameter_values_sha256"],
        ),
        check("forward output shape", output_shape, EXPECTED["output_shape"]),
        check("forward output finite", output_finite, True),
        check("forward output SHA256", forward_sha256, EXPECTED["forward_sha256"]),
        check("full config SHA256", config_sha256, EXPECTED["config_sha256"]),
        check("resolved project/HF config", resolved_config, EXPECTED_RESOLVED_CONFIG),
    )
    passed = all(checks)
    print(f"RESULT transformers-bridge-canary: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"RESULT transformers-bridge-canary: FAIL ({type(error).__name__}: {error})")
        raise
