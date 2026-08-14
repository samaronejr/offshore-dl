#!/home/samarone/Documents/final_msc_prh-rrv1-main/.venv/bin/python
from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path


EXPECTED = {
    "python": "3.11.14",
    "torch": "2.5.1+cu124",
    "torch_cuda": "12.4",
    "cudnn": 90100,
    "device": "NVIDIA GeForce RTX 3090",
    "capability": (8, 6),
    "mamba_ssm": "2.3.1",
    "causal_conv1d": "1.6.2.post1",
    "input_shape": (2, 16, 32),
    "output_shape": (2, 16, 32),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(label: str, actual: object, expected: object) -> bool:
    passed = actual == expected
    print(f"CHECK {label}: {'PASS' if passed else 'FAIL'} (actual={actual!r}, expected={expected!r})")
    return passed


def main() -> int:
    import torch
    from mamba_ssm import Mamba
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    import causal_conv1d

    script = Path(__file__).resolve()
    print("Phase 6 GPU/Mamba ABI probe")
    print(f"script={script}")
    print(f"script_sha256={sha256_file(script)}")
    print(f"python_executable={sys.executable}")
    print(f"python={platform.python_version()}")
    print(f"platform={platform.platform()}")
    print(f"torch={torch.__version__}")
    print(f"torch_cuda={torch.version.cuda}")
    print(f"cudnn={torch.backends.cudnn.version()}")
    print(f"mamba_ssm={importlib.metadata.version('mamba-ssm')}")
    print(f"causal_conv1d={importlib.metadata.version('causal-conv1d')}")
    print(f"causal_conv1d_module={Path(causal_conv1d.__file__).resolve()}")
    print(f"selective_scan_fn_module={selective_scan_fn.__module__}")
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    print(f"nvidia_driver={driver}")

    cuda_available = torch.cuda.is_available()
    print(f"cuda_available={cuda_available}")
    if not cuda_available:
        print("RESULT gpu-mamba-abi: FAIL (CUDA is unavailable)")
        return 1

    device = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print(f"device={device}")
    print(f"compute_capability={capability}")
    print("mamba_config=d_model=32,d_state=8,d_conv=4,expand=2")
    print(f"input_shape={EXPECTED['input_shape']}")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = Mamba(d_model=32, d_state=8, d_conv=4, expand=2).to("cuda").eval()
    generator = torch.Generator(device="cuda").manual_seed(42)
    sample = torch.randn(EXPECTED["input_shape"], device="cuda", generator=generator)
    with torch.no_grad():
        output = model(sample)
    torch.cuda.synchronize()
    output_shape = tuple(output.shape)
    output_finite = bool(torch.isfinite(output).all().item())
    print(f"output_shape={output_shape}")
    print(f"output_finite={output_finite}")

    checks = (
        check("python version", platform.python_version(), EXPECTED["python"]),
        check("torch version", torch.__version__, EXPECTED["torch"]),
        check("torch CUDA version", torch.version.cuda, EXPECTED["torch_cuda"]),
        check("cuDNN version", torch.backends.cudnn.version(), EXPECTED["cudnn"]),
        check("CUDA available", cuda_available, True),
        check("GPU device", device, EXPECTED["device"]),
        check("compute capability", capability, EXPECTED["capability"]),
        check(
            "mamba-ssm version",
            importlib.metadata.version("mamba-ssm"),
            EXPECTED["mamba_ssm"],
        ),
        check(
            "causal-conv1d version",
            importlib.metadata.version("causal-conv1d"),
            EXPECTED["causal_conv1d"],
        ),
        check("Mamba CUDA output shape", output_shape, EXPECTED["output_shape"]),
        check("Mamba CUDA output finite", output_finite, True),
    )
    passed = all(checks)
    print(f"RESULT gpu-mamba-abi: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"RESULT gpu-mamba-abi: FAIL ({type(error).__name__}: {error})")
        raise
