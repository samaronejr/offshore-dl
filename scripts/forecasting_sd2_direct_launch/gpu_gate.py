"""Exercise the single CUDA device visible inside the science container."""

from __future__ import annotations

import sys


def main() -> int:
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA_UNAVAILABLE")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("CUDA_DEVICE_COUNT_NOT_ONE")
        tensor = torch.ones(1, device="cuda:0")
        torch.cuda.synchronize()
        if tensor.device.type != "cuda":
            raise RuntimeError("TENSOR_NOT_CUDA")
        print(f"GPU_GATE=passed {torch.cuda.get_device_name(0)}", flush=True)
    except (ImportError, RuntimeError) as exc:
        print(f"fsd2: GPU_GATE_FAILED {exc}", file=sys.stderr)
        return 70
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
