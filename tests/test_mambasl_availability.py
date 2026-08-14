from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT_PREFIX = "MAMBASL_AVAILABILITY="


def _isolated_availability(missing_dependency: str | None) -> dict[str, object]:
    script = textwrap.dedent(
        f"""
        import builtins
        import importlib
        import json
        import sys
        from types import ModuleType

        missing_dependency = {missing_dependency!r}

        def constructor_repeat(tensor, pattern, **axes_lengths):
            if pattern != "n -> d n" or set(axes_lengths) != {{"d"}}:
                raise AssertionError(f"unsupported constructor-only repeat pattern: {{pattern}}")
            return tensor.unsqueeze(0).repeat(axes_lengths["d"], 1)

        def gpu_mamba_lane_only(*_args, **_kwargs):
            raise RuntimeError("real MambaSL execution belongs in the GPU/Mamba test lane")

        if missing_dependency != "einops":
            einops_stub = ModuleType("einops")
            einops_stub.rearrange = gpu_mamba_lane_only
            einops_stub.repeat = constructor_repeat
            sys.modules["einops"] = einops_stub

        if missing_dependency != "mamba_ssm":
            mamba_stub = ModuleType("mamba_ssm")
            ops_stub = ModuleType("mamba_ssm.ops")
            scan_stub = ModuleType("mamba_ssm.ops.selective_scan_interface")
            scan_stub.selective_scan_fn = gpu_mamba_lane_only
            mamba_stub.ops = ops_stub
            ops_stub.selective_scan_interface = scan_stub
            sys.modules["mamba_ssm"] = mamba_stub
            sys.modules["mamba_ssm.ops"] = ops_stub
            sys.modules["mamba_ssm.ops.selective_scan_interface"] = scan_stub

        original_import = builtins.__import__

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            if missing_dependency is not None and (
                name == missing_dependency or name.startswith(f"{{missing_dependency}}.")
            ):
                raise ModuleNotFoundError(
                    f"simulated missing {{missing_dependency}}",
                    name=missing_dependency,
                )
            return original_import(name, globals, locals, fromlist, level)

        builtins.__import__ = guarded_import
        dependency_error = None
        try:
            importlib.import_module("offshore_dl.models.mambasl")
        except Exception as error:
            dependency_error = {{
                "type": type(error).__name__,
                "message": str(error),
            }}

        models = importlib.import_module("offshore_dl.models")
        run_experiment = importlib.import_module("offshore_dl.run_experiment")
        constructed = False
        class_labels = None
        execution_error = None
        if "mambasl" in run_experiment.MODEL_REGISTRY:
            model = run_experiment.MODEL_REGISTRY["mambasl"](
                task="classification",
                n_vars=3,
                d_model=8,
                d_state=4,
                d_ff=8,
                n_heads=1,
                n_classes=3,
                window_size=6,
            )
            constructed = True
            class_labels = list(model.class_labels)
            try:
                import torch
                model.forward(torch.randn(1, 6, 3))
            except Exception as error:
                execution_error = {{
                    "type": type(error).__name__,
                    "message": str(error),
                }}
        result = {{
            "class_labels": class_labels,
            "constructed": constructed,
            "dependency_error": dependency_error,
            "execution_error": execution_error,
            "exported": "MambaSLModel" in models.__all__,
            "registered": "mambasl" in run_experiment.MODEL_REGISTRY,
        }}
        print({RESULT_PREFIX!r} + json.dumps(result, sort_keys=True))
        """
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src"
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    result_line = next(
        line for line in completed.stdout.splitlines() if line.startswith(RESULT_PREFIX)
    )
    return json.loads(result_line.removeprefix(RESULT_PREFIX))


def test_missing_einops_fails_closed_with_actionable_dependency_error() -> None:
    result = _isolated_availability("einops")

    assert result["registered"] is False
    assert result["exported"] is False
    error = result["dependency_error"]
    assert isinstance(error, dict)
    assert error["type"] == "ImportError"
    assert error["type"] != "NameError"
    message = str(error["message"])
    assert "einops" in message
    assert "mamba-ssm" in message
    assert "offshore-dl[mamba]" in message


def test_missing_mamba_ssm_fails_closed_with_actionable_dependency_error() -> None:
    result = _isolated_availability("mamba_ssm")

    assert result["registered"] is False
    assert result["exported"] is False
    error = result["dependency_error"]
    assert isinstance(error, dict)
    assert error["type"] == "ImportError"
    assert error["type"] != "NameError"
    message = str(error["message"])
    assert "einops" in message
    assert "mamba-ssm" in message
    assert "offshore-dl[mamba]" in message


def test_controlled_stubs_allow_construction_but_reserve_execution_for_gpu_lane() -> None:
    result = _isolated_availability(None)

    assert result["dependency_error"] is None
    assert result["registered"] is True
    assert result["exported"] is True
    assert result["constructed"] is True
    assert result["class_labels"] == [0, 1, 2]
    execution_error = result["execution_error"]
    assert isinstance(execution_error, dict)
    assert execution_error["type"] == "RuntimeError"
    assert "GPU/Mamba test lane" in str(execution_error["message"])
