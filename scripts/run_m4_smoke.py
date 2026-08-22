#!/usr/bin/env python3
"""Run one bounded, mechanics-only M4 functional smoke cell."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

import joblib
import numpy as np
import torch
from torch.nn import functional

from offshore_dl.campaigns import CampaignManifest
from offshore_dl.campaigns.receipt_v3 import ReceiptV3Error, validate_v3_sections
from offshore_dl.data.smoke_slice import (
    SmokeExample,
    SmokeSliceResult,
    cdf_examples,
    forecasting_examples,
    three_w_examples,
)
from offshore_dl.utils.reproducibility import set_global_seed


class SmokeEntrypointError(Exception):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


@dataclass(frozen=True)
class SupervisionResult:
    pgid: int
    exit_code: int | None
    timed_out: bool


CORE_HASH_MANIFEST_SCHEMA = "offshore_dl.functional_smoke_core_hash_manifest"
CORE_HASH_MANIFEST_SCHEMA_VERSION = 1
_CORE_FIXED_RELPATHS = frozenset(
    {
        "logs/execution.jsonl",
        "metadata/environment.json",
        "receipts/execution.json",
    }
)
_CORE_EXCLUDED_RELPATHS = frozenset(
    {
        "core-hash-manifest.json",
        "receipts/validator.json",
        "receipts/smoke-validator-detail.json",
        "receipts/attestation.json",
    }
)


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _normalize_bundle_relpath(value: object, *, context: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\x00" in value
        or "\\" in value
    ):
        raise SmokeEntrypointError("smoke_bundle_refused", f"{context} is invalid")
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or relative.as_posix() != value
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise SmokeEntrypointError("smoke_bundle_refused", f"{context} is invalid")
    return relative.as_posix()


def smoke_bundle_layout(artifact_relpath: str, checkpoint_name: str) -> dict[str, str]:
    artifact = _normalize_bundle_relpath(
        artifact_relpath, context="artifact relative path"
    )
    if artifact.startswith("artifacts/"):
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "artifact relative path repeats artifacts/"
        )
    if checkpoint_name not in {"model.pt", "model.joblib"}:
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "checkpoint name is unsupported"
        )
    result = f"artifacts/{artifact}"
    checkpoint = f"artifacts/{checkpoint_name}"
    if result == checkpoint:
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "result and checkpoint paths collide"
        )
    return {
        "result": result,
        "checkpoint": checkpoint,
        "execution_log": "logs/execution.jsonl",
        "environment": "metadata/environment.json",
        "execution_receipt": "receipts/execution.json",
        "validator_receipt": "receipts/validator.json",
        "attestation": "receipts/attestation.json",
        "core_manifest": "core-hash-manifest.json",
    }


def _expected_core_relpaths(layout: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(
        layout[key]
        for key in (
            "result",
            "checkpoint",
            "execution_log",
            "environment",
            "execution_receipt",
        )
    )


def write_smoke_bundle_records(
    attempt_root: Path,
    *,
    execution_record: Mapping[str, object],
    environment_record: Mapping[str, object],
) -> tuple[Path, Path]:
    if not execution_record or not environment_record:
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "bundle records must be nonempty"
        )
    root = attempt_root.resolve(strict=False)
    log_path = root / "logs" / "execution.jsonl"
    environment_path = root / "metadata" / "environment.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_bytes(_canonical_json_bytes(dict(execution_record)))
    environment_path.write_bytes(_canonical_json_bytes(dict(environment_record)))
    return log_path, environment_path


def _validate_core_relpaths(core_relpaths: Sequence[str]) -> tuple[str, ...]:
    if isinstance(core_relpaths, (str, bytes)):
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "core paths must be a sequence"
        )
    normalized = tuple(
        _normalize_bundle_relpath(path, context="core path") for path in core_relpaths
    )
    if len(normalized) != len(set(normalized)):
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "core paths contain duplicates"
        )
    supplied = set(normalized)
    excluded = supplied & _CORE_EXCLUDED_RELPATHS
    if excluded:
        raise SmokeEntrypointError(
            "smoke_bundle_refused",
            "core paths contain excluded entries: " + ",".join(sorted(excluded)),
        )
    if not _CORE_FIXED_RELPATHS.issubset(supplied):
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "core paths omit required entries"
        )
    artifact_paths = supplied - _CORE_FIXED_RELPATHS
    checkpoints = artifact_paths & {
        "artifacts/model.pt",
        "artifacts/model.joblib",
    }
    result_paths = artifact_paths - checkpoints
    result_path = next(iter(result_paths), None)
    if (
        len(normalized) != 5
        or len(checkpoints) != 1
        or len(result_paths) != 1
        or result_path is None
        or not result_path.startswith("artifacts/")
        or not result_path.endswith(".json")
    ):
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "core paths contain unsupported entries"
        )
    return normalized


def write_core_hash_manifest(
    attempt_root: Path, core_relpaths: Sequence[str]
) -> Path:
    root = attempt_root.resolve(strict=False)
    relpaths = _validate_core_relpaths(core_relpaths)
    files: dict[str, dict[str, object]] = {}
    for relpath in sorted(relpaths):
        relative = PurePosixPath(relpath)
        path = (root / Path(*relative.parts)).resolve(strict=False)
        if not path.is_relative_to(root):
            raise SmokeEntrypointError(
                "smoke_bundle_refused", f"core path escapes attempt root: {relpath}"
            )
        try:
            content = path.read_bytes()
        except OSError as error:
            raise SmokeEntrypointError(
                "smoke_bundle_refused", f"core path is absent: {relpath}"
            ) from error
        if not content:
            raise SmokeEntrypointError(
                "smoke_bundle_refused", f"core path is empty: {relpath}"
            )
        files[relpath] = {
            "sha256": "sha256:" + hashlib.sha256(content).hexdigest(),
            "byte_count": len(content),
        }
    payload = {
        "schema": CORE_HASH_MANIFEST_SCHEMA,
        "schema_version": CORE_HASH_MANIFEST_SCHEMA_VERSION,
        "artifact_purpose": "functional_smoke_test_only",
        "claim_eligible": False,
        "claim_grade": False,
        "files": files,
    }
    manifest_path = root / "core-hash-manifest.json"
    manifest_path.write_bytes(_canonical_json_bytes(payload))
    return manifest_path


def finalize_smoke_bundle(
    attempt_root: Path,
    *,
    artifact_relpath: str,
    checkpoint_name: str,
    finish_and_validate_receipt: Callable[[], object],
) -> Path:
    layout = smoke_bundle_layout(artifact_relpath, checkpoint_name)
    finish_and_validate_receipt()
    return write_core_hash_manifest(attempt_root, _expected_core_relpaths(layout))


class _ModelConstructor(Protocol):
    def __call__(self, **kwargs: Any) -> torch.nn.Module: ...


class _CountingFakeNeural(torch.nn.Module):
    def __init__(self, *, task: str, horizon: int = 7, n_classes: int = 10, **_: Any) -> None:
        super().__init__()
        self.task = task
        self.horizon = horizon
        self.n_classes = n_classes
        self.scale = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.task == "classification":
            score = inputs.mean(dim=(1, 2), keepdim=False) * self.scale
            return score.unsqueeze(1).repeat(1, self.n_classes)
        if self.task == "forecasting":
            score = inputs.mean(dim=(1, 2), keepdim=False) * self.scale
            return score.unsqueeze(1).repeat(1, self.horizon)
        return inputs * self.scale


class _CountingFakeEstimator:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.classes_: np.ndarray[Any, np.dtype[np.int64]] | None = None

    def fit(self, inputs: np.ndarray[Any, Any], labels: np.ndarray[Any, Any]) -> _CountingFakeEstimator:
        if len(inputs) != len(labels):
            raise ValueError("input and label counts differ")
        self.classes_ = np.unique(labels).astype(np.int64, copy=False)
        return self

    def predict(self, inputs: np.ndarray[Any, Any]) -> np.ndarray[Any, np.dtype[np.int64]]:
        if self.classes_ is None or len(self.classes_) == 0:
            raise ValueError("estimator is not fitted")
        return np.resize(self.classes_, len(inputs)).astype(np.int64, copy=False)

    def predict_proba(self, inputs: np.ndarray[Any, Any]) -> np.ndarray[Any, np.dtype[np.float64]]:
        if self.classes_ is None or len(self.classes_) == 0:
            raise ValueError("estimator is not fitted")
        return np.full(
            (len(inputs), len(self.classes_)),
            1.0 / len(self.classes_),
            dtype=np.float64,
        )


def _supervised_child(
    target: Any,
    args: tuple[Any, ...],
    group_sender: Any,
) -> None:
    os.setsid()
    group_sender.send(os.getpgrp())
    group_sender.close()
    target(*args)


def _terminate_process_group(pgid: int) -> None:
    for requested_signal in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, requested_signal)
        except ProcessLookupError:
            pass
        time.sleep(0.1)


def _supervise(
    target: Any,
    args: tuple[Any, ...],
    *,
    timeout_seconds: float,
) -> SupervisionResult:
    context = multiprocessing.get_context("fork")
    group_receiver, group_sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_supervised_child,
        args=(target, args, group_sender),
    )
    process.start()
    group_sender.close()
    if not group_receiver.poll(5.0):
        process.terminate()
        process.join(2.0)
        raise SmokeEntrypointError(
            "failed_execution", "child did not establish a process group"
        )
    pgid = int(group_receiver.recv())
    group_receiver.close()
    process.join(timeout_seconds)
    timed_out = process.is_alive()
    if timed_out:
        _terminate_process_group(pgid)
        process.join(2.0)
    return SupervisionResult(
        pgid=pgid,
        exit_code=process.exitcode,
        timed_out=timed_out,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir")
    parser.add_argument("--cell-id")
    parser.add_argument("--attempt-id")
    parser.add_argument("--results-root")
    parser.add_argument("--spec")
    parser.add_argument("--out")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument(
        "--model-factory", required=True, choices=("default", "fake")
    )
    return parser


def _require_authority_mode(args: argparse.Namespace) -> None:
    required = ("campaign_dir", "cell_id", "attempt_id", "results_root")
    if any(getattr(args, field) is None for field in required):
        raise SmokeEntrypointError(
            "smoke_gate_refused", "default factory requires authority mode"
        )
    if args.spec is not None or args.out is not None:
        raise SmokeEntrypointError(
            "smoke_gate_refused", "authority and test modes are mutually exclusive"
        )


def _load_authority(
    args: argparse.Namespace,
) -> tuple[CampaignManifest, dict[str, Any], dict[str, Any]]:
    _require_authority_mode(args)
    authority = CampaignManifest.load(args.campaign_dir)
    manifest = authority.manifest()
    header = manifest.get("header")
    if not isinstance(header, dict):
        raise SmokeEntrypointError("smoke_gate_refused", "manifest header is invalid")
    attempt = authority.attempt(args.attempt_id)
    if attempt.get("cell_id") != args.cell_id:
        raise SmokeEntrypointError(
            "smoke_gate_refused", "requested cell and attempt do not match"
        )
    requested_root = Path(args.results_root).resolve(strict=False)
    if requested_root != authority.results_root:
        raise SmokeEntrypointError(
            "smoke_gate_refused", "results root differs from manifest authority"
        )
    return authority, header, attempt


def _git_object(expression: str) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", expression],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if completed.returncode != 0:
        raise SmokeEntrypointError(
            "smoke_gate_refused", f"cannot measure checkout identity: {expression}"
        )
    return completed.stdout.strip()


def _read_json_object(path: Path, refusal_code: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SmokeEntrypointError(refusal_code, f"cannot read {path}") from error
    if not isinstance(payload, dict):
        raise SmokeEntrypointError(refusal_code, f"expected JSON object at {path}")
    return payload


def _runtime_gate(
    authority: CampaignManifest,
    header: Mapping[str, Any],
    attempt: Mapping[str, Any],
) -> None:
    receipt_relpath = attempt.get("execution_receipt_path")
    if not isinstance(receipt_relpath, str):
        raise SmokeEntrypointError(
            "smoke_gate_refused", "attempt has no execution receipt path"
        )
    receipt = _read_json_object(
        authority.results_root / receipt_relpath, "smoke_gate_refused"
    )
    required_equal = {
        "receipt_schema_version": 3,
        "venue": "gcp",
        "manifest_hash": authority.content_hash,
        "cell_id": attempt.get("cell_id"),
        "attempt_id": attempt.get("attempt_id"),
        "environment_contract_sha256": header.get("environment_contract_sha256"),
        "source_commit": header.get("source_commit"),
        "repository_tree_hash": header.get("repository_tree_hash"),
        "worktree_status_clean": True,
        "finished_utc": None,
        "exit_code": None,
        "environment_contract_matches": True,
        "execution_identity_matches": True,
    }
    differences = [
        field for field, expected in required_equal.items() if receipt.get(field) != expected
    ]
    if differences:
        raise SmokeEntrypointError(
            "smoke_gate_refused",
            "start receipt differs from authority: " + ",".join(sorted(differences)),
        )
    try:
        validate_v3_sections(receipt)
    except ReceiptV3Error as error:
        raise SmokeEntrypointError(
            "smoke_gate_refused", "schema-v3 start receipt is invalid"
        ) from error

    execution_contract = header.get("execution_contract")
    expected_identity = receipt.get("expected_execution_identity")
    if not isinstance(execution_contract, dict) or not isinstance(expected_identity, dict):
        raise SmokeEntrypointError(
            "smoke_gate_refused", "execution contract binding is absent"
        )
    if any(execution_contract.get(field) != value for field, value in expected_identity.items()):
        raise SmokeEntrypointError(
            "smoke_gate_refused", "execution contract binding differs from manifest"
        )
    if (
        receipt.get("source_commit") != _git_object("HEAD")
        or receipt.get("repository_tree_hash") != _git_object("HEAD^{tree}")
    ):
        raise SmokeEntrypointError(
            "smoke_gate_refused", "receipt source identity differs from checkout"
        )


def _load_test_spec(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    if args.spec is None or args.out is None:
        raise SmokeEntrypointError(
            "smoke_spec_refused", "test mode requires --spec and --out"
        )
    if any(
        getattr(args, field) is not None
        for field in ("campaign_dir", "cell_id", "attempt_id", "results_root")
    ):
        raise SmokeEntrypointError(
            "smoke_spec_refused", "authority and test modes are mutually exclusive"
        )
    payload = _read_json_object(Path(args.spec), "smoke_spec_refused")
    header = payload.get("header")
    cell = payload.get("cell")
    if not isinstance(header, dict) or not isinstance(cell, dict):
        raise SmokeEntrypointError(
            "smoke_spec_refused", "test spec requires header and cell objects"
        )
    return header, cell


def _bind_dataset_root(dataset_root: str, cell: Mapping[str, Any]) -> Path:
    root = Path(dataset_root).resolve(strict=False)
    fingerprint_path = root / "processed_dataset_fingerprint.txt"
    try:
        observed = fingerprint_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise SmokeEntrypointError(
            "smoke_dataset_root_refused", f"cannot read {fingerprint_path}"
        ) from error
    expected = cell.get("dataset_fingerprint")
    if not isinstance(expected, str) or observed != expected:
        raise SmokeEntrypointError(
            "smoke_dataset_root_refused",
            "dataset root fingerprint differs from the manifest cell",
        )
    return root


def _slice_cell(dataset_root: Path, cell: Mapping[str, Any]) -> SmokeSliceResult:
    budget = cell.get("smoke_budget")
    if not isinstance(budget, dict):
        raise SmokeEntrypointError("failed_execution", "smoke budget is absent")
    sample_cap = budget.get("sample_cap")
    expected_fingerprint = budget.get("slice_fingerprint")
    if not isinstance(sample_cap, int) or not isinstance(expected_fingerprint, str):
        raise SmokeEntrypointError("failed_execution", "smoke budget is invalid")
    dataset = cell.get("dataset")
    if dataset == "3w":
        return three_w_examples(
            dataset_root,
            sample_cap,
            expected_fingerprint=expected_fingerprint,
        )
    if dataset == "cdf":
        return cdf_examples(
            dataset_root,
            sample_cap,
            expected_fingerprint=expected_fingerprint,
        )
    if cell.get("task") == "forecasting":
        return forecasting_examples(
            dataset_root,
            sample_cap,
            str(cell.get("well_mode")),
            cell.get("selected_well") if isinstance(cell.get("selected_well"), str) else None,
            expected_fingerprint=expected_fingerprint,
        )
    raise SmokeEntrypointError(
        "failed_execution", f"unsupported smoke dataset: {dataset!r}"
    )


def _neural_constructor_kwargs(
    cell: Mapping[str, Any], example: SmokeExample
) -> dict[str, Any]:
    task = str(cell.get("task"))
    model = str(cell.get("model"))
    common: dict[str, Any] = {
        "task": task,
        "n_vars": int(example.inputs.shape[-1]),
        "n_classes": 10,
        "lr": 0.001,
        "weight_decay": 0.0,
    }
    if model == "convtimenet":
        return {
            **common,
            "d_model": 8,
            "d_ff": 16,
            "patch_size": 8,
            "patch_stride": 4,
            "dw_ks": [7],
            "dropout": 0.0,
            "pooling_tp": "mean",
            "fc_dropout": 0.0,
            "window_size": int(example.inputs.shape[0]),
        }
    return {
        **common,
        "hidden_size": 8,
        "num_layers": 1,
        "dropout": 0.0,
        "bidirectional": False,
        "horizon": int(cell.get("horizon") or 7),
        "window_size": int(example.inputs.shape[0]),
    }


def _loss_for_example(
    cell: Mapping[str, Any], output: torch.Tensor, inputs: torch.Tensor, example: SmokeExample
) -> torch.Tensor:
    task = cell.get("task")
    if task == "classification":
        if example.label is None:
            raise SmokeEntrypointError("failed_execution", "classification label is absent")
        labels = torch.tensor([example.label], dtype=torch.long)
        return functional.cross_entropy(output, labels)
    if task == "forecasting":
        if example.targets is None:
            raise SmokeEntrypointError("failed_execution", "forecast target is absent")
        targets = torch.from_numpy(np.asarray(example.targets)).unsqueeze(0)
        return functional.mse_loss(output, targets)
    targets = inputs if example.targets is None else torch.from_numpy(example.targets).unsqueeze(0)
    return functional.mse_loss(output, targets)


def _check_inference_shape(
    cell: Mapping[str, Any], output: torch.Tensor, inputs: torch.Tensor
) -> None:
    task = cell.get("task")
    if task == "classification":
        expected = (inputs.shape[0], 10)
    elif task == "forecasting":
        expected = (inputs.shape[0], int(cell.get("horizon") or 7))
    else:
        expected = tuple(inputs.shape)
    if tuple(output.shape) != expected:
        raise SmokeEntrypointError(
            "failed_execution",
            f"inference shape mismatch: expected={expected} actual={tuple(output.shape)}",
        )


def _run_neural(
    cell: Mapping[str, Any],
    sliced: SmokeSliceResult,
    constructor: _ModelConstructor,
    artifacts_dir: Path,
) -> dict[str, Any]:
    budget = cell["smoke_budget"]
    assert isinstance(budget, dict)
    if not sliced.examples:
        raise SmokeEntrypointError("failed_execution", "smoke slice is empty")
    max_epochs = int(budget["max_epochs"])
    max_batches = int(budget["max_batches_per_epoch"])
    if len(sliced.examples) < max_batches:
        raise SmokeEntrypointError(
            "failed_execution", "smoke slice cannot satisfy the neural batch cap"
        )
    constructor_kwargs = _neural_constructor_kwargs(cell, sliced.examples[0])
    set_global_seed(42)
    model = constructor(**constructor_kwargs)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    optimizer_steps = 0
    model.train()
    for _epoch in range(max_epochs):
        for example in sliced.examples[:max_batches]:
            inputs = torch.from_numpy(example.inputs).unsqueeze(0)
            optimizer.zero_grad(set_to_none=True)
            output = model(inputs)
            loss = _loss_for_example(cell, output, inputs, example)
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise SmokeEntrypointError("failed_execution", "loss is not finite scalar")
            loss.backward()
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            if not gradients or any(not torch.isfinite(gradient).all() for gradient in gradients):
                raise SmokeEntrypointError("failed_execution", "gradient is not finite")
            optimizer.step()
            optimizer_steps += 1
    model.eval()
    inference_inputs = torch.from_numpy(sliced.examples[0].inputs).unsqueeze(0)
    with torch.no_grad():
        inference_output = model(inference_inputs)
    _check_inference_shape(cell, inference_output, inference_inputs)
    torch.save(model.state_dict(), artifacts_dir / "model.pt")
    return {
        "rows_consumed": max_batches,
        "optimizer_steps": optimizer_steps,
        "epochs": max_epochs,
        "batches": optimizer_steps,
        "constructor_kwargs": constructor_kwargs,
    }


def _run_estimator(
    cell: Mapping[str, Any],
    sliced: SmokeSliceResult,
    constructor: Any,
    artifacts_dir: Path,
) -> dict[str, Any]:
    budget = cell["smoke_budget"]
    assert isinstance(budget, dict)
    if not sliced.examples or any(example.label is None for example in sliced.examples):
        raise SmokeEntrypointError(
            "failed_execution", "estimator slice requires labeled examples"
        )
    inputs = np.stack([example.inputs.reshape(-1) for example in sliced.examples])
    labels = np.asarray([example.label for example in sliced.examples], dtype=np.int64)
    kwargs = {
        "n_estimators": int(budget["estimator_cap"]),
        "max_depth": int(budget["estimator_max_depth"]),
        "n_jobs": 1,
        "random_state": 42,
    }
    estimator = constructor(**kwargs)
    estimator.fit(inputs, labels)
    predictions = np.asarray(estimator.predict(inputs))
    probabilities = np.asarray(estimator.predict_proba(inputs))
    expected_predictions = (len(inputs),)
    expected_probabilities = (len(inputs), len(np.unique(labels)))
    if predictions.shape != expected_predictions or probabilities.shape != expected_probabilities:
        raise SmokeEntrypointError("failed_execution", "estimator prediction shape mismatch")
    joblib.dump(estimator, artifacts_dir / "model.joblib")
    return {
        "rows_consumed": len(inputs),
        "optimizer_steps": 0,
        "epochs": 0,
        "batches": 0,
        "rf_kwargs": kwargs,
        "predict_shape": list(predictions.shape),
        "predict_proba_shape": list(probabilities.shape),
    }


def _artifact_path(base: Path, artifact_relpath: object) -> Path:
    if not isinstance(artifact_relpath, str):
        raise SmokeEntrypointError("failed_execution", "artifact path is absent")
    relative = PurePosixPath(artifact_relpath)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise SmokeEntrypointError("failed_execution", "artifact path is not relative")
    return base / "artifacts" / Path(*relative.parts)


def _resolve_model(name: str) -> Any:
    if name == "lstm":
        from offshore_dl.models.lstm import LSTMModel

        return LSTMModel
    if name == "convtimenet":
        from offshore_dl.models.convtimenet import ConvTimeNetModel

        return ConvTimeNetModel
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier
    raise SmokeEntrypointError(
        "smoke_model_unsupported", f"unsupported smoke model: {name}"
    )


def _execute_cell(
    *,
    cell: Mapping[str, Any],
    sliced: SmokeSliceResult,
    output_base: Path,
    model_factory: str,
) -> Path:
    budget = cell.get("smoke_budget")
    if not isinstance(budget, dict):
        raise SmokeEntrypointError("failed_execution", "smoke budget is absent")
    sample_cap = budget.get("sample_cap")
    if not isinstance(sample_cap, int):
        raise SmokeEntrypointError("failed_execution", "sample cap is invalid")
    if sliced.example_count > sample_cap:
        raise SmokeEntrypointError("smoke_slice_refused", "slice exceeds sample cap")
    artifacts_dir = output_base / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_name = str(cell.get("model"))
    resolved_constructor = (
        _resolve_model(model_name) if model_factory == "default" else None
    )
    if cell.get("model") == "random_forest":
        constructor = (
            _CountingFakeEstimator
            if model_factory == "fake"
            else resolved_constructor
        )
        if constructor is None:
            raise SmokeEntrypointError("failed_execution", "model resolver returned no symbol")
        mechanics = _run_estimator(
            cell, sliced, constructor, artifacts_dir
        )
    else:
        constructor = (
            _CountingFakeNeural if model_factory == "fake" else resolved_constructor
        )
        if constructor is None:
            raise SmokeEntrypointError("failed_execution", "model resolver returned no symbol")
        mechanics = _run_neural(cell, sliced, constructor, artifacts_dir)
    result_path = _artifact_path(output_base, cell.get("artifact_relpath"))
    result_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "artifact_purpose": "functional_smoke_test_only",
        "claim_eligible": False,
        "claim_grade": False,
        "cell_id": cell.get("cell_id"),
        "model": cell.get("model"),
        "dataset": cell.get("dataset"),
        "slice_fingerprint": sliced.slice_fingerprint,
        "dataset_fingerprint": sliced.dataset_fingerprint,
        "adapter_rule_id": sliced.adapter_rule_id,
        **mechanics,
    }
    result_path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    checkpoint_name = (
        "model.joblib" if cell.get("model") == "random_forest" else "model.pt"
    )
    layout = smoke_bundle_layout(str(cell.get("artifact_relpath")), checkpoint_name)
    write_smoke_bundle_records(
        output_base,
        execution_record={
            "event": "entrypoint_outputs_complete",
            "artifact_purpose": "functional_smoke_test_only",
            "cell_id": cell.get("cell_id"),
            "result_relpath": layout["result"],
            "checkpoint_relpath": layout["checkpoint"],
        },
        environment_record={
            "python_version": sys.version.split()[0],
            "torch_version": str(torch.__version__),
        },
    )
    return result_path


def _run_child_cell(
    dataset_root: Path,
    cell: Mapping[str, Any],
    output_base: Path,
    model_factory: str,
) -> None:
    sliced = _slice_cell(dataset_root, cell)
    _execute_cell(
        cell=cell,
        sliced=sliced,
        output_base=output_base,
        model_factory=model_factory,
    )


def _timeout_seconds(header: Mapping[str, Any]) -> float:
    policy = header.get("smoke_policy")
    timeout = policy.get("timeout_seconds") if isinstance(policy, dict) else None
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
        raise SmokeEntrypointError("failed_execution", "smoke timeout is invalid")
    return float(timeout)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.model_factory == "default":
            authority, header, attempt = _load_authority(args)
            _runtime_gate(authority, header, attempt)
            cell = attempt
            output_base = authority.results_root / str(attempt["attempt_root"])
        elif args.campaign_dir is not None:
            authority, header, cell = _load_authority(args)
            output_base = authority.results_root / str(cell["attempt_root"])
        else:
            header, cell = _load_test_spec(args)
            output_base = Path(args.out).resolve(strict=False)
        dataset_root = _bind_dataset_root(args.dataset_root, cell)
        supervision = _supervise(
            _run_child_cell,
            (dataset_root, cell, output_base, args.model_factory),
            timeout_seconds=_timeout_seconds(header),
        )
        if supervision.timed_out:
            raise SmokeEntrypointError("failed_execution", "smoke child timed out")
        if supervision.exit_code != 0:
            raise SmokeEntrypointError(
                "failed_execution",
                f"smoke child exited with code {supervision.exit_code}",
            )
        result_path = _artifact_path(output_base, cell.get("artifact_relpath"))
        if not result_path.is_file():
            raise SmokeEntrypointError("failed_execution", "result artifact is missing")
        return 0
    except SmokeEntrypointError as error:
        print(f"{error.code}: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001
        print(f"failed_execution: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
