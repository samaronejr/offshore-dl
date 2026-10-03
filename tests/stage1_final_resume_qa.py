"""Real subprocess exercise of the public final-phase entry point.

Run with .venv/bin/python -m tests.stage1_final_resume_qa --root PATH --mode plain.
Checkpoint files are local trusted pickle inputs, not a replacement checkpoint store.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pickle
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument(
        "--mode",
        choices=("plain", "fold", "fit", "predicted", "published"),
        default="plain",
    )
    parser.add_argument("--stop", choices=("fold", "fit", "predicted", "published"))
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--experiment-copy", type=Path)
    args = parser.parse_args()
    if args.experiment_copy:
        name = "offshore_dl.training.experiment"
        spec = importlib.util.spec_from_file_location(name, args.experiment_copy)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)

    from offshore_dl.training.stage1_final_phase import (
        FinalPhaseHooks,
        FinalPhaseResume,
        run_stage1_final_phase,
    )
    from offshore_dl.training.stage1_rng_state import (
        capture_rng_state,
        restore_rng_state,
    )
    from offshore_dl.training.trainer import Trainer
    from tests.stage1_final_resume_support import final_input, seed

    seed()
    args.root.mkdir(parents=True, exist_ok=True)
    source = args.source or args.root
    inputs = final_input(args.root)
    assert inputs.evaluation is not None
    hpo = inputs.evaluation.hpo_result
    checkpoint = {
        "best_trial": hpo["best_trial"],
        "best_params": hpo["best_params"],
        "best_value": hpo["best_value"],
    }
    resume = None
    if args.mode != "plain":
        checkpoint = pickle.loads((source / "checkpoint.pkl").read_bytes())
        resume = FinalPhaseResume(
            best_trial=checkpoint["best_trial"],
            best_params=checkpoint["best_params"],
            best_value=checkpoint["best_value"],
            completed_final_fold_results=checkpoint.get("folds"),
            restore_final_fit=checkpoint.get("fit") if args.mode == "fit" else None,
            predicted=checkpoint.get("predicted")
            if args.mode in ("predicted", "published")
            else None,
            published=checkpoint.get("published") if args.mode == "published" else None,
        )
        if args.mode == "fold":
            restore_rng_state(checkpoint["rng"])
        else:

            def refuse_fit(*a, **k):
                raise AssertionError("RESTORE CALLED FIT")

            Trainer.fit_fixed_epochs = refuse_fit

    def save():
        (args.root / "checkpoint.pkl").write_bytes(pickle.dumps(checkpoint))

    class Pause(Exception):
        pass

    def folds(index, results, epochs):
        checkpoint.update(folds=results, best_epochs=epochs, rng=capture_rng_state())
        save()
        if args.stop == "fold" and index == 1:
            raise Pause("FINAL_CV_FOLD_DONE:2")

    def fitted(state):
        checkpoint["fit"] = state
        save()
        if args.stop == "fit":
            raise Pause("FINAL_FIT_DONE")

    def predicted(result):
        checkpoint["predicted"] = result
        save()
        if args.stop == "predicted":
            raise Pause("PREDICTED")

    def published(reference):
        if args.stop == "published":
            raise Pause("CRASH_AFTER_RESULT_BEFORE_PUBLISHED")
        checkpoint["published"] = reference
        save()

    path = args.root / "result.json"
    before = (
        {
            "mtime_ns": path.stat().st_mtime_ns,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        if path.exists()
        else None
    )
    try:
        actual = run_stage1_final_phase(
            inputs,
            resume=resume,
            hooks=FinalPhaseHooks(
                final_fold_checkpoint=folds,
                after_final_fit=fitted,
                after_prediction=predicted,
                after_published=published,
            ),
        )
    except Pause as error:
        print(
            json.dumps(
                {"boundary": str(error), "result_exists": path.exists()}, sort_keys=True
            )
        )
        return 0
    assert actual.nested_result is not None
    probabilities = actual.nested_result["test_probabilities"]
    assert probabilities is not None
    prediction_hash = hashlib.sha256(probabilities.tobytes()).hexdigest()
    selected = actual.result["hpo"]
    retrain = actual.result["retrain_history"]
    assert isinstance(selected, dict)
    assert isinstance(retrain, dict)
    trace = {
        "best_params": selected["best_params"],
        "best_trial": selected["best_trial"],
        "best_value": selected["best_value"],
        "final_fit_epoch_budget": retrain["epoch_budget"],
        "heldout_prediction_sha256": prediction_hash,
        "test_metrics": actual.result["test_metrics"],
        "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (args.root / "trace.json").write_text(
        json.dumps(trace, sort_keys=True, allow_nan=False)
    )
    print(json.dumps({"mode": args.mode, **trace}, sort_keys=True, allow_nan=False))
    after = {
        "mtime_ns": path.stat().st_mtime_ns,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    if before:
        print(
            json.dumps(
                {
                    "publication_before": before,
                    "publication_after": after,
                    "matching_kept": before == after,
                },
                sort_keys=True,
            )
        )
    if args.compare:
        expected = json.loads(args.compare.read_text())
        if trace == expected:
            print("IDENTICAL")
        else:
            first = next(key for key in trace if trace[key] != expected[key])
            print(
                "FIRST DIVERGENCE "
                + first
                + ": "
                + json.dumps(
                    {"plain": expected[first], "resumed": trace[first]}, sort_keys=True
                )
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
