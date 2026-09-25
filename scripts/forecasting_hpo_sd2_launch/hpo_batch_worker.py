#!/usr/bin/env python3
"""Container-side init/worker/post-pass using the existing HPO producer."""
from __future__ import annotations

import json
import os
import runpy
import sys
from importlib import import_module
from pathlib import Path


def main():
    from omegaconf import OmegaConf

    from offshore_dl.training.forecasting_hpo_subset import cumulative_imputer_fits
    from offshore_dl.training.optuna_utils import create_study

    mode, config_path = sys.argv[1:]
    config = json.loads(Path(config_path).read_text())
    db = Path(config["db"])
    os.environ["FHPO_BATCH_WORKER"] = str(config["worker_index"])
    cfg = OmegaConf.create({"optuna": {"storage": "sqlite:///" + str(db), "pruner": "median"}})
    if mode in {"init", "settle"}:
        from optuna.trial import TrialState
        study = create_study(cfg, config["study_name"])
        if mode == "init":
            if any(t.state in {TrialState.RUNNING, TrialState.WAITING} for t in study.trials):
                raise RuntimeError("UNSETTLED_PRIOR_GENERATION: manual fenced recovery required")
            known_batch = study.user_attrs.get("batch_storage") is True
            # An allocation can die after storage admission but before the
            # sampler hook. A recovered, unsampled FAIL is still an attempt,
            # not evidence of a legacy sampler. Never relabel its provenance.
            if any("sampler_provenance" not in t.user_attrs
                   and not (known_batch and t.state == TrialState.FAIL and not t.params)
                   for t in study.trials):
                raise RuntimeError("FRESH_BATCH_STUDY_REQUIRED")
            study.set_user_attr("batch_storage", True)
            if "imputer_fit_legacy_baseline" not in study.user_attrs:
                study.set_user_attr("imputer_fit_legacy_baseline", 0)
        else:
            # Both the staged standalone entrypoint and package imports use
            # the same sibling helper; neither requires a repository sys.path.
            batch = import_module(f"{__package__}.hpo_batch" if __package__ else "hpo_batch")
            batch.settle_owned_trials(db, config["study_name"], config["trials_at_chunk_start"], config["worker_count"])
            # Reload: direct recovery writes must not be hidden by Optuna's cache.
            study = create_study(cfg, config["study_name"])
            study.set_user_attr("imputer_fit_calls_cumulative", cumulative_imputer_fits(study))
        return
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("EXACTLY_ONE_VISIBLE_GPU_REQUIRED")
    device = torch.cuda.get_device_properties(0)
    uuid = str(device.uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    if "H100" not in device.name:
        raise RuntimeError("H100_REQUIRED: " + device.name)
    os.environ["FHPO_BATCH_GPU_UUID"] = uuid
    if mode == "worker":
        os.environ["FHPO_BATCH_SOCKET"] = config["socket"]
    else:
        os.environ.pop("FHPO_BATCH_SOCKET", None)
    os.environ["FHPO_QUALIFY"] = "1" if config["qualify"] else "0"
    print(json.dumps({"mode": mode, "gpu_uuid": uuid, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}), flush=True)
    argv = config["argv"]
    sys.argv = argv
    runpy.run_path(argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
