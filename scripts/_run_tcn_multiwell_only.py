"""Targeted TCN run: only multi_well for h14, h30, h90 (h7 already done)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HORIZONS = [14, 30, 90]


def main() -> None:
    from scripts import run_production_ganymede as rpg
    from offshore_dl.data.forecasting_launcher_selection import (
        validate_existing_forecasting_artifact,
    )
    from offshore_dl.data.forecasting_well_selection import (
        build_forecasting_artifact_contract,
        resolve_forecasting_well_selection,
    )
    from offshore_dl.data.datasets import GanymedeDataset
    from offshore_dl.utils.campaign import track_filter_shutdowns

    selection = resolve_forecasting_well_selection(
        rpg.DATASET_CONFIG, "multi_well", None
    )
    for horizon in HORIZONS:
        artifact = build_forecasting_artifact_contract(selection, horizon)
        out = rpg.RESULTS_DIR / "tcn" / artifact.filename
        if out.exists():
            _ = validate_existing_forecasting_artifact(
                out,
                artifact,
                lambda: (
                    GanymedeDataset(
                        "configs/data/ganymede.yaml",
                        horizon=horizon,
                        mode="multi_well",
                        filter_shutdowns=track_filter_shutdowns(
                            rpg.CAMPAIGN_METADATA.get("evaluation_track")
                        ),
                    ).split_identity
                ),
            )
            print(f"SKIP h={horizon}: {out} already exists")
            continue
        print(f"\n{'=' * 60}")
        print(f"  Running TCN h={horizon} multi_well")
        print(f"{'=' * 60}", flush=True)
        _ = rpg.run_trained_model(
            "tcn", horizon, "multi_well", None, None, "cuda", use_mlflow=False
        )
        print(f"  DONE: {out}", flush=True)

    print("\nAll multi_well runs complete.")


if __name__ == "__main__":
    main()
