# Todo 4 repair plan

## Verifier artifact read
- Source: `.omo/evidence/task-4-fkmad-a1-concrete-campaign-20260619-adversarial-verify.json`
- Rejected commit: `1265c80a362329a61e44150535ead68f95cc5513`
- Task: keep only Todo 4 `input_norm_mode` config/HPO/best-kwargs/result metadata wiring.

## Rejected hunk/category disposition

### `protocol_scope_drift` in `scripts/run_optuna_hpo.py`
- Header `# noqa: SIZE_OK` and import of `typing.Any`: **revert/remove**.
- `_result_dir` behavior changing profile/track nesting: **revert** to previous behavior; not needed for Todo 4.
- 3W `--preprocessing-profile` routing into `run_3w_hpo`, `ExperimentRunner`, output paths, storage paths, summaries, and metadata: **revert**; protocol/routing scope is outside Todo 4.
- 3W study-name/storage scoping by preprocessing profile: **revert**; not needed for input normalization metadata.
- random_forest CLI rejection when 3W preprocessing profile is provided: **revert**; unrelated CLI behavior.
- Forecasting helper signature `noqa` additions and import relocation: **revert/narrow**; unrelated checker-silencing and protocol behavior.

### Todo 4 HPO/final-eval wiring in `scripts/run_optuna_hpo.py`
- Preserve config-driven HPO `best_params` naturally by keeping `input_norm_mode` in FK-MAD search spaces.
- Preserve final evaluation `best_kwargs.input_norm_mode` by moving the best-param application responsibility out of the oversized script into a cohesive new module `scripts/hpo_final_eval_params.py`.
- Replace `_apply_best_params_to_final_eval` in the monolith with an import alias only; this keeps the monolith net diff minimal and removes the unsupported size escape.

### `unsupported_size_ok_exception`
- Remove the blanket `SIZE_OK` header entirely.
- Add the cohesive module `scripts/hpo_final_eval_params.py` (not `utils.py`/`helpers.py`/`common.py`/`part_1.py`) for final-evaluation HPO parameter routing.
- Keep the new module under 250 pure LOC and run the no-excuse checker on touched Python files.
- Document that the pre-existing `scripts/run_optuna_hpo.py` monolith remains oversized but this repair extracts the newly touched best-param application responsibility and does not add a broad exception.

### `type_and_suppression_slop`
- Remove introduced `typing.Any` from `scripts/run_optuna_hpo.py` net diff.
- Remove blanket `noqa` additions (`SIZE_OK`, `DICT_OK`, `IF_VARIANT_OK`, `BROAD_EXCEPT_OK`, E501 bundles) introduced by the rejected commit.
- Use precise typed shapes in the new module: `Mapping`, `MutableMapping`, `JsonValue`, and `DictConfig`; no `Any`, no `object`, no `cast`, no type ignores.

### `missing_code_review_report`
- Produce `.omo/evidence/task-4-fkmad-a1-concrete-campaign-20260619-repair-slop-review.md` after implementation and verification.
- Cover remove-ai-slops/programming categories: scope drift, unsupported suppressions, `Any`, oversized module handling, behavior coverage, dead code, needless abstraction, duplication, performance equivalence, skipped issues, and required ultraqa classes.

### Config/test/decision hunks
- `configs/models/fkmad.yaml` and `configs/models/fkmad_hpo.yaml`: **narrow** if needed to Todo 4 `input_norm_mode` only. Remove unrelated search-space expansions if they originated in Todo 4 and are not required for this task.
- `src/offshore_dl/analysis/fkmad_a1_decision.py` missing-parameter gate: **keep/narrow** because acceptance requires missing A1 candidate param to return `missing_a1_candidate_param`.
- `tests/test_fkmad_hpo_refinement.py` and `tests/test_fkmad_a1_decision.py`: **keep/update** focused coverage for config choices, final eval best kwargs, fixed-param best kwargs, and missing-mode rejection.
- `scripts/run_fkmad_fixed_params_eval.py`: **avoid editing** unless tests reveal Todo 4 acceptance is broken; current fixed-param best-kwargs behavior appears already present from earlier scoped work.

## Pre-edit amendment after parent inspection
`git show 1265c80^:scripts/run_optuna_hpo.py` shows `_apply_best_params_to_final_eval` already existed before the rejected Todo 4 commit and already routes non-training HPO params into final `best_kwargs`. Therefore this repair will **revert all Todo 4 run_optuna_hpo.py hunks** instead of adding a new module: Todo 4 no longer touches the HPO monolith, so the unsupported `SIZE_OK` exception is removed and no extraction is required for new HPO logic. Fixed-param confirmation can continue importing the pre-existing helper.
