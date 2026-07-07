# FK-MAD A1 normalization-gate campaign plan

## Campaign IDs
- Base campaign: `fkmad-a1-norm-gate-20260619`
- Smoke campaign: `fkmad-a1-norm-gate-smoke-20260619`
- Full campaign: `fkmad-a1-norm-gate-full-20260619`
- Confirm campaign: `fkmad-a1-norm-gate-confirm-20260619`

## Frozen git/worktree baseline
- Branch: `fkmad-improvement`
- Baseline git SHA: `99f1c1bb590eb9bae4ae3ad7b4958ed00a2488c0`
- Dirty status snapshot: `.omo/evidence/task-1-fkmad-a1-concrete-campaign-20260619-dirty-status-before.txt` (164 lines)
- Untracked snapshot: `.omo/evidence/task-1-fkmad-a1-concrete-campaign-20260619-untracked-before.txt` (145 lines)

## A0 comparator metrics
- A0 HPO source held-out macro-F1: `0.959236`
- A0 HPO source CV macro-F1 mean/std: `0.951673` / `0.013385`
- A0 HPO source AUC-PR: `0.948811`
- A0 confirmatory mean macro-F1: `0.959583`
- A0 confirmatory std macro-F1: `0.000890`
- A0 confirmatory median macro-F1: `0.959776`
- A0 confirmatory AUC-PR mean: `0.954331`
- A0 Normal↔Hydrate errors mean/median: `415.2` / `397`

## A1 threshold
- A1 confirmatory minimum mean macro-F1: `0.961364`
- Formula: `A0 confirmatory mean + 2 * A0 confirmatory std`

## Prior robust-only result
- Robust clip scale rejected: `True`
- Decision: `rejected_prior_candidate_do_not_relabel_inconclusive`
- Held-out macro-F1: `0.875739`
- CV macro-F1 mean/std: `0.867287` / `0.072237`
- AUC-PR: `0.920995`

## Raw result availability
- Raw results available: `True`
- A0 raw JSON: `results/hpo/3w/fkmad-improvement-20260608T145000Z/fkmad.json` exists=`True`
- Robust raw JSON: `results/hpo/3w/fkmad-improvement-20260608T145000Z/robust_clip_scale/fkmad.json` exists=`True`

## Grounding comparison
- A0 HPO test F1 matches grounding: `True`
- A0 confirmatory mean matches grounding/final status: `True`
- A1 threshold matches grounding: `True`
- Robust prior test F1 matches grounding: `True`
