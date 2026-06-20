# FK-MAD 3W Diagnostics

Artifact: `results/pre_fix/fkmad/3w.json`

## Metric summary

- f1_macro: 0.952282
- f1_weighted: 0.964103
- accuracy: 0.963820
- auc_pr: 0.964511
- edr: 0.993827
- n_samples: 41515

## Worst per-class F1

| Class | Support | Precision | Recall | F1 | False negatives | False positives |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 398 | 0.806167 | 0.919598 | 0.859155 | 32 | 88 |
| 4 | 1914 | 0.895939 | 0.922153 | 0.908857 | 149 | 205 |
| 0 | 6559 | 0.909752 | 0.915993 | 0.912862 | 551 | 596 |
| 8 | 3731 | 0.894877 | 0.987939 | 0.939108 | 45 | 433 |
| 1 | 4916 | 0.991768 | 0.931245 | 0.960554 | 338 | 38 |
| 7 | 5670 | 0.991431 | 0.959083 | 0.974989 | 232 | 47 |
| 3 | 2696 | 0.991723 | 0.977745 | 0.984684 | 60 | 22 |
| 6 | 3159 | 0.986563 | 0.999367 | 0.992923 | 2 | 43 |
| 9 | 5211 | 0.995187 | 0.991940 | 0.993561 | 42 | 25 |
| 5 | 7261 | 0.999307 | 0.992976 | 0.996132 | 51 | 5 |

## Top confusion pairs

| True class | Predicted class | Count | Share of true class |
|---:|---:|---:|---:|
| 0 | 8 | 396 | 0.060375 |
| 1 | 0 | 275 | 0.055940 |
| 7 | 0 | 206 | 0.036332 |
| 0 | 4 | 125 | 0.019058 |
| 4 | 0 | 103 | 0.053814 |
| 1 | 4 | 43 | 0.008747 |
| 5 | 6 | 41 | 0.005647 |
| 8 | 2 | 23 | 0.006165 |
| 0 | 7 | 22 | 0.003354 |
| 3 | 8 | 20 | 0.007418 |
| 9 | 2 | 20 | 0.003838 |
| 3 | 2 | 19 | 0.007047 |
| 2 | 4 | 16 | 0.040201 |
| 3 | 1 | 16 | 0.005935 |
| 4 | 2 | 16 | 0.008359 |

## Normal ↔ Hydrate boundary slice

- normal_class: 0
- hydrate_class: 8
- normal_as_hydrate: 396
- hydrate_as_normal: 11
- bidirectional_errors: 407
- normal_to_hydrate_rate: 0.060375
- hydrate_to_normal_rate: 0.002948

## Confidence summary

- available: True
- n_samples: 41515
- accuracy_from_predictions: 0.963820
- mean_max_probability: 0.991172
- mean_confidence_correct: 0.994443
- mean_confidence_incorrect: 0.904036
- p90_confidence_incorrect: 1.000000
- high_confidence_error_count_ge_0_9: 1116

## Per-group breakdown

Unavailable: result artifact lacks test_instance_ids/test_groups metadata
