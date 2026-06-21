# FK-MAD A3 single-branch decision

- Decision: `qualify_for_full_hpo`
- Mode: `smoke-rejection`

## Failed thresholds

## Metrics
```json
{
  "accuracy": 0.9672648440322775,
  "auc_pr": 0.9649413321528622,
  "edr": 0.9876543209876543,
  "f1_macro": 0.9636715023297928,
  "f1_weighted": 0.967434084581237
}
```

## CV aggregate
```json
{
  "accuracy_mean": 0.9652511176837649,
  "accuracy_std": 0.011270046428542534,
  "auc_pr_mean": 0.9731605910444421,
  "auc_pr_std": 0.00637194035091006,
  "f1_macro_mean": 0.9515903958697824,
  "f1_macro_std": 0.01272783702413646,
  "f1_weighted_mean": 0.9652357830976541,
  "f1_weighted_std": 0.01125723043466282
}
```

## Normal-Hydrate diagnostics
```json
{
  "bidirectional_errors": 401,
  "hydrate_as_normal": 5,
  "hydrate_label": 8,
  "hydrate_support": 3731,
  "hydrate_to_normal_rate": 0.0013401232913428035,
  "normal_as_hydrate": 396,
  "normal_label": 0,
  "normal_support": 6559,
  "normal_to_hydrate_rate": 0.060375057173349594
}
```

## Claim boundary
{
  "forecasting_or_anomaly_claims": "blocked",
  "readme_dissertation_claims": "blocked",
  "scope": "3W FK-MAD A3 single-branch classification decision evidence"
}
