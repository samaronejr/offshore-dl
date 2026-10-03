# Forecasting closure: HPO and zero-shot models

This publication preserves the approved closure for HPO campaign
`fhpo-20260925T071101Z` and zero-shot campaign `fzs-20260924T043001Z`.

Start with [campaign-summary.md](campaign-summary.md). The
[matrix.csv](matrix.csv) contains 3 accepted tuned models, 64 zero-shot
evaluations and 8 deduplicated persistence anchors. The
[classification.json](classification.json) accounts for all eight declared
HPO cells: 3 accepted, 1 observed refusal and 4 infeasible exclusions.

Volve headline scores are physical Sm3/day; log scores are secondary.
The tuned models used 15 attempted trials each, not 15 completed trials.
The complete report documents the different information sets, tuning budgets,
scale-sensitive results and recorded 1373.805278 allocated GPU-hours.

## Complete sealed evidence

The full evidence bundle is stored in ordered `evidence.tar.gz.part-*` files.
Parts are at most 90 MiB so each stays below GitHub's individual file limit.
No evidence files were removed or modified to create this archive.

From this directory:

```sh
sha256sum -c publication.sha256
mkdir -p extracted
cat evidence.tar.gz.part-* | tar -xz -C extracted
cd extracted/final-bundle
sha256sum -c MANIFEST.sha256
PYTHONDONTWRITEBYTECODE=1 python3 merge-qa/merge_qa.py \
  --bundle . --out /tmp/forecasting-merge-qa.json
```

The sealed bundle has 2660 manifest entries and 2661 total files. Its 109
machine-value QA checks passed, and fresh independent review approved F1
plan compliance, F2 quality, F3 QA and F4 scope. The prior closure/oracle/
trial-accounting test suite passed 104 tests; it was not rerun for publication.

The readable CSV, classification and report here are byte-identical copies of
their sealed counterparts. `bundle-MANIFEST.sha256` is the original bundle's
manifest; check it in the extracted bundle, not in this publication directory.
`final-gate-round2.json` records the independent approval.

The archive includes the pinned checkout, source bundle, referenced databases,
original predictions, data, receipts, rescores, zero-shot evidence and QA.
The original closure's documented omissions remain: the hash-pinned container
image and unreferenced heartbeat databases are not added by this publication.
