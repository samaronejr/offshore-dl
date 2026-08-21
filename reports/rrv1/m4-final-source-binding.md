# Final M4 source binding — merged PR #30

`final_source_commit` = `e4b03de0a16030eae57e5417e198e860b69341ec`
`final_source_tree` = `fea0cf1b31fb1d63e5591df2ef23e859df75d060`
Authority: merged PR #29 + merged PR #30 + Task F closure.
Supersedes candidate `c342ca75bead46a0bc0e15ff08ee1aeb19a8f5a4`.

| Cell | param_identity | config_hash | artifact_relpath |
|---|---|---|---|
| `FC-1` | `sha256:624b0e9d1d9d537b2e91e5cb5e5cff8c33500fd9312730558d122b1a3677f52d` | `sha256:357412a9007ab594fa25dd71ba4297073574d9e139fd5ecb0f5443f8e50aef0e` | `lstm/ganymede_h7_multi_well.json` |
| `FC-2` | `sha256:88644093a71d31df4d8acc1eb586d089d09d54e028e786a945b13c2c8e7c4136` | `sha256:b019e3d8f8aec038bbe6223e33e19e91e522382f42c0493bbad5958c006e9c1d` | `lstm/ganymede_h7_per_well_49%2F22-Z01Z.json` |
| `FC-3` | `sha256:7eee69b752dc50575fe763d9293f2e3ba01eaeaa50028f18cbc5a75c242b2819` | `sha256:bec22b5ee07822164601b143011b8ad9c2d906e3615298d26415594307cafae7` | `lstm/volve_h7_multi_well.json` |
| `3W-1` | `sha256:9a6b4543ce360853917bf5dc9266dbd41a8eb0eab63f7c0a535c3c0634cf734a` | `sha256:8599be0e49b0f30acf9313a686cd263f2ce8104bb72a3cb3a758a2b027590c88` | `random_forest/3w.json` |
| `3W-2` | `sha256:0f21cfe7fc2433c442205e48e4be5e2863a5af404e86ace714e5e5ea45f0d9c2` | `sha256:64a0639129ab5a783b8829074cde7ae233e618c73f10967435ca36765add3160` | `convtimenet/3w.json` |
| `CDF-1` | `sha256:be03b86341e7ecfad4d24c3906ba7dc0ab61dc654eb6ca448ec55034d9f97920` | `sha256:879912f8185b2e9d9b0362a31081d9ec4a9c3ad934010291776588d9cb27b317` | `lstm/cdf.json` |

| Family | content_hash |
|---|---|
| `canary_fc` | `sha256:e23f45c9a611bf8c4cca79e01572b569ac4129d064f4b459bdc2c9c9f0ea756a` |
| `canary_3w` | `sha256:d6e7ab2de9bdbee476a48c97578cbc2e953c2672df81c9ed92ce1ab8696bea1e` |
| `canary_cdf` | `sha256:4fca254f8ecae944e538f144a4c0b2d28edca67f43368d3a06f6b1775e52aeba` |

Complete canonical manifests are persisted as inert copies under
`reports/rrv1/m4-final-manifest-canary-*.json`; every temporary authority was
deleted. No `artifact_relpath` is null.

Dataset closure re-verified at the merge commit: all four
`source_closure_equal`, `configuration_equal`, `processed_fingerprint_equal`,
`reuse_permitted`, `0555`/`0444`, write probe denied. The PR #30 source addition
is verified **outside** every preprocessing closure.

`effective=false` · `m4_authorized=false` · `M4_HOLD` · `promotion_allowed=false`
