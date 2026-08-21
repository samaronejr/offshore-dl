# Dataset equivalence — immutable rrv1 roots bound to main@c14939b5

Historical generating source `16c0e984bf41e0e99c499dc2e87ab7d9bedf0b6d`
(tree `2d34b135f066bcd9da7b1b7bc4585c8316382f0a`) verified from a **clean detached
checkout used solely as a source-byte reference**.

The historical *dirty* worktree recorded in `source.json` is **unavailable** and was
**not** reconstructed. The historical `source_worktree_state()` check was therefore
not executed. Every dataset-byte and provenance check was recomputed at full strength.

| Dataset | Fingerprint | Raw entries / bytes | Output entries / bytes | Modules | Reuse |
|---|---|---|---|---|---|
| 3w | `ee6062d1bfab678bccb5c4af789096a0376822b7fce3b17717eed5e8bf3e82c3` | 2227 / 1,872,348,290 | 2240 / 2,932,984,991 | 5 | True |
| cdf | `7fa2433888051a6461421ccf9a8270d06fb86281033461b17c80d078d5343028` | 1 / 1,013,928 | 14 / 524,443 | 2 | True |
| ganymede | `1dbea9c4ff779354f2382e52a46ee0ab7e04549e67857e5a56aa73843d440de0` | 1 / 5,816,105 | 20 / 16,707,256 | 27 | True |
| volve | `d510bada6d4c36720821af61d76ec3142c9a4631ecb6829f8f92722ab2c58416` | 1 / 2,342,595 | 19 / 6,751,684 | 27 | True |

All four roots: mode `0555`, fingerprint mode `0444`, write probe **denied**,
`source_closure_equal=true`, `configuration_equal=true` (2 records compared per dataset),
no regeneration, no root or provenance rewrite.

`effective=false` · `m4_authorized=false` · `promotion_allowed=false`
