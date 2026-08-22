# M4 canary execution supersession

The production-grade canary cells are superseded for execution by the bounded functional-smoke profile
per the scientist review. The canary manifests remain preserved as immutable historical evidence.

## Policy

| Field | Value |
|---|---|
| `superseded_for_execution` | `true` |
| `m4_authorized` | `false` |
| `promotion_allowed` | `false` |
| `effective` | `false` |
| `claim_eligible` | `false` |
| `claim_grade` | `false` |
| `successor_profile` | `rrv1-smoke_{fc,3w,cdf}` |

## Binding reviews

| Review | File SHA-256 |
|---|---|
| `AI_engineer_Governance_Review_Issue_17_Final_Binding.md` | `637af3ec98024b81de54ed97a9f6a55dd675f0372f3bb6572772ded12972eed9` |
| `AI_Scientist_Governance_Review_Issue_17_Final_Binding.md` | `9e487cc1e8dcb8cb2bb84787982c81be33cf7bbaad41222cfa3e33fc27dd4c03` |

## Superseded manifests

The canonical campaign `content_hash` is read from inside each manifest. The
file SHA-256 is computed over that manifest's complete file bytes; these two
hash kinds are intentionally distinct.

| Manifest | Campaign ID | Internal `content_hash` | File SHA-256 |
|---|---|---|---|
| `reports/rrv1/m4-final-manifest-canary-fc-e4b03de0.json` | `rrv1-canary_fc-20260821T203000Z` | `sha256:e23f45c9a611bf8c4cca79e01572b569ac4129d064f4b459bdc2c9c9f0ea756a` | `4437fd50ea48804dcea1f0dbebb37884c1e9141ed1aa7a6271fe83ab7fa1f858` |
| `reports/rrv1/m4-final-manifest-canary-3w-e4b03de0.json` | `rrv1-canary_3w-20260821T203000Z` | `sha256:d6e7ab2de9bdbee476a48c97578cbc2e953c2672df81c9ed92ce1ab8696bea1e` | `6a986fa7051b5e9b425bb693605198265870ff90b76c4cd4b900915c56a30c29` |
| `reports/rrv1/m4-final-manifest-canary-cdf-e4b03de0.json` | `rrv1-canary_cdf-20260821T203000Z` | `sha256:4fca254f8ecae944e538f144a4c0b2d28edca67f43368d3a06f6b1775e52aeba` | `8a8543fa3b529da206350292f3232cc075c045fba693dfad8b4cb85d22404836` |
