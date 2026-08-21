# Schema-v3 Task F measurement closure

**Status:** `GCP_SCHEMA_V3_MEASUREMENT_COMPLETE`
**Task F:** `GCP_SCHEMA_V3_TASK_F_PASS`

## What is closed

The technical and measurement gates are closed. Task F ran against tested
implementation commit `a2f2a3cc5af1b45720518ea1e8b4e1af6b8f5a2c` (tree
`cffc6bf1...`) on the real GCP L4 host and every execution-contract field now
has both a measurement rule and a measured value.

The two fields that previously blocked activation are measured:

- `container_runtime_binary_path` = `/usr/bin/apptainer`
- `container_runtime_binary_sha256` = `sha256:2cbfdcbc53a0a1eb56a1327cc42c4cfbdb48beaa03b9a26547df9e4556d3b673`

`unmeasured_execution_contract_fields` is empty and
`activation_blocked_by_unmeasured_fields` is now **false**.

- `environment_contract_sha256` = `sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07`
- complete `execution_contract_sha256` = `sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520`

Signed Compute Engine identity verified, public start and finish both passed,
the public validator accepted the final receipt, and execution and environment
identity were stable across both phases.

## What is NOT closed

The remaining blockers are **governance and the subsequent dataset/campaign
gates**, not measurement.

- `effective` remains **false**. Closing the measurement gate does not activate
  the contract; that requires review of this evidence.
- `M4_HOLD` remains and `m4_authorized` is **false**.
- `promotion_allowed` remains **false**.
- `SIF_SLURM_HOLD` remains as historical status.
- Active `main` remains schema v2 until PR #29 is reviewed and merged.

## Lifecycle limitation

Task F exercised planned to submitted to running and one technical artifact.
The **`completed_unvalidated` transition was not exercised**, so the full
campaign lifecycle is not proven end to end and must not be described as tested.

This limitation is scoped: it does not affect the signed identity verification,
the start/finish receipt stability result, or the environment and runtime
measurement result, all of which completed and passed independently of the
terminal transition.

No dataset was read, no model executed, no checkpoint written, and no benchmark,
HPO, forecasting, FK-MAD confirmation, aggregation or M4 work ran.
