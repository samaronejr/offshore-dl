# GCP schema-v3 Task F receipt

**Status:** `GCP_SCHEMA_V3_TASK_F_PASS`

Tested implementation commit `a2f2a3cc5af1b45720518ea1e8b4e1af6b8f5a2c` (tree `cffc6bf1892a621369eb29afc6c6bdcca527b397`),
base `76c71a06b5e03ebf68c9a58091d775da9aa928db`, exact-head Blocking CI `32422115054`.

## Host

`vps-offshoredl` / `7443716177155138345` / `g2-standard-8` / `us-central1-a`,
1x NVIDIA L4, compute capability 8.9,
driver 580.173.02, boot image `projects/ml-images/global/images/common-cu129-ubuntu-2204-nvidia-580-v20260818`.

## Measured identity

Runtime `/usr/bin/apptainer` (apptainer version 1.5.3), binary `sha256:2cbfdcbc53a0a1eb56a1327cc42c4cfbdb48beaa03b9a26547df9e4556d3b673`,
package `sha256:82b0bdddf459087d202383360b8318d526ad6826c748a2f669913cc6aef9ee40`. SIF `sha256:58725317720bdc94b9debadfcc3abddd81d1e231b9237ba87a2b38b693a1d42b` (5987848192 bytes).
In-SIF surface: python 3.11.14, torch 2.5.1+cu124,
cuda 12.4, cuda_available True.
pip-freeze identity `sha256:f0613068a56e7d6a408d2ce7c67ba39cf3926e177c428a0c61443537e621c9d5` under `pip-freeze-all-sorted-nonempty-no-terminal-newline-v1`.

- environment_contract_sha256 = `sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07`
- execution_contract_sha256 = `sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520`
- technical validator `reports/rrv1/gcp-sif-gpu-receipt-20260818T191513Z.json` = `sha256:d78b3e9978b3ccd2e57b33623a4b89165498a490c2698d3771832aecc5ef9b9e`

## Signed instance identity

Issuer `https://accounts.google.com`, audience `urn:offshore-dl:rrv1:f7aad76037f1ce971f7d67ac1e5206cb10c0af5d408ec68e6ec4524c7b71d463`.
Verified claims: `{"instance_id": "7443716177155138345", "instance_name": "vps-offshoredl", "project_id": "plexiform-notch-505916-n0", "zone": "us-central1-a"}`.
Start token `sha256:2bf3308a3fcb53785372c24e3a15ec1e8ffafdae10c57688c4b20fd52c993add`; finish token
`sha256:f877a09de09c848898708c2b13b0a3ceb9812b6b9a8542830d1cdfe652eea78b` -- distinct acquisition, identical audience and
identical claims. No raw token is persisted in any artifact.

## Result

Public start and finish both exited 0 and the public validator accepted the final
receipt. execution_identity_stable and environment_identity_stable are both true.
The campaign authority accepted planned to submitted to running and the technical
artifact `sha256:53732388cb817394b9818520a87d02e0209fc7bb175a3777d5619b65abfd0b32`. Campaign `rrv1-canary_3w-20260820T235023Z`, manifest
`sha256:c60452266e2e073016d9a6d8447fa15a3e35ea7263e16fa8a68002979db9e78d`, final execution state `running`;
derived state records manifest_schema_version 3
and execution_contract_sha256 `sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520`.

## Boundaries

No dataset was read, no model executed, no checkpoint written, and no benchmark,
HPO, forecasting, FK-MAD confirmation, aggregation or M4 work ran. No registry or
SIF mutation occurred. effective=false, m4_authorized=false, promotion_allowed=false;
SIF_SLURM_HOLD and M4_HOLD are unchanged.
