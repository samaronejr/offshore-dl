# GCP schema-v3 Task F receipt

**Status:** 

Tested implementation commit  (tree
), base , exact-head Blocking CI
.

## Host

 /  /  /
, 1x NVIDIA L4, compute capability
8.9, driver 580.173.02, boot image
.

## Measured identity

Runtime  (apptainer version 1.5.3), binary
, package .
SIF  (5987848192 bytes).
In-SIF surface: python 3.11.14, torch 2.5.1+cu124,
cuda 12.4, cuda_available True.
pip-freeze identity  under
.

-  = 
-  = 
- technical validator  = 

## Signed instance identity

Issuer , audience .
Verified claims: .
Start token ; finish token
 — distinct acquisition, identical audience
and identical claims. No raw token is persisted in any artifact.

## Result

Public  and  both exited 0 and the public validator accepted
the final receipt.  and 
are both true. The campaign authority accepted planned to submitted to running
and the technical artifact . Campaign
, manifest , final execution
state ; derived state records
 3 and
 .

## Boundaries

No dataset was read, no model executed, no checkpoint written, and no benchmark,
HPO, forecasting, FK-MAD confirmation, aggregation or M4 work ran. No registry or
SIF mutation occurred. , ,
;  and  are unchanged.
