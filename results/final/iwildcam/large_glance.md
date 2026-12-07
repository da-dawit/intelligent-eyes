# The large encoder on every frame (added after the test run, ADR-015)

iWildCam test cameras (3,930 clips, 48 cameras), clip accuracy (%), mean of 3 seeds. Every row has the same heads, camera balancing, calibration and visit memory. Encoder time per clip on my laptop for the mean clip length (latency_mac.json). Differences with the 95% interval over test cameras.

## DINOv2-B / DINOv2-L

| | encoder ms | accuracy | with visit memory |
|---|---|---|---|
| final method: glance by DINOv2-B, 2 looks by DINOv2-L | 56 | 87.9 | 92.7 |
| DINOv2-L on every frame | 68 | 84.2 | 89.0 |
| DINOv2-L on every frame, then 2 looks by DINOv2-L | 101 | 88.4 | 92.9 |
| **final minus DINOv2-L on every frame**, points | | +3.6 [+2.3, +5.5] | +3.7 [+2.4, +5.7] |

## DINOv3-B / DINOv3-L

| | encoder ms | accuracy | with visit memory |
|---|---|---|---|
| final method: glance by DINOv3-B, 2 looks by DINOv3-L | 56 | 87.0 | 92.0 |
| DINOv3-L on every frame | 66 | 83.3 | 87.9 |
| DINOv3-L on every frame, then 2 looks by DINOv3-L | 98 | 88.1 | 93.0 |
| **final minus DINOv3-L on every frame**, points | | +3.7 [+2.4, +5.7] | +4.1 [+2.6, +6.4] |

## CLIP-B/16 / CLIP-L/14

not run

## SigLIP 2-B / SigLIP 2 So400m

not run

