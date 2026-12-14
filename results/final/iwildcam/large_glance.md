# The large encoder on every frame (added after the test run, ADR-015)

iWildCam test cameras (3,930 clips, 48 cameras), clip accuracy (%), mean of 3 seeds. Every row has the same heads, camera balancing, calibration and visit memory. Encoder time per clip on my laptop for the mean clip length (latency_mac.json). Differences with the 95% interval over test cameras. CLIP-L/14 and SigLIP 2 So400m were encoded again in December (docs/iwildcam_fix_protocol.md), so for them the final method is the check run on the same new features.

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

| | encoder ms | accuracy | with visit memory |
|---|---|---|---|
| final method: glance by CLIP-B/16, 2 looks by CLIP-L/14 (committed flags on the large features encoded again, docs/iwildcam_fix_protocol.md) | 49 | 81.1 | 86.0 |
| CLIP-L/14 on every frame | 67 | 75.7 | 78.5 |
| CLIP-L/14 on every frame, then 2 looks by CLIP-L/14 | 98 | 82.9 | 88.2 |
| **final minus CLIP-L/14 on every frame**, points | | +5.3 [+3.1, +7.8] | +7.5 [+5.9, +9.4] |

## SigLIP 2-B / SigLIP 2 So400m

| | encoder ms | accuracy | with visit memory |
|---|---|---|---|
| final method: glance by SigLIP 2-B, 2 looks by SigLIP 2 So400m (committed flags on the large features encoded again, docs/iwildcam_fix_protocol.md) | 63 | 83.9 | 89.0 |
| SigLIP 2 So400m on every frame | 104 | 77.8 | 80.7 |
| SigLIP 2 So400m on every frame, then 2 looks by SigLIP 2 So400m | 146 | 85.3 | 90.3 |
| **final minus SigLIP 2 So400m on every frame**, points | | +6.2 [+4.7, +7.6] | +8.4 [+5.5, +10.7] |

