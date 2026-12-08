# CCT-20 (test, run again with the vote fix of docs/vote_fix.md, docs/cct_protocol.md)

8255 clips, the test clips of the 9 new locations, 2.60 frames per clip. Accuracy / balanced accuracy (%), mean of 3 seeds. Encoder time per clip on my laptop. Differences in points with the 95% interval from resampling the locations.

## From vanilla to the final method

| method | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla: glance only, heads of the proposal | 65.7 / 45.2 (9 ms) | 60.6 / 38.4 (9 ms) | 52.9 / 35.9 (7 ms) | 54.7 / 36.4 (8 ms) |
| as proposed: 2 looks by EIG, small encoder | 71.9 / 49.0 (22 ms) | 66.8 / 45.0 (22 ms) | 60.1 / 40.9 (18 ms) | 62.2 / 40.9 (20 ms) |
| midpoint method | 74.8 / 53.7 (22 ms) | 73.7 / 50.0 (22 ms) | 61.9 / 42.9 (18 ms) | 62.4 / 42.8 (20 ms) |
| glance only, heads of the final method | 64.8 / 44.9 (9 ms) | 62.1 / 39.6 (9 ms) | 54.7 / 37.8 (7 ms) | 55.8 / 35.7 (8 ms) |
| plain glance: the same heads, frames averaged, no prior division (added) | 65.9 / 51.6 (9 ms) | 63.7 / 45.4 (9 ms) | 55.2 / 40.3 (7 ms) | 55.7 / 38.0 (8 ms) |
| **final method** without memory | 71.4 / 54.2 (42 ms) | 70.8 / 52.6 (41 ms) | 66.0 / 48.4 (38 ms) | 66.9 / 48.8 (50 ms) |
| final method without the vote fix | 59.2 / 54.0 (42 ms) | 52.3 / 45.4 (41 ms) | 38.9 / 34.2 (38 ms) | 50.2 / 43.6 (50 ms) |
| glance only with visit memory | 68.6 / 46.8 (9 ms) | 65.4 / 41.3 (9 ms) | 55.7 / 38.4 (7 ms) | 56.4 / 36.4 (8 ms) |
| **final method** with visit memory | 72.8 / 55.0 (42 ms) | 72.0 / 53.7 (41 ms) | 66.7 / 48.4 (38 ms) | 68.1 / 49.3 (50 ms) |
| the large encoder on every frame | 73.8 / 53.5 (25 ms) | 70.6 / 48.4 (25 ms) | 66.0 / 45.8 (25 ms) | 62.3 / 45.1 (39 ms) |
| the large encoder on every frame, with memory | 77.9 / 55.8 (25 ms) | 73.7 / 50.2 (25 ms) | 68.7 / 47.8 (25 ms) | 64.3 / 46.5 (39 ms) |
| every frame at 448 px, small encoder (B1, time not measured) | 76.3 / 57.0 | 74.9 / 52.8 | 50.2 / 36.0 | 48.8 / 33.2 |

| difference, accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| final minus vanilla | +5.7 [-0.0, +13.2] | +10.2 [+2.3, +20.7] | +13.1 [+4.4, +25.1] | +12.3 [+3.0, +21.5] |
| final minus the glance with the same heads (prediction: >= 2) | +6.6 [+1.8, +13.3] | +8.6 [+2.0, +17.9] | +11.3 [+4.7, +20.1] | +11.2 [+4.5, +17.1] |
| final minus the glance, both with memory | +4.2 [-1.8, +12.6] | +6.6 [-1.0, +17.9] | +11.0 [+3.8, +20.8] | +11.7 [+4.4, +18.5] |
| final minus the plain glance (added) | +5.5 [+1.5, +11.7] | +7.0 [+1.0, +15.9] | +10.8 [+5.0, +17.5] | +11.2 [+5.6, +16.1] |
| final with memory minus the plain glance (added) | +6.9 [+1.8, +14.7] | +8.3 [+1.1, +19.4] | +11.5 [+4.2, +20.5] | +12.4 [+5.3, +18.9] |
| final minus the method as proposed | -0.5 [-5.0, +4.5] | +4.0 [-1.6, +10.9] | +5.9 [-0.3, +13.6] | +4.7 [-1.3, +9.5] |
| final minus the midpoint method | -3.4 [-8.2, +1.6] | -2.9 [-7.3, +3.0] | +4.1 [-0.5, +10.6] | +4.5 [-1.1, +9.3] |
| final minus the large encoder on every frame | -2.4 [-8.6, +3.8] | +0.2 [-4.3, +5.6] | +0.0 [-4.4, +5.8] | +4.6 [-2.7, +13.4] |
| the same, both with memory | -5.1 [-12.4, +2.0] | -1.7 [-7.3, +5.1] | -2.0 [-7.8, +5.7] | +3.8 [-4.1, +13.9] |
| final minus every frame at 448 px | -4.9 [-9.0, -1.3] | -4.1 [-8.4, +1.3] | +15.8 [+3.7, +31.9] | +18.1 [+5.9, +30.3] |
| final minus the final without the vote fix | +12.2 [+7.2, +17.3] | +18.5 [+10.8, +26.0] | +27.1 [+21.0, +32.8] | +16.7 [+13.5, +20.4] |

| difference, balanced accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| final minus vanilla | +9.0 [+3.5, +16.4] | +14.1 [+7.9, +25.1] | +12.4 [+6.4, +21.8] | +12.5 [+6.1, +20.5] |
| final minus the glance with the same heads (prediction: >= 2) | +9.3 [+5.5, +15.5] | +13.0 [+7.6, +23.6] | +10.6 [+5.9, +17.2] | +13.1 [+7.5, +22.0] |
| final minus the glance, both with memory | +8.2 [+3.8, +15.2] | +12.3 [+6.5, +23.9] | +10.0 [+5.2, +17.0] | +12.9 [+6.8, +23.0] |
| final minus the plain glance (added) | +2.6 [-8.7, +13.2] | +7.1 [-0.2, +18.9] | +8.0 [+2.0, +14.7] | +10.8 [+5.1, +19.4] |
| final with memory minus the plain glance (added) | +3.4 [-9.0, +15.4] | +8.2 [+0.2, +21.7] | +8.1 [+1.4, +16.3] | +11.3 [+4.4, +21.8] |
| final minus the method as proposed | +5.2 [+1.6, +10.0] | +7.6 [+3.0, +14.1] | +7.4 [+3.3, +12.7] | +8.0 [+2.7, +13.7] |
| final minus the midpoint method | +0.5 [-3.0, +4.7] | +2.6 [-0.7, +9.9] | +5.5 [+1.8, +10.4] | +6.0 [+2.1, +11.0] |
| final minus the large encoder on every frame | +0.8 [-1.5, +4.7] | +4.2 [+0.7, +10.7] | +2.6 [-1.3, +9.4] | +3.7 [-0.3, +10.0] |
| the same, both with memory | -0.7 [-3.2, +3.7] | +3.4 [-0.5, +10.9] | +0.7 [-3.9, +8.2] | +2.8 [-1.8, +9.7] |
| final minus every frame at 448 px | -2.8 [-5.1, +0.7] | -0.3 [-4.2, +7.2] | +12.4 [+2.8, +25.1] | +15.7 [+8.5, +25.1] |
| final minus the final without the vote fix | +0.2 [-10.4, +10.9] | +7.2 [-2.7, +17.1] | +14.1 [+6.5, +22.6] | +5.2 [-5.3, +15.3] |

## How the two looks are chosen (final method: same heads, same fusion)

| looks chosen by (no memory / with memory) | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | 64.8 / 68.6 | 62.1 / 65.4 | 54.7 / 55.7 | 55.8 / 56.4 |
| 2 random looks | 65.1 / 68.2 | 62.8 / 66.6 | 60.2 / 62.9 | 60.3 / 63.0 |
| 2 looks by motion | 69.3 / 72.4 | 69.1 / 71.9 | 65.6 / 67.4 | 67.5 / 70.0 |
| 2 looks by attention | 70.6 / 74.3 | 73.6 / 76.5 | 61.5 / 64.1 | n/a |
| 2 looks by EIG | 71.4 / 72.8 | 70.8 / 72.0 | 66.0 / 66.7 | 66.9 / 68.1 |
| EIG decides how many | 70.3 / 71.8 | 70.7 / 71.7 | 64.0 / 64.8 | 63.7 / 64.6 |
| every crop | 37.9 / 35.3 | 40.5 / 37.6 | 36.7 / 33.4 | 35.4 / 32.3 |
| best pair of looks (knows the label, a ceiling) | 86.3 | 84.5 | 81.1 | 83.4 |

| difference, accuracy without memory | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG minus random (prediction: >= 1) | +6.3 [+4.2, +9.1] | +7.9 [+4.8, +11.9] | +5.8 [+3.4, +8.8] | +6.6 [+3.4, +9.4] |
| EIG minus motion | +2.1 [-2.2, +6.1] | +1.7 [-1.9, +5.0] | +0.4 [-1.4, +2.0] | -0.6 [-6.1, +2.6] |
| EIG minus attention | +0.8 [-0.2, +2.7] | -2.8 [-3.6, -1.2] | +4.5 [+2.7, +6.5] | n/a |
| EIG minus every crop | +33.5 [+21.8, +46.3] | +30.3 [+17.9, +44.5] | +29.3 [+20.0, +39.0] | +31.5 [+20.7, +40.0] |
| best pair minus EIG (how far from the best) | +14.9 [+8.6, +21.7] | +13.7 [+9.3, +18.4] | +15.1 [+10.3, +20.1] | +16.5 [+11.6, +23.6] |

## How often a look lands on the animal (clips with a box, a taken look holds at least half of it)

| looks that find the animal | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| 2 random looks | 49% | 49% | 49% | 49% |
| 2 looks by motion | 69% | 69% | 69% | 69% |
| 2 looks by attention | 73% | 86% | 50% | n/a |
| 2 looks by EIG | 89% | 89% | 87% | 86% |

## The prediction of the protocol (without memory)

| prediction | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG beats the glance by >= 2 (interval above 0) and random by >= 1 | met | met | met | met |

Met for 4 of 4 families, 3 needed: the prediction holds.

Not pre-registered: the same test with the plain glance in place of the glance of eq. (1).

| prediction | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG beats the plain glance by >= 2 (interval above 0) and random by >= 1 | met | met | met | met |

Met for 4 of 4 families.
