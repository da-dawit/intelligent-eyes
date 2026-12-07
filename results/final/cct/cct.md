# CCT-20 (test, docs/cct_protocol.md)

8255 clips, the test clips of the 9 new locations, 2.60 frames per clip. Accuracy / balanced accuracy (%), mean of 3 seeds. Encoder time per clip on my laptop. Differences in points with the 95% interval from resampling the locations.

## From vanilla to the final method

| method | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla: glance only, heads of the proposal | 65.4 / 52.5 (9 ms) | 58.3 / 43.8 (9 ms) | 54.2 / 40.7 (7 ms) | 54.6 / 39.3 (8 ms) |
| as proposed: 2 looks by EIG, small encoder | 13.8 / 24.6 (22 ms) | 3.8 / 17.5 (22 ms) | 11.4 / 21.7 (18 ms) | 17.9 / 28.3 (20 ms) |
| midpoint method | 62.5 / 57.7 (22 ms) | 43.8 / 39.7 (22 ms) | 52.6 / 42.1 (18 ms) | 57.4 / 43.7 (20 ms) |
| glance only, heads of the final method | 45.7 / 41.6 (9 ms) | 28.0 / 24.7 (9 ms) | 46.8 / 36.4 (7 ms) | 52.1 / 36.9 (8 ms) |
| plain glance: the same heads, frames averaged, no prior division (added) | 65.9 / 51.6 (9 ms) | 63.7 / 45.4 (9 ms) | 55.2 / 40.3 (7 ms) | 55.7 / 38.0 (8 ms) |
| **final method** without memory | 59.2 / 54.0 (42 ms) | 52.3 / 45.4 (41 ms) | 38.9 / 34.2 (38 ms) | 50.2 / 43.6 (50 ms) |
| glance only with visit memory | 20.6 / 24.8 (9 ms) | 13.5 / 16.3 (9 ms) | 23.8 / 21.8 (7 ms) | 34.0 / 25.2 (8 ms) |
| **final method** with visit memory | 46.4 / 45.3 (42 ms) | 39.5 / 37.4 (41 ms) | 26.6 / 26.9 (38 ms) | 38.1 / 35.9 (50 ms) |
| the large encoder on every frame | 71.6 / 58.4 (25 ms) | 57.1 / 46.3 (25 ms) | 58.0 / 45.6 (25 ms) | 57.3 / 46.6 (39 ms) |
| the large encoder on every frame, with memory | 49.3 / 45.1 (25 ms) | 28.2 / 28.5 (25 ms) | 28.4 / 27.1 (25 ms) | 34.1 / 31.6 (39 ms) |
| every frame at 448 px, small encoder (B1, time not measured) | 75.4 / 63.9 | 73.8 / 58.3 | 51.0 / 39.4 | 48.0 / 36.5 |

| difference, accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| final minus vanilla | -6.2 [-12.7, +0.1] | -6.0 [-11.8, +0.7] | -15.3 [-19.1, -10.9] | -4.4 [-12.2, +2.1] |
| final minus the glance with the same heads (prediction: >= 2) | +13.5 [+6.2, +21.6] | +24.3 [+9.2, +38.0] | -7.9 [-12.2, -1.5] | -1.9 [-8.1, +3.1] |
| final minus the glance, both with memory | +25.8 [+18.4, +33.3] | +26.0 [+20.2, +33.0] | +2.8 [-1.4, +6.3] | +4.1 [-1.5, +8.9] |
| final minus the plain glance (added) | -6.7 [-13.1, -0.5] | -11.5 [-19.8, -2.9] | -16.3 [-19.9, -12.3] | -5.5 [-12.4, -0.4] |
| final with memory minus the plain glance (added) | -19.4 [-29.4, -8.7] | -24.2 [-33.5, -13.8] | -28.6 [-32.6, -23.2] | -17.6 [-24.1, -11.9] |
| final minus the method as proposed | +45.4 [+37.4, +57.0] | +48.4 [+34.6, +60.1] | +27.5 [+21.0, +37.2] | +32.3 [+21.5, +43.8] |
| final minus the midpoint method | -3.4 [-7.3, +1.6] | +8.5 [+1.0, +15.2] | -13.7 [-16.4, -9.7] | -7.2 [-13.6, -2.6] |
| final minus the large encoder on every frame | -12.4 [-20.8, -5.3] | -4.9 [-10.0, +1.6] | -19.1 [-23.2, -14.6] | -7.0 [-14.8, +2.0] |
| the same, both with memory | -2.9 [-12.9, +4.4] | +11.3 [+6.4, +16.6] | -1.8 [-7.5, +3.0] | +4.1 [-3.8, +13.6] |
| final minus every frame at 448 px | -16.2 [-22.5, -10.4] | -21.5 [-30.3, -12.9] | -12.1 [-18.2, -4.1] | +2.3 [-6.9, +9.3] |

| difference, balanced accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| final minus vanilla | +1.5 [-3.9, +6.1] | +1.6 [-3.5, +9.8] | -6.4 [-10.0, -3.0] | +4.3 [-2.4, +9.4] |
| final minus the glance with the same heads (prediction: >= 2) | +12.4 [+6.1, +19.1] | +20.7 [+10.7, +35.4] | -2.1 [-4.1, +1.6] | +6.7 [-0.2, +12.1] |
| final minus the glance, both with memory | +20.5 [+14.8, +30.5] | +21.1 [+13.1, +35.6] | +5.2 [+1.5, +9.4] | +10.8 [+2.8, +16.7] |
| final minus the plain glance (added) | +2.4 [-0.9, +6.0] | -0.1 [-7.2, +8.3] | -6.1 [-9.6, -3.5] | +5.6 [-2.4, +11.6] |
| final with memory minus the plain glance (added) | -6.3 [-13.1, -0.6] | -8.1 [-17.2, +1.5] | -13.4 [-20.2, -7.6] | -2.1 [-11.9, +7.1] |
| final minus the method as proposed | +29.4 [+12.9, +50.2] | +27.9 [+13.4, +50.0] | +12.5 [-6.1, +36.4] | +15.3 [-0.5, +33.7] |
| final minus the midpoint method | -3.6 [-11.0, +3.5] | +5.7 [-0.8, +13.5] | -7.9 [-10.5, -5.0] | -0.1 [-5.4, +4.0] |
| final minus the large encoder on every frame | -4.4 [-10.0, -0.7] | -0.9 [-4.9, +5.9] | -11.4 [-14.6, -6.7] | -3.0 [-9.7, +2.2] |
| the same, both with memory | +0.2 [-6.8, +4.4] | +8.9 [+4.1, +18.2] | -0.2 [-3.9, +6.9] | +4.3 [-1.3, +9.7] |
| final minus every frame at 448 px | -9.9 [-15.0, -6.5] | -12.9 [-20.1, -4.8] | -5.2 [-8.7, -0.5] | +7.1 [+0.8, +10.8] |

## How the two looks are chosen (final method: same heads, same fusion)

| looks chosen by (no memory / with memory) | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | 45.7 / 20.6 | 28.0 / 13.5 | 46.8 / 23.8 | 52.1 / 34.0 |
| 2 random looks | 50.4 / 35.6 | 39.2 / 26.5 | 43.1 / 26.9 | 50.0 / 36.6 |
| 2 looks by motion | 57.2 / 43.0 | 50.0 / 35.1 | 46.8 / 31.5 | 56.6 / 43.2 |
| 2 looks by attention | 59.3 / 46.8 | 57.1 / 43.8 | 43.0 / 26.6 | n/a |
| 2 looks by EIG | 59.2 / 46.4 | 52.3 / 39.5 | 38.9 / 26.6 | 50.2 / 38.1 |
| EIG decides how many | 53.2 / 42.8 | 46.7 / 35.0 | 32.1 / 22.6 | 43.6 / 34.0 |
| every crop | 28.4 / 25.9 | 27.2 / 25.0 | 18.0 / 16.1 | 20.5 / 18.4 |
| best pair of looks (knows the label, a ceiling) | 79.3 | 71.4 | 60.3 | 71.2 |

| difference, accuracy without memory | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG minus random (prediction: >= 1) | +8.7 [+6.1, +11.9] | +13.0 [+7.3, +19.0] | -4.2 [-6.0, -2.1] | +0.2 [-2.4, +2.1] |
| EIG minus motion | +2.0 [-2.6, +5.8] | +2.3 [-0.3, +4.6] | -7.9 [-11.4, -4.5] | -6.3 [-11.0, -2.4] |
| EIG minus attention | -0.1 [-1.8, +2.3] | -4.8 [-6.8, -3.2] | -4.2 [-7.0, -0.3] | n/a |
| EIG minus every crop | +30.8 [+21.0, +43.3] | +25.1 [+15.1, +38.2] | +20.9 [+12.6, +31.9] | +29.7 [+18.1, +41.8] |
| best pair minus EIG (how far from the best) | +20.1 [+12.6, +27.8] | +19.1 [+12.7, +25.7] | +21.4 [+13.9, +29.7] | +21.0 [+14.6, +27.8] |

## How often a look lands on the animal (clips with a box, a taken look holds at least half of it)

| looks that find the animal | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| 2 random looks | 49% | 49% | 49% | 49% |
| 2 looks by motion | 69% | 69% | 69% | 69% |
| 2 looks by attention | 73% | 86% | 50% | n/a |
| 2 looks by EIG | 88% | 88% | 85% | 86% |

## The prediction of the protocol (without memory)

| prediction | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG beats the glance by >= 2 (interval above 0) and random by >= 1 | met | met | not met | not met |

Met for 2 of 4 families, 3 needed: the prediction fails.

Not pre-registered: the same test with the plain glance in place of the glance of eq. (1).

| prediction | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG beats the plain glance by >= 2 (interval above 0) and random by >= 1 | not met | not met | not met | not met |

Met for 0 of 4 families.
