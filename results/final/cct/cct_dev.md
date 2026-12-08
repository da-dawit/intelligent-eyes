# CCT-20 (dev check, docs/cct_protocol.md)

267 clips, the scalar location, half fits and half is scored (a check that the code runs), 2.99 frames per clip. Accuracy / balanced accuracy (%), mean of 3 seeds. Encoder time per clip on my laptop. Differences in points with the 95% interval from resampling the locations.

## From vanilla to the final method

| method | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla: glance only, heads of the proposal | n/a (10 ms) | n/a (10 ms) | n/a (8 ms) | n/a (9 ms) |
| as proposed: 2 looks by EIG, small encoder | n/a (23 ms) | n/a (24 ms) | n/a (19 ms) | n/a (21 ms) |
| midpoint method | n/a (23 ms) | n/a (24 ms) | n/a (19 ms) | n/a (21 ms) |
| glance only, heads of the final method | 4.6 / 8.1 (10 ms) | 4.4 / 8.0 (10 ms) | 12.6 / 13.6 (8 ms) | 32.0 / 30.6 (9 ms) |
| plain glance: the same heads, frames averaged, no prior division (added) | 19.5 / 30.7 (10 ms) | 18.4 / 27.1 (10 ms) | 24.2 / 23.7 (8 ms) | 39.0 / 32.2 (9 ms) |
| **final method** without memory | 32.8 / 29.8 (43 ms) | 26.3 / 30.2 (42 ms) | 10.2 / 13.2 (39 ms) | 30.7 / 27.4 (51 ms) |
| glance only with visit memory | 3.2 / 6.9 (10 ms) | 3.4 / 7.7 (10 ms) | 10.2 / 11.1 (8 ms) | 25.3 / 26.4 (9 ms) |
| **final method** with visit memory | 29.3 / 26.6 (43 ms) | 22.8 / 25.3 (42 ms) | 8.9 / 11.9 (39 ms) | 25.3 / 22.2 (51 ms) |
| the large encoder on every frame | n/a (29 ms) | n/a (28 ms) | n/a (29 ms) | n/a (45 ms) |
| the large encoder on every frame, with memory | n/a (29 ms) | n/a (28 ms) | n/a (29 ms) | n/a (45 ms) |
| every frame at 448 px, small encoder (B1, time not measured) | 35.2 / 50.3 | 39.8 / 42.5 | 15.5 / 16.1 | 20.1 / 20.9 |

| difference, accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| final minus vanilla | n/a | n/a | n/a | n/a |
| final minus the glance with the same heads (prediction: >= 2) | +28.2 [+28.2, +28.2] | +22.0 [+22.0, +22.0] | -2.4 [-2.4, -2.4] | -1.2 [-1.2, -1.2] |
| final minus the glance, both with memory | +26.1 [+26.1, +26.1] | +19.5 [+19.5, +19.5] | -1.4 [-1.4, -1.4] | +0.0 [+0.0, +0.0] |
| final minus the plain glance (added) | +13.4 [+13.4, +13.4] | +8.0 [+8.0, +8.0] | -14.0 [-14.0, -14.0] | -8.2 [-8.2, -8.2] |
| final with memory minus the plain glance (added) | +9.9 [+9.9, +9.9] | +4.5 [+4.5, +4.5] | -15.4 [-15.4, -15.4] | -13.6 [-13.6, -13.6] |
| final minus the method as proposed | n/a | n/a | n/a | n/a |
| final minus the midpoint method | n/a | n/a | n/a | n/a |
| final minus the large encoder on every frame | n/a | n/a | n/a | n/a |
| the same, both with memory | n/a | n/a | n/a | n/a |
| final minus every frame at 448 px | -2.4 [-2.4, -2.4] | -13.5 [-13.5, -13.5] | -5.2 [-5.2, -5.2] | +10.6 [+10.6, +10.6] |

| difference, balanced accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| final minus vanilla | n/a | n/a | n/a | n/a |
| final minus the glance with the same heads (prediction: >= 2) | +21.7 [+21.7, +21.7] | +22.2 [+22.2, +22.2] | -0.4 [-0.4, -0.4] | -3.1 [-3.1, -3.1] |
| final minus the glance, both with memory | +19.7 [+19.7, +19.7] | +17.6 [+17.6, +17.6] | +0.9 [+0.9, +0.9] | -4.2 [-4.2, -4.2] |
| final minus the plain glance (added) | -0.9 [-0.9, -0.9] | +3.1 [+3.1, +3.1] | -10.4 [-10.4, -10.4] | -4.8 [-4.8, -4.8] |
| final with memory minus the plain glance (added) | -4.1 [-4.1, -4.1] | -1.8 [-1.8, -1.8] | -11.8 [-11.8, -11.8] | -10.0 [-10.0, -10.0] |
| final minus the method as proposed | n/a | n/a | n/a | n/a |
| final minus the midpoint method | n/a | n/a | n/a | n/a |
| final minus the large encoder on every frame | n/a | n/a | n/a | n/a |
| the same, both with memory | n/a | n/a | n/a | n/a |
| final minus every frame at 448 px | -20.5 [-20.5, -20.5] | -12.3 [-12.3, -12.3] | -2.9 [-2.9, -2.9] | +6.5 [+6.5, +6.5] |

## How the two looks are chosen (final method: same heads, same fusion)

| looks chosen by (no memory / with memory) | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | 4.6 / 3.2 | 4.4 / 3.4 | 12.6 / 10.2 | 32.0 / 25.3 |
| 2 random looks | 18.9 / 15.5 | 13.8 / 10.9 | 13.4 / 10.2 | 30.1 / 23.9 |
| 2 looks by motion | 25.2 / 22.1 | 17.6 / 15.4 | 13.9 / 11.2 | 31.7 / 27.3 |
| 2 looks by attention | 28.0 / 24.1 | 26.2 / 21.0 | 14.0 / 11.1 | n/a |
| 2 looks by EIG | 32.8 / 29.3 | 26.3 / 22.8 | 10.2 / 8.9 | 30.7 / 25.3 |
| EIG decides how many | 25.7 / 24.0 | 23.0 / 19.1 | 5.9 / 5.0 | 23.0 / 18.2 |
| every crop | 7.2 / 6.9 | 4.5 / 3.7 | 1.2 / 1.2 | 2.7 / 1.7 |
| best pair of looks (knows the label, a ceiling) | 57.1 | 46.4 | 27.0 | 49.4 |

| difference, accuracy without memory | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG minus random (prediction: >= 1) | +13.9 [+13.9, +13.9] | +12.6 [+12.6, +12.6] | -3.1 [-3.1, -3.1] | +0.6 [+0.6, +0.6] |
| EIG minus motion | +7.6 [+7.6, +7.6] | +8.7 [+8.7, +8.7] | -3.6 [-3.6, -3.6] | -1.0 [-1.0, -1.0] |
| EIG minus attention | +4.9 [+4.9, +4.9] | +0.1 [+0.1, +0.1] | -3.7 [-3.7, -3.7] | n/a |
| EIG minus every crop | +25.6 [+25.6, +25.6] | +21.8 [+21.8, +21.8] | +9.0 [+9.0, +9.0] | +28.0 [+28.0, +28.0] |
| best pair minus EIG (how far from the best) | +24.2 [+24.2, +24.2] | +20.1 [+20.1, +20.1] | +16.7 [+16.7, +16.7] | +18.7 [+18.7, +18.7] |

## How often a look lands on the animal (clips with a box, a taken look holds at least half of it)

| looks that find the animal | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| 2 random looks | 53% | 53% | 53% | 53% |
| 2 looks by motion | 62% | 62% | 62% | 62% |
| 2 looks by attention | 55% | 81% | 40% | n/a |
| 2 looks by EIG | 87% | 85% | 87% | 84% |

## The prediction of the protocol (without memory)

| prediction | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG beats the glance by >= 2 (interval above 0) and random by >= 1 | met | met | not met | not met |

Met for 2 of 4 families, 3 needed: the prediction fails.

Not pre-registered: the same test with the plain glance in place of the glance of eq. (1).

| prediction | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG beats the plain glance by >= 2 (interval above 0) and random by >= 1 | met | met | not met | not met |

Met for 2 of 4 families.
