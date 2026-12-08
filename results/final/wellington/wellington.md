# Wellington Camera Traps (test, with the vote fix, docs/wellington_protocol.md)

4127 clips, the test clips of the 64 new locations, 2.98 frames per clip. Accuracy / balanced accuracy (%), mean of 3 seeds. Encoder time per clip on my laptop. Differences in points with the 95% interval from resampling the locations.

## From vanilla to the final method

| method | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla: glance only, heads of the proposal | 90.7 / 47.1 (10 ms) | 90.9 / 41.6 (10 ms) | 91.3 / 39.7 (8 ms) | 87.5 / 39.3 (9 ms) |
| as proposed: 2 looks by EIG, small encoder | 88.5 / 48.6 (23 ms) | 87.3 / 49.0 (24 ms) | 87.4 / 46.5 (19 ms) | 75.3 / 42.7 (21 ms) |
| midpoint method | 93.2 / 52.2 (23 ms) | 92.5 / 49.0 (24 ms) | 92.4 / 46.0 (19 ms) | 89.0 / 44.0 (21 ms) |
| glance only, heads of the final method | 90.8 / 47.6 (10 ms) | 90.9 / 43.0 (10 ms) | 91.0 / 41.0 (8 ms) | 87.4 / 40.3 (9 ms) |
| plain glance: the same heads, frames averaged, no prior division | 90.9 / 47.4 (10 ms) | 90.8 / 42.6 (10 ms) | 91.3 / 40.8 (8 ms) | 87.8 / 39.3 (9 ms) |
| **final method** without memory | 94.4 / 61.5 (43 ms) | 94.0 / 53.4 (42 ms) | 93.7 / 49.3 (39 ms) | 91.6 / 50.2 (51 ms) |
| final method without the vote fix | 92.7 / 61.0 (43 ms) | 93.0 / 53.1 (42 ms) | 92.3 / 49.5 (39 ms) | 90.0 / 51.9 (51 ms) |
| glance only with visit memory | 90.4 / 48.2 (10 ms) | 90.6 / 43.5 (10 ms) | 90.5 / 41.6 (8 ms) | 86.3 / 39.5 (9 ms) |
| **final method** with visit memory | 94.2 / 62.4 (43 ms) | 94.0 / 53.4 (42 ms) | 93.1 / 49.2 (39 ms) | 90.1 / 49.9 (51 ms) |
| the large encoder on every frame | 92.1 / 49.0 (29 ms) | 92.0 / 48.0 (28 ms) | 91.2 / 43.3 (29 ms) | 92.3 / 51.1 (45 ms) |
| the large encoder on every frame, with memory | 91.9 / 48.6 (29 ms) | 92.0 / 48.5 (28 ms) | 90.6 / 43.5 (29 ms) | 92.2 / 51.5 (45 ms) |
| every frame at 448 px, small encoder (B1, time not measured) | 94.0 / 52.6 | 93.2 / 50.3 | 90.0 / 40.2 | 87.9 / 33.6 |

| difference, accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| final minus vanilla | +3.7 [+2.4, +5.2] | +3.1 [+1.7, +5.3] | +2.4 [+1.4, +3.7] | +4.1 [+2.6, +5.6] |
| final minus the glance with the same heads (prediction: >= 2) | +3.6 [+2.5, +4.8] | +3.1 [+1.9, +4.6] | +2.7 [+1.7, +3.8] | +4.1 [+2.9, +5.4] |
| final minus the glance, both with memory | +3.8 [+2.6, +5.1] | +3.3 [+2.0, +4.9] | +2.6 [+1.4, +3.9] | +3.7 [+2.3, +5.2] |
| final minus the plain glance (prediction 2: >= 2) | +3.5 [+2.5, +4.7] | +3.2 [+1.9, +4.7] | +2.4 [+1.4, +3.4] | +3.8 [+2.6, +5.0] |
| final with memory minus the plain glance | +3.3 [+2.1, +4.7] | +3.1 [+1.8, +4.7] | +1.8 [+0.8, +2.8] | +2.3 [+0.9, +3.8] |
| final minus the method as proposed | +5.9 [+3.9, +8.2] | +6.7 [+3.8, +10.1] | +6.3 [+4.5, +8.5] | +16.2 [+13.7, +18.8] |
| final minus the midpoint method | +1.1 [+0.5, +2.0] | +1.5 [+0.6, +2.8] | +1.3 [+0.5, +2.2] | +2.6 [+1.5, +3.8] |
| final minus the large encoder on every frame | +2.2 [+0.9, +3.6] | +2.0 [+0.1, +4.7] | +2.5 [+1.1, +4.1] | -0.8 [-2.4, +0.7] |
| the same, both with memory | +2.3 [+0.9, +3.8] | +2.0 [+0.0, +4.9] | +2.5 [+0.8, +4.7] | -2.1 [-4.5, -0.1] |
| final minus every frame at 448 px | +0.4 [-1.1, +2.8] | +0.8 [-0.4, +2.0] | +3.6 [+2.0, +5.5] | +3.7 [+2.0, +5.5] |
| final minus the final without the vote fix | +1.6 [+1.1, +2.2] | +1.0 [+0.6, +1.5] | +1.4 [+1.0, +1.8] | +1.6 [+1.2, +2.0] |

| difference, balanced accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| final minus vanilla | +14.4 [+5.0, +29.5] | +11.8 [+6.5, +18.1] | +9.6 [+5.7, +13.9] | +10.9 [+6.9, +15.1] |
| final minus the glance with the same heads (prediction: >= 2) | +13.9 [+4.6, +28.8] | +10.4 [+5.1, +16.5] | +8.4 [+4.7, +12.5] | +9.9 [+6.5, +13.6] |
| final minus the glance, both with memory | +14.2 [+4.4, +29.1] | +9.9 [+4.8, +15.5] | +7.6 [+3.9, +11.8] | +10.4 [+6.6, +15.0] |
| final minus the plain glance (prediction 2: >= 2) | +14.1 [+4.5, +28.9] | +10.8 [+5.6, +16.7] | +8.5 [+4.7, +12.6] | +10.9 [+7.2, +14.8] |
| final with memory minus the plain glance | +15.0 [+4.7, +29.9] | +10.8 [+5.9, +16.0] | +8.4 [+4.3, +12.9] | +10.6 [+6.9, +14.2] |
| final minus the method as proposed | +12.9 [-1.4, +29.4] | +4.4 [-4.7, +14.0] | +2.9 [-5.2, +10.5] | +7.5 [-4.1, +18.8] |
| final minus the midpoint method | +9.3 [-0.3, +25.0] | +4.3 [+0.7, +9.8] | +3.3 [+1.5, +5.1] | +6.1 [+3.2, +9.4] |
| final minus the large encoder on every frame | +12.5 [+1.3, +27.7] | +5.4 [-0.1, +12.1] | +6.1 [+2.9, +9.6] | -1.0 [-7.9, +5.8] |
| the same, both with memory | +13.8 [+2.3, +28.9] | +4.8 [-0.8, +11.7] | +5.7 [+2.8, +8.8] | -1.6 [-8.7, +5.3] |
| final minus every frame at 448 px | +8.9 [-2.4, +25.3] | +3.0 [-3.2, +9.8] | +9.1 [+4.7, +14.1] | +16.6 [+9.7, +25.1] |
| final minus the final without the vote fix | +0.5 [+0.1, +1.0] | +0.2 [-1.1, +1.6] | -0.1 [-1.2, +0.6] | -1.8 [-5.2, +0.2] |

## How the two looks are chosen (final method: same heads, same fusion)

| looks chosen by (no memory / with memory) | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | 90.8 / 90.4 | 90.9 / 90.6 | 91.0 / 90.5 | 87.4 / 86.3 |
| 2 random looks | 92.7 / 92.7 | 92.7 / 92.6 | 92.2 / 91.7 | 89.8 / 88.5 |
| 2 looks by motion | 93.9 / 93.9 | 94.2 / 94.1 | 94.2 / 93.5 | 92.2 / 91.0 |
| 2 looks by attention | 91.8 / 91.4 | 92.2 / 92.0 | 92.4 / 91.8 | n/a |
| 2 looks by EIG | 94.4 / 94.2 | 94.0 / 94.0 | 93.7 / 93.1 | 91.6 / 90.1 |
| EIG decides how many | 94.1 / 94.0 | 94.2 / 93.9 | 93.6 / 93.1 | 91.3 / 90.0 |
| every crop | 94.3 / 93.5 | 94.7 / 94.3 | 86.6 / 78.2 | 87.5 / 77.8 |
| best pair of looks (knows the label, a ceiling) | 97.9 | 97.5 | 97.8 | 96.9 |

| difference, accuracy without memory | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG minus random (prediction: >= 1) | +1.6 [+1.2, +2.2] | +1.3 [+0.8, +2.0] | +1.5 [+0.9, +2.0] | +1.8 [+1.2, +2.4] |
| EIG minus motion | +0.5 [-0.1, +1.1] | -0.2 [-0.7, +0.5] | -0.5 [-1.0, +0.1] | -0.7 [-1.2, -0.2] |
| EIG minus attention | +2.6 [+1.8, +3.5] | +1.8 [+0.9, +2.8] | +1.3 [+0.8, +1.8] | n/a |
| EIG minus every crop | +0.0 [-0.6, +0.7] | -0.7 [-1.6, -0.0] | +7.1 [+5.3, +9.0] | +4.1 [+2.0, +6.1] |
| best pair minus EIG (how far from the best) | +3.5 [+2.6, +4.5] | +3.5 [+2.4, +4.7] | +4.1 [+3.2, +5.1] | +5.4 [+4.1, +6.8] |

## How often a look lands on the animal (clips with a box, a taken look holds at least half of it)

| looks that find the animal | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| 2 random looks | 49% | 49% | 49% | 49% |
| 2 looks by motion | 79% | 79% | 79% | 79% |
| 2 looks by attention | 35% | 57% | 46% | n/a |
| 2 looks by EIG | 81% | 75% | 72% | 72% |

## The prediction of the protocol (without memory)

| prediction | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG beats the glance by >= 2 (interval above 0) and random by >= 1 | met | met | met | met |

Met for 4 of 4 families, 3 needed: the prediction holds.

The second prediction of the protocol: the same test with the plain glance in place of the glance of eq. (1).

| prediction | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG beats the plain glance by >= 2 (interval above 0) and random by >= 1 | met | met | met | met |

Met for 4 of 4 families, 3 needed: it holds.
