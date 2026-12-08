# Wellington Camera Traps (dev check, with the vote fix, docs/wellington_protocol.md)

1040 clips, another 10% of the training locations (a check that the code runs), 3.00 frames per clip. Accuracy / balanced accuracy (%), mean of 3 seeds. Encoder time per clip on my laptop. Differences in points with the 95% interval from resampling the locations.

## From vanilla to the final method

| method | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla: glance only, heads of the proposal | n/a (10 ms) | n/a (10 ms) | n/a (8 ms) | n/a (9 ms) |
| as proposed: 2 looks by EIG, small encoder | n/a (23 ms) | n/a (24 ms) | n/a (19 ms) | n/a (21 ms) |
| midpoint method | n/a (23 ms) | n/a (24 ms) | n/a (19 ms) | n/a (21 ms) |
| glance only, heads of the final method | 84.0 / 44.9 (10 ms) | 84.3 / 46.0 (10 ms) | 81.2 / 39.0 (8 ms) | 80.4 / 38.3 (9 ms) |
| plain glance: the same heads, frames averaged, no prior division | n/a (10 ms) | n/a (10 ms) | n/a (8 ms) | n/a (9 ms) |
| **final method** without memory | 87.7 / 55.2 (43 ms) | 88.6 / 59.9 (42 ms) | 84.5 / 49.4 (39 ms) | 83.5 / 52.3 (51 ms) |
| final method without the vote fix | n/a (43 ms) | n/a (42 ms) | n/a (39 ms) | n/a (51 ms) |
| glance only with visit memory | 83.1 / 46.7 (10 ms) | 83.5 / 45.8 (10 ms) | 80.7 / 39.8 (8 ms) | 78.6 / 38.9 (9 ms) |
| **final method** with visit memory | 86.7 / 57.4 (43 ms) | 87.9 / 59.5 (42 ms) | 81.9 / 52.1 (39 ms) | 79.2 / 53.7 (51 ms) |
| the large encoder on every frame | n/a (29 ms) | n/a (29 ms) | n/a (29 ms) | n/a (45 ms) |
| the large encoder on every frame, with memory | n/a (29 ms) | n/a (29 ms) | n/a (29 ms) | n/a (45 ms) |
| every frame at 448 px, small encoder (B1, time not measured) | 87.6 / 55.5 | 88.2 / 53.4 | 82.3 / 36.5 | 78.1 / 31.0 |

| difference, accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| final minus vanilla | n/a | n/a | n/a | n/a |
| final minus the glance with the same heads (prediction: >= 2) | +3.7 [+2.4, +5.3] | +4.2 [+2.6, +6.0] | +3.3 [+1.9, +4.7] | +3.1 [+1.9, +4.3] |
| final minus the glance, both with memory | +3.6 [+2.2, +5.4] | +4.5 [+2.4, +6.8] | +1.2 [-1.0, +3.3] | +0.6 [-2.1, +2.9] |
| final minus the plain glance (prediction 2: >= 2) | n/a | n/a | n/a | n/a |
| final with memory minus the plain glance | n/a | n/a | n/a | n/a |
| final minus the method as proposed | n/a | n/a | n/a | n/a |
| final minus the midpoint method | n/a | n/a | n/a | n/a |
| final minus the large encoder on every frame | n/a | n/a | n/a | n/a |
| the same, both with memory | n/a | n/a | n/a | n/a |
| final minus every frame at 448 px | +0.1 [-2.0, +2.2] | +0.3 [-1.2, +1.9] | +2.2 [-0.9, +5.0] | +5.3 [+0.8, +10.1] |
| final minus the final without the vote fix | n/a | n/a | n/a | n/a |

| difference, balanced accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| final minus vanilla | n/a | n/a | n/a | n/a |
| final minus the glance with the same heads (prediction: >= 2) | +10.3 [+6.2, +13.9] | +13.8 [+7.9, +18.4] | +10.3 [+6.6, +14.1] | +14.0 [+9.2, +18.1] |
| final minus the glance, both with memory | +10.7 [+6.9, +14.2] | +13.7 [+8.1, +18.2] | +12.3 [+8.2, +15.7] | +14.8 [+9.5, +19.2] |
| final minus the plain glance (prediction 2: >= 2) | n/a | n/a | n/a | n/a |
| final with memory minus the plain glance | n/a | n/a | n/a | n/a |
| final minus the method as proposed | n/a | n/a | n/a | n/a |
| final minus the midpoint method | n/a | n/a | n/a | n/a |
| final minus the large encoder on every frame | n/a | n/a | n/a | n/a |
| the same, both with memory | n/a | n/a | n/a | n/a |
| final minus every frame at 448 px | -0.2 [-5.1, +3.8] | +6.4 [+0.6, +11.2] | +12.9 [+5.7, +20.0] | +21.3 [+13.7, +29.2] |
| final minus the final without the vote fix | n/a | n/a | n/a | n/a |

## How the two looks are chosen (final method: same heads, same fusion)

| looks chosen by (no memory / with memory) | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | 84.0 / 83.1 | 84.3 / 83.5 | 81.2 / 80.7 | 80.4 / 78.6 |
| 2 random looks | 85.8 / 85.0 | 86.4 / 86.1 | 82.6 / 80.8 | 82.2 / 79.3 |
| 2 looks by motion | 87.9 / 86.5 | 88.1 / 88.0 | 85.1 / 83.4 | 84.9 / 81.2 |
| 2 looks by attention | 85.2 / 84.1 | 86.1 / 85.9 | 83.1 / 81.4 | n/a |
| 2 looks by EIG | 87.7 / 86.7 | 88.6 / 87.9 | 84.5 / 81.9 | 83.5 / 79.2 |
| EIG decides how many | 87.8 / 86.4 | 88.3 / 87.6 | 84.2 / 82.3 | 83.3 / 79.3 |
| every crop | 86.6 / 83.2 | 88.5 / 86.9 | 75.1 / 58.9 | 77.1 / 61.1 |
| best pair of looks (knows the label, a ceiling) | 93.9 | 93.9 | 91.2 | 91.9 |

| difference, accuracy without memory | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG minus random (prediction: >= 1) | +1.9 [+1.0, +2.8] | +2.2 [+1.1, +3.3] | +1.9 [+1.0, +2.8] | +1.3 [+0.6, +2.1] |
| EIG minus motion | -0.2 [-1.1, +0.6] | +0.4 [-0.3, +1.1] | -0.6 [-1.4, +0.1] | -1.5 [-2.3, -0.6] |
| EIG minus attention | +2.5 [+1.4, +3.7] | +2.4 [+1.3, +3.7] | +1.4 [+0.6, +2.3] | n/a |
| EIG minus every crop | +1.2 [-0.1, +2.4] | +0.1 [-0.8, +0.9] | +9.4 [+7.3, +11.6] | +6.3 [+4.2, +8.5] |
| best pair minus EIG (how far from the best) | +6.2 [+4.4, +8.3] | +5.3 [+4.0, +6.9] | +6.7 [+5.3, +8.3] | +8.4 [+6.7, +10.4] |

## How often a look lands on the animal (clips with a box, a taken look holds at least half of it)

| looks that find the animal | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| 2 random looks | 47% | 47% | 47% | 47% |
| 2 looks by motion | 79% | 79% | 79% | 79% |
| 2 looks by attention | 35% | 53% | 49% | n/a |
| 2 looks by EIG | 80% | 75% | 74% | 67% |

## The prediction of the protocol (without memory)

| prediction | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG beats the glance by >= 2 (interval above 0) and random by >= 1 | met | met | met | met |

Met for 4 of 4 families, 3 needed: the prediction holds.

The second prediction of the protocol: the same test with the plain glance in place of the glance of eq. (1).

| prediction | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG beats the plain glance by >= 2 (interval above 0) and random by >= 1 | not met | not met | not met | not met |

Met for 0 of 4 families, 3 needed: it fails.
