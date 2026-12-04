# Final results on the test cameras

## DINOv2: glance by dinov2, looks by dinov2l (3 seeds, 3930 clips, 48 cameras)

| method | accuracy | with visit memory | looks | looks with memory | encoder ms |
|---|---|---|---|---|---|
| glance only | 81.7 | 85.1 | 0.00 | 0.00 | 23 / 23 |
| 2 random looks | 83.5 | 89.0 | 2.00 | 2.00 | 56 / 56 |
| 2 looks by motion | 86.5 | 91.5 | 2.00 | 2.00 | 56 / 56 |
| 2 looks by attention | 85.9 | 91.5 | 2.00 | 2.00 | 56 / 56 |
| 2 looks by EIG | 87.9 | 92.7 | 2.00 | 2.00 | 56 / 56 |
| EIG decides how many | 88.1 | 92.6 | 0.80 | 1.70 | 36 / 51 |
| every crop | 87.1 | 91.8 | 62.53 | 62.53 | 597 / 597 |
| every crop, with the shared error (its best version) | 87.6 | 91.8 | | | |

Macro-F1 (%) over the species of the test clips: glance only 48.8 (52.5 with memory), 2 looks by EIG 61.3 (65.3 with memory).

| difference in points [95% over cameras] | no memory | with visit memory |
|---|---|---|
| EIG, 2 looks, against glance only | +6.2 [+4.2, +8.7] | +7.6 [+5.8, +9.4] |
| EIG against random | +4.4 [+3.0, +6.1] | +3.8 [+2.7, +5.5] |
| EIG against motion | +1.4 [+0.5, +2.7] | +1.2 [+0.5, +2.6] |
| EIG against attention | +2.0 [+1.1, +3.0] | +1.2 [+0.6, +2.2] |
| EIG, 2 looks, against every crop | +0.7 [+0.2, +1.2] | +0.9 [+0.1, +1.7] |
| EIG stopping against 2 looks by motion | +1.6 [+0.7, +3.1] | +1.1 [+0.3, +2.6] |

| change removed (one is added back) | 2 looks by EIG | change | with visit memory | change |
|---|---|---|---|---|
| none (final method) | 87.9 | | 92.7 | |
| sharp eye | 86.6 | -1.3 [-2.3, -0.7] | 91.3 | -1.4 [-2.5, -0.7] |
| balanced cameras | 87.8 | -0.1 [-0.7, +0.4] | 92.0 | -0.8 [-1.2, -0.2] |
| two-branch EIG (9) | 87.0 | -0.9 [-1.5, -0.3] | 91.4 | -1.4 [-2.1, -0.7] |
| shared crop error (8) added back | 87.3 | -0.6 [-1.1, -0.3] | 91.8 | -0.9 [-1.6, -0.4] |
| gated fusion (7) | 87.4 | -0.5 [-1.1, -0.1] | 92.2 | -0.6 [-1.0, -0.3] |
| predictor from a guess (10), and (9) | 86.7 | -1.2 [-2.0, -0.7] | 91.1 | -1.6 [-2.4, -1.1] |
| empty class (6), and (7), (9), (10) | 82.0 | -5.8 [-8.4, -4.1] | 82.1 | -10.6 [-14.1, -6.9] |

## DINOv3: glance by dinov3, looks by dinov3l (3 seeds, 3930 clips, 48 cameras)

| method | accuracy | with visit memory | looks | looks with memory | encoder ms |
|---|---|---|---|---|---|
| glance only | 77.9 | 78.0 | 0.00 | 0.00 | 24 / 24 |
| 2 random looks | 81.4 | 86.8 | 2.00 | 2.00 | 56 / 56 |
| 2 looks by motion | 85.5 | 90.8 | 2.00 | 2.00 | 56 / 56 |
| 2 looks by attention | 87.0 | 92.1 | 2.00 | 2.00 | 56 / 56 |
| 2 looks by EIG | 87.0 | 92.0 | 2.00 | 2.00 | 56 / 56 |
| EIG decides how many | 87.3 | 92.1 | 0.93 | 1.13 | 39 / 42 |
| every crop | 87.1 | 92.0 | 62.53 | 62.53 | 596 / 596 |
| every crop, with the shared error (its best version) | 87.0 | 91.7 | | | |

Macro-F1 (%) over the species of the test clips: glance only 41.1 (42.9 with memory), 2 looks by EIG 61.4 (65.3 with memory).

| difference in points [95% over cameras] | no memory | with visit memory |
|---|---|---|
| EIG, 2 looks, against glance only | +9.1 [+7.4, +11.6] | +14.0 [+9.1, +19.2] |
| EIG against random | +5.5 [+4.3, +7.3] | +5.2 [+3.9, +7.0] |
| EIG against motion | +1.5 [+0.7, +2.9] | +1.2 [+0.5, +2.6] |
| EIG against attention | -0.1 [-0.6, +0.5] | -0.1 [-0.7, +0.5] |
| EIG, 2 looks, against every crop | -0.1 [-0.6, +0.5] | +0.1 [-0.4, +0.6] |
| EIG stopping against 2 looks by motion | +1.8 [+0.9, +3.4] | +1.4 [+0.6, +2.9] |

| change removed (one is added back) | 2 looks by EIG | change | with visit memory | change |
|---|---|---|---|---|
| none (final method) | 87.0 | | 92.0 | |
| sharp eye | 84.3 | -2.7 [-3.7, -1.7] | 87.3 | -4.7 [-8.8, -1.4] |
| balanced cameras | 87.3 | +0.3 [-0.1, +0.9] | 92.0 | -0.1 [-0.7, +0.7] |
| two-branch EIG (9) | 86.1 | -0.9 [-1.5, -0.4] | 90.4 | -1.6 [-2.7, -0.5] |
| shared crop error (8) added back | 86.5 | -0.5 [-0.8, -0.2] | 90.8 | -1.2 [-2.0, -0.5] |
| gated fusion (7) | 86.3 | -0.7 [-1.2, -0.2] | 91.4 | -0.6 [-1.2, -0.1] |
| predictor from a guess (10), and (9) | 85.5 | -1.5 [-2.3, -0.9] | 89.9 | -2.1 [-3.3, -1.1] |
| empty class (6), and (7), (9), (10) | 80.6 | -6.3 [-8.7, -4.9] | 81.3 | -10.7 [-13.9, -7.7] |

## CLIP: glance by clip, looks by clipl (3 seeds, 3930 clips, 48 cameras)

| method | accuracy | with visit memory | looks | looks with memory | encoder ms |
|---|---|---|---|---|---|
| glance only | 60.2 | 59.5 | 0.00 | 0.00 | 18 / 18 |
| 2 random looks | 70.9 | 71.8 | 2.00 | 2.00 | 49 / 49 |
| 2 looks by motion | 79.3 | 82.9 | 2.00 | 2.00 | 49 / 49 |
| 2 looks by attention | 72.0 | 72.6 | 2.00 | 2.00 | 49 / 49 |
| 2 looks by EIG | 81.1 | 86.0 | 2.00 | 2.00 | 49 / 49 |
| EIG decides how many | 81.5 | 84.3 | 1.51 | 1.40 | 41 / 40 |
| every crop | 78.5 | 81.7 | 62.53 | 62.53 | 580 / 580 |
| every crop, with the shared error (its best version) | 79.3 | 77.2 | | | |

Macro-F1 (%) over the species of the test clips: glance only 30.3 (32.0 with memory), 2 looks by EIG 50.9 (54.6 with memory).

| difference in points [95% over cameras] | no memory | with visit memory |
|---|---|---|
| EIG, 2 looks, against glance only | +20.9 [+12.6, +32.2] | +26.5 [+14.5, +42.2] |
| EIG against random | +10.2 [+8.5, +11.9] | +14.2 [+8.4, +21.3] |
| EIG against motion | +1.8 [+1.0, +3.0] | +3.1 [+1.3, +4.7] |
| EIG against attention | +9.1 [+6.6, +12.0] | +13.4 [+7.0, +21.6] |
| EIG, 2 looks, against every crop | +2.5 [+1.4, +3.6] | +4.3 [+2.3, +5.6] |
| EIG stopping against 2 looks by motion | +2.3 [+1.4, +3.5] | +1.4 [-0.3, +3.5] |

| change removed (one is added back) | 2 looks by EIG | change | with visit memory | change |
|---|---|---|---|---|
| none (final method) | 81.1 | | 86.0 | |
| sharp eye | 74.7 | -6.4 [-9.7, -3.7] | 74.5 | -11.5 [-22.6, -3.4] |
| balanced cameras | 80.9 | -0.1 [-1.1, +0.6] | 71.9 | -14.1 [-30.8, -2.0] |
| two-branch EIG (9) | 78.8 | -2.3 [-3.1, -1.4] | 81.6 | -4.4 [-7.4, -2.0] |
| shared crop error (8) added back | 78.6 | -2.5 [-3.8, -1.2] | 77.3 | -8.7 [-18.3, -1.8] |
| gated fusion (7) | 78.9 | -2.2 [-2.8, -1.5] | 82.3 | -3.7 [-4.8, -2.2] |
| predictor from a guess (10), and (9) | 77.7 | -3.4 [-5.5, -1.5] | 81.9 | -4.1 [-6.4, -2.0] |
| empty class (6), and (7), (9), (10) | 67.4 | -13.7 [-18.7, -9.4] | 63.1 | -22.9 [-33.3, -13.8] |

## SigLIP 2: glance by siglip2, looks by siglip2so (3 seeds, 3930 clips, 48 cameras)

| method | accuracy | with visit memory | looks | looks with memory | encoder ms |
|---|---|---|---|---|---|
| glance only | 66.8 | 64.2 | 0.00 | 0.00 | 21 / 21 |
| 2 random looks | 74.3 | 80.3 | 2.00 | 2.00 | 63 / 63 |
| 2 looks by motion | 81.6 | 87.2 | 2.00 | 2.00 | 63 / 63 |
| 2 looks by EIG | 83.9 | 89.0 | 2.00 | 2.00 | 63 / 63 |
| EIG decides how many | 84.5 | 89.1 | 1.43 | 1.37 | 51 / 50 |
| every crop | 81.8 | 85.5 | 62.53 | 62.53 | 907 / 907 |
| every crop, with the shared error (its best version) | 82.0 | 84.9 | | | |

Macro-F1 (%) over the species of the test clips: glance only 31.1 (33.2 with memory), 2 looks by EIG 55.6 (58.9 with memory).

| difference in points [95% over cameras] | no memory | with visit memory |
|---|---|---|
| EIG, 2 looks, against glance only | +17.1 [+13.1, +21.2] | +24.8 [+14.1, +38.4] |
| EIG against random | +9.6 [+8.5, +10.8] | +8.7 [+7.1, +11.1] |
| EIG against motion | +2.3 [+1.5, +3.7] | +1.8 [+0.9, +3.3] |
| EIG, 2 looks, against every crop | +2.1 [+0.7, +3.0] | +3.5 [+1.4, +5.0] |
| EIG stopping against 2 looks by motion | +2.9 [+2.1, +4.3] | +1.9 [+0.9, +3.6] |

| change removed (one is added back) | 2 looks by EIG | change | with visit memory | change |
|---|---|---|---|---|
| none (final method) | 83.9 | | 89.0 | |
| sharp eye | 79.0 | -4.9 [-6.1, -3.8] | 82.5 | -6.5 [-10.2, -3.1] |
| balanced cameras | 83.6 | -0.3 [-0.8, +0.5] | 84.2 | -4.8 [-10.1, -0.4] |
| two-branch EIG (9) | 81.8 | -2.1 [-3.3, -0.9] | 87.2 | -1.8 [-3.0, -1.0] |
| shared crop error (8) added back | 82.4 | -1.5 [-2.1, -1.1] | 87.0 | -2.1 [-3.0, -1.4] |
| gated fusion (7) | 82.2 | -1.7 [-2.3, -1.2] | 87.0 | -2.0 [-3.1, -1.1] |
| predictor from a guess (10), and (9) | 80.2 | -3.7 [-6.4, -1.5] | 86.1 | -3.0 [-4.3, -1.8] |
| empty class (6), and (7), (9), (10) | 71.8 | -12.1 [-15.8, -8.7] | 70.8 | -18.2 [-26.0, -11.6] |

## Success metrics of the proposal, final method without memory

| metric | threshold | DINOv2 | DINOv3 | CLIP | SigLIP 2 | result |
|---|---|---|---|---|---|---|
| 1. gain over glance (pts) | >= 2 on 3 of 4 | +6.2 | +9.1 | +20.9 | +17.1 | pass |
| 2. EIG minus random (pts) | >= 1, mean | +4.4 | +5.5 | +10.2 | +9.6 | pass |
| 3. share of the gain of every crop | >= 2/3 | 1.13 | 0.99 | 1.14 | 1.14 | pass |
| 4. information of greedy pair / best pair (dropped at the midpoint) | >= 3/4 | 0.99 | 0.99 | 0.99 | 0.99 | pass |
| 5. Spearman, eq. (3) as in the proposal | >= 0.3, mean | 0.24 | 0.28 | 0.26 | 0.26 | fail |
| 5b. Spearman of the two-branch EIG | reported only | 0.55 | 0.59 | 0.54 | 0.55 | |
| 6. ECE | <= 0.05 | 0.016 | 0.014 | 0.021 | 0.021 | pass |

## Success metrics of the proposal, final method with visit memory

| metric | threshold | DINOv2 | DINOv3 | CLIP | SigLIP 2 | result |
|---|---|---|---|---|---|---|
| 1. gain over glance (pts) | >= 2 on 3 of 4 | +7.6 | +14.0 | +26.5 | +24.8 | pass |
| 2. EIG minus random (pts) | >= 1, mean | +3.8 | +5.2 | +14.2 | +8.7 | pass |
| 3. share of the gain of every crop | >= 2/3 | 1.14 | 1.00 | 1.19 | 1.17 | pass |
| 4. information of greedy pair / best pair (dropped at the midpoint) | >= 3/4 | 0.99 | 0.99 | 0.99 | 0.99 | pass |
| 5. Spearman, eq. (3) as in the proposal | >= 0.3, mean | 0.24 | 0.28 | 0.26 | 0.26 | fail |
| 5b. Spearman of the two-branch EIG | reported only | 0.55 | 0.59 | 0.54 | 0.55 | |
| 6. ECE | <= 0.05 | 0.015 | 0.014 | 0.028 | 0.020 | pass |

## From the proposal to the final method, accuracy (%) with two looks on the same test clips

| | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only, midpoint | 82.1 | 78.9 | 68.4 | 70.4 |
| as proposed | 79.5 | 75.3 | 64.2 | 64.8 |
| midpoint method | 86.1 | 84.1 | 76.4 | 78.9 |
| glance only, final heads | 81.7 | 77.9 | 60.2 | 66.8 |
| final method without memory | 87.9 | 87.0 | 81.1 | 83.9 |
| final method | 92.7 | 92.0 | 86.0 | 89.0 |
| **final - midpoint method**, points | +6.6 [+3.2, +10.1] | +7.9 [+4.6, +11.4] | +9.6 [+6.7, +12.9] | +10.1 [+6.5, +14.0] |
