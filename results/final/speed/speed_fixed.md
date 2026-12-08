# Speed limits (test, run again with the vote fix of docs/vote_fix.md, docs/speed_protocol.md)

684 photos, the 684 test photos of Set2. Accuracy / balanced accuracy (%), mean of 3 seeds. Encoder time per photo on my laptop. Differences in points with the 95% interval from resampling the recording sequences.

## From vanilla to the final method

| method | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla: glance only, heads of the proposal | 57.0 / 41.2 (7 ms) | 55.0 / 40.6 (7 ms) | 60.9 / 42.7 (6 ms) | 54.5 / 47.1 (6 ms) |
| as proposed: 2 looks by EIG, small encoder | 58.4 / 36.6 (20 ms) | 61.3 / 39.3 (20 ms) | 62.0 / 48.9 (17 ms) | 60.3 / 58.5 (18 ms) |
| midpoint method | 57.4 / 39.0 (20 ms) | 55.3 / 38.0 (20 ms) | 67.3 / 51.8 (17 ms) | 62.5 / 61.1 (18 ms) |
| glance only, heads of the final method | 59.1 / 40.8 (7 ms) | 57.1 / 39.1 (7 ms) | 63.3 / 42.9 (6 ms) | 58.2 / 46.6 (6 ms) |
| **final method**: glance by the small encoder, 2 looks by the large one | 56.0 / 29.3 (40 ms) | 56.1 / 32.0 (38 ms) | 70.3 / 54.5 (36 ms) | 68.6 / 66.5 (48 ms) |
| the large encoder on the whole photo (glance only) | 62.4 / 33.1 (17 ms) | 60.2 / 35.6 (16 ms) | 68.6 / 47.0 (15 ms) | 64.2 / 50.4 (21 ms) |
| the whole photo at 448 px, small encoder (B1) | 59.8 / 36.1 (18 ms) | 58.8 / 40.9 (15 ms) | 65.5 / 49.9 (13 ms) | 51.6 / 52.3 (14 ms) |

| final method minus ..., accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla | -0.9 [-6.0, +4.1] | +1.1 [-3.4, +5.4] | +9.4 [+6.5, +12.4] | +14.1 [+10.8, +17.3] |
| the method as proposed | -2.4 [-7.2, +2.1] | -5.2 [-8.9, -1.2] | +8.3 [+4.0, +13.4] | +8.3 [+4.3, +12.5] |
| the midpoint method | -1.4 [-5.4, +2.9] | +0.8 [-2.7, +4.2] | +3.0 [+0.8, +5.4] | +6.1 [+3.7, +8.6] |
| the large encoder on the whole photo | -6.3 [-11.1, -1.5] | -4.1 [-9.9, +1.7] | +1.7 [-3.8, +7.3] | +4.4 [-1.6, +10.4] |
| the whole photo at 448 px | -3.8 [-9.2, +1.3] | -2.7 [-6.9, +1.5] | +4.8 [-0.2, +9.8] | +17.1 [+10.9, +24.3] |

| final method minus ..., balanced accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla | -11.9 [-19.5, -4.3] | -8.6 [-15.4, -1.5] | +11.8 [+6.5, +17.3] | +19.3 [+13.2, +25.2] |
| the method as proposed | -7.3 [-13.4, -1.0] | -7.3 [-11.8, -2.5] | +5.5 [-0.7, +12.1] | +8.0 [+1.8, +14.4] |
| the midpoint method | -9.7 [-16.1, -3.1] | -6.0 [-11.3, -0.6] | +2.7 [-0.4, +6.1] | +5.4 [+1.9, +8.9] |
| the large encoder on the whole photo | -3.8 [-9.2, +1.5] | -3.6 [-9.3, +2.5] | +7.5 [-0.4, +14.8] | +16.1 [+9.4, +23.0] |
| the whole photo at 448 px | -6.8 [-14.3, +0.4] | -8.9 [-14.6, -2.9] | +4.6 [-3.0, +12.5] | +14.2 [+7.1, +21.4] |

## How the two looks are chosen (final method: same heads, same fusion)

| looks chosen by | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | 59.1 / 40.8 | 57.1 / 39.1 | 63.3 / 42.9 | 58.2 / 46.6 |
| 2 random looks (10 draws) | 57.9 / 34.9 | 58.4 / 35.6 | 68.9 / 51.7 | 65.4 / 59.9 |
| 2 looks by attention | 58.3 / 33.5 | 56.8 / 32.5 | 66.3 / 47.1 | n/a |
| 2 looks by EIG | 56.0 / 29.3 | 56.1 / 32.0 | 70.3 / 54.5 | 68.6 / 66.5 |
| EIG decides how many | 55.2 / 25.7 | 54.5 / 29.5 | 70.2 / 53.1 | 67.0 / 64.1 |
| every crop (9 looks) | 56.9 / 25.5 | 59.7 / 30.0 | 71.5 / 51.6 | 72.0 / 67.5 |
| best pair of looks (knows the label, a ceiling) | 76.6 / 49.4 | 78.1 / 51.4 | 84.9 / 68.3 | 87.8 / 80.7 |

| difference, accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG minus random | -1.8 [-3.9, +0.1] | -2.3 [-3.9, -0.7] | +1.4 [+0.2, +2.7] | +3.2 [+1.6, +4.9] |
| EIG minus attention | -2.3 [-4.3, -0.4] | -0.7 [-2.4, +1.0] | +3.9 [+2.0, +6.1] | n/a |
| EIG minus every crop | -0.9 [-3.2, +1.3] | -3.7 [-6.8, -0.9] | -1.2 [-3.3, +0.8] | -3.4 [-5.1, -1.6] |
| best pair minus EIG (how far from the best) | +20.5 [+16.1, +25.1] | +22.0 [+16.7, +27.1] | +14.7 [+10.7, +18.8] | +19.2 [+15.4, +23.0] |

Looks taken on average when EIG decides how many: DINOv2 2.51, DINOv3 1.87, CLIP 2.18, SigLIP 2 0.88.

## How often a look finds the sign (test photos with a sign, a taken look holds at least half of it)

| looks that find the sign | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| 2 random looks | 69% | 69% | 69% | 69% |
| 2 looks by attention | 73% | 89% | 58% | n/a |
| 2 looks by EIG | 96% | 92% | 96% | 97% |
| best pair | 48% | 62% | 73% | 89% |

## Accuracy per class (%), glance only and final method

| class | DINOv2 glance | DINOv2 final | DINOv3 glance | DINOv3 final | CLIP glance | CLIP final | SigLIP 2 glance | SigLIP 2 final |
|---|---|---|---|---|---|---|---|---|
| no sign | 72.9 | 78.6 | 70.6 | 75.6 | 79.7 | 83.9 | 67.0 | 70.4 |
| 50 | 38.8 | 10.5 | 37.2 | 22.5 | 20.2 | 32.2 | 44.2 | 60.9 |
| 70 | 48.2 | 9.2 | 48.6 | 22.1 | 52.6 | 50.2 | 53.0 | 69.1 |
| 80 | 3.1 | 18.8 | 0.0 | 7.8 | 19.3 | 51.6 | 22.4 | 65.6 |
