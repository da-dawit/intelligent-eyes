# Speed limits (dev check, docs/speed_protocol.md)

75 photos, training sequences held out as a dev set (a check that the code runs). Accuracy / balanced accuracy (%), mean of 3 seeds. Encoder time per photo on my laptop. Differences in points with the 95% interval from resampling the recording sequences.

## From vanilla to the final method

| method | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla: glance only, heads of the proposal | n/a (7 ms) | n/a (7 ms) | n/a (6 ms) | n/a (6 ms) |
| as proposed: 2 looks by EIG, small encoder | n/a (20 ms) | n/a (20 ms) | n/a (17 ms) | n/a (18 ms) |
| midpoint method | n/a (20 ms) | n/a (20 ms) | n/a (17 ms) | n/a (18 ms) |
| glance only, heads of the final method | 69.8 / 59.1 (7 ms) | 71.6 / 52.4 (7 ms) | 65.8 / 49.1 (6 ms) | 74.7 / 62.6 (6 ms) |
| **final method**: glance by the small encoder, 2 looks by the large one | 63.6 / 43.4 (40 ms) | 70.7 / 50.4 (38 ms) | 68.9 / 54.2 (36 ms) | 74.7 / 60.6 (48 ms) |
| the large encoder on the whole photo (glance only) | n/a (17 ms) | n/a (16 ms) | n/a (15 ms) | n/a (21 ms) |
| the whole photo at 448 px, small encoder (B1) | 74.7 / 58.0 (18 ms) | 70.2 / 53.1 (15 ms) | 72.0 / 59.4 (13 ms) | 73.8 / 59.7 (14 ms) |

| final method minus ..., accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla | n/a | n/a | n/a | n/a |
| the method as proposed | n/a | n/a | n/a | n/a |
| the midpoint method | n/a | n/a | n/a | n/a |
| the large encoder on the whole photo | n/a | n/a | n/a | n/a |
| the whole photo at 448 px | -11.1 [-18.3, -4.3] | +0.4 [-5.4, +6.5] | -3.1 [-14.0, +6.8] | +0.9 [-6.7, +8.5] |

| final method minus ..., balanced accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla | n/a | n/a | n/a | n/a |
| the method as proposed | n/a | n/a | n/a | n/a |
| the midpoint method | n/a | n/a | n/a | n/a |
| the large encoder on the whole photo | n/a | n/a | n/a | n/a |
| the whole photo at 448 px | -14.6 [-24.9, -5.5] | -2.7 [-10.4, +4.4] | -5.2 [-20.2, +7.3] | +0.9 [-9.4, +9.2] |

## How the two looks are chosen (final method: same heads, same fusion)

| looks chosen by | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | 69.8 / 59.1 | 71.6 / 52.4 | 65.8 / 49.1 | 74.7 / 62.6 |
| 2 random looks (10 draws) | 65.6 / 48.1 | 71.2 / 51.2 | 69.1 / 54.6 | 73.8 / 60.3 |
| 2 looks by attention | 64.9 / 44.9 | 68.9 / 46.2 | 68.9 / 55.7 | n/a |
| 2 looks by EIG | 63.6 / 43.4 | 70.7 / 50.4 | 68.9 / 54.2 | 74.7 / 60.6 |
| EIG decides how many | 63.6 / 43.8 | 70.2 / 48.0 | 68.9 / 53.1 | 75.1 / 62.1 |
| every crop (9 looks) | 63.6 / 40.2 | 70.2 / 47.3 | 70.2 / 52.5 | 72.9 / 55.6 |
| best pair of looks (knows the label, a ceiling) | 81.3 / 60.4 | 79.6 / 59.1 | 81.3 / 64.7 | 83.1 / 67.4 |

| difference, accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG minus random | -2.0 [-4.6, +0.1] | -0.6 [-2.3, +1.2] | -0.2 [-5.5, +4.2] | +0.8 [-2.3, +4.4] |
| EIG minus attention | -1.3 [-4.4, +1.6] | +1.8 [+0.0, +4.3] | -0.0 [-5.9, +4.8] | n/a |
| EIG minus every crop | +0.0 [-4.3, +4.6] | +0.4 [-2.1, +3.2] | -1.3 [-5.2, +2.9] | +1.8 [-1.0, +5.0] |
| best pair minus EIG (how far from the best) | +17.8 [+10.8, +25.5] | +8.9 [+3.5, +15.7] | +12.4 [+7.6, +18.7] | +8.4 [+3.0, +14.6] |

Looks taken on average when EIG decides how many: DINOv2 1.00, DINOv3 1.60, CLIP 1.80, SigLIP 2 0.66.

## How often a look finds the sign (test photos with a sign, a taken look holds at least half of it)

| looks that find the sign | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| 2 random looks | 62% | 62% | 62% | 62% |
| 2 looks by attention | 76% | 84% | 21% | n/a |
| 2 looks by EIG | 98% | 98% | 99% | 96% |
| best pair | 48% | 40% | 60% | 70% |

## Accuracy per class (%), glance only and final method

| class | DINOv2 glance | DINOv2 final | DINOv3 glance | DINOv3 final | CLIP glance | CLIP final | SigLIP 2 glance | SigLIP 2 final |
|---|---|---|---|---|---|---|---|---|
| no sign | 78.0 | 81.2 | 89.7 | 89.7 | 82.4 | 85.5 | 87.7 | 89.9 |
| 50 | 64.6 | 25.0 | 27.8 | 25.0 | 27.8 | 13.9 | 71.5 | 41.0 |
| 70 | 26.7 | 15.6 | 11.1 | 11.1 | 15.6 | 30.6 | 26.1 | 32.8 |
| 80 | 87.5 | 25.0 | 100.0 | 87.5 | 75.0 | 100.0 | 87.5 | 87.5 |
