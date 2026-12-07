# Speed limits (test, docs/speed_protocol.md)

684 photos, the 684 test photos of Set2. Accuracy / balanced accuracy (%), mean of 3 seeds. Encoder time per photo on my laptop. Differences in points with the 95% interval from resampling the recording sequences.

## From vanilla to the final method

| method | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla: glance only, heads of the proposal | 47.8 / 42.5 (7 ms) | 43.8 / 36.8 (7 ms) | 52.5 / 43.4 (6 ms) | 42.1 / 46.3 (6 ms) |
| as proposed: 2 looks by EIG, small encoder | 40.4 / 33.9 (20 ms) | 39.6 / 36.5 (20 ms) | 42.8 / 44.1 (17 ms) | 39.5 / 55.3 (18 ms) |
| midpoint method | 47.9 / 38.7 (20 ms) | 45.8 / 36.7 (20 ms) | 60.1 / 53.5 (17 ms) | 49.8 / 57.0 (18 ms) |
| glance only, heads of the final method | 47.2 / 41.1 (7 ms) | 43.8 / 36.9 (7 ms) | 52.2 / 42.3 (6 ms) | 41.5 / 44.7 (6 ms) |
| **final method**: glance by the small encoder, 2 looks by the large one | 45.5 / 31.8 (40 ms) | 45.7 / 33.6 (38 ms) | 60.0 / 50.5 (36 ms) | 49.2 / 51.2 (48 ms) |
| the large encoder on the whole photo (glance only) | 57.1 / 39.5 (17 ms) | 48.6 / 36.2 (16 ms) | 64.9 / 49.5 (15 ms) | 49.0 / 49.3 (21 ms) |
| the whole photo at 448 px, small encoder (B1) | 53.3 / 35.9 (18 ms) | 50.6 / 40.7 (15 ms) | 55.0 / 48.0 (13 ms) | 41.5 / 50.7 (14 ms) |

| final method minus ..., accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla | -2.3 [-7.4, +2.8] | +1.9 [-1.9, +5.7] | +7.5 [+4.4, +11.1] | +7.1 [+3.5, +10.9] |
| the method as proposed | +5.0 [-0.5, +10.4] | +6.1 [+2.3, +9.9] | +17.2 [+11.5, +23.5] | +9.6 [+3.5, +16.1] |
| the midpoint method | -2.4 [-6.2, +1.5] | -0.1 [-3.0, +2.7] | -0.1 [-3.0, +2.8] | -0.6 [-3.5, +2.6] |
| the large encoder on the whole photo | -11.6 [-18.5, -4.9] | -2.9 [-10.8, +5.2] | -4.9 [-12.3, +2.7] | +0.1 [-7.7, +8.2] |
| the whole photo at 448 px | -7.8 [-13.8, -1.9] | -4.9 [-9.2, -0.6] | +5.0 [-1.3, +11.2] | +7.7 [+2.1, +13.4] |

| final method minus ..., balanced accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| vanilla | -10.7 [-19.3, -1.6] | -3.3 [-9.1, +2.9] | +7.1 [+1.3, +13.3] | +4.9 [-1.5, +11.3] |
| the method as proposed | -2.1 [-9.3, +5.5] | -3.0 [-7.5, +1.7] | +6.4 [+0.1, +13.5] | -4.1 [-12.0, +4.0] |
| the midpoint method | -7.0 [-13.2, -0.5] | -3.1 [-7.6, +1.6] | -3.0 [-6.6, +0.8] | -5.8 [-9.3, -2.1] |
| the large encoder on the whole photo | -7.7 [-14.2, -1.2] | -2.7 [-9.9, +4.9] | +1.0 [-8.8, +10.2] | +1.9 [-5.8, +9.3] |
| the whole photo at 448 px | -4.1 [-12.3, +3.6] | -7.1 [-12.2, -2.0] | +2.5 [-4.8, +10.6] | +0.5 [-7.1, +8.7] |

## How the two looks are chosen (final method: same heads, same fusion)

| looks chosen by | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | 47.2 / 41.1 | 43.8 / 36.9 | 52.2 / 42.3 | 41.5 / 44.7 |
| 2 random looks (10 draws) | 47.6 / 37.7 | 47.3 / 36.2 | 59.0 / 49.6 | 48.5 / 51.8 |
| 2 looks by attention | 47.4 / 36.0 | 45.8 / 33.0 | 55.9 / 45.0 | n/a |
| 2 looks by EIG | 45.5 / 31.8 | 45.7 / 33.6 | 60.0 / 50.5 | 49.2 / 51.2 |
| EIG decides how many | 44.2 / 29.3 | 46.3 / 32.1 | 60.6 / 48.3 | 48.9 / 48.9 |
| every crop (9 looks) | 47.6 / 28.2 | 51.4 / 32.3 | 63.3 / 46.9 | 53.6 / 45.6 |
| best pair of looks (knows the label, a ceiling) | 81.9 / 64.6 | 82.1 / 63.1 | 85.7 / 71.0 | 87.6 / 74.1 |

| difference, accuracy | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| EIG minus random | -2.2 [-4.4, -0.1] | -1.6 [-3.2, +0.0] | +1.0 [-0.6, +2.5] | +0.7 [-1.1, +2.5] |
| EIG minus attention | -1.9 [-4.2, +0.2] | -0.0 [-1.9, +1.9] | +4.1 [+1.6, +6.7] | n/a |
| EIG minus every crop | -2.1 [-4.8, +0.4] | -5.7 [-9.2, -2.5] | -3.3 [-6.1, -0.6] | -4.4 [-7.6, -1.0] |
| best pair minus EIG (how far from the best) | +36.5 [+31.2, +41.9] | +36.4 [+30.2, +42.2] | +25.7 [+20.6, +30.8] | +38.5 [+32.4, +44.2] |

Looks taken on average when EIG decides how many: DINOv2 1.84, DINOv3 3.25, CLIP 2.24, SigLIP 2 2.23.

## How often a look finds the sign (test photos with a sign, a taken look holds at least half of it)

| looks that find the sign | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| 2 random looks | 69% | 69% | 69% | 69% |
| 2 looks by attention | 73% | 89% | 58% | n/a |
| 2 looks by EIG | 96% | 93% | 96% | 97% |
| best pair | 61% | 67% | 73% | 85% |

## Accuracy per class (%), glance only and final method

| class | DINOv2 glance | DINOv2 final | DINOv3 glance | DINOv3 final | CLIP glance | CLIP final | SigLIP 2 glance | SigLIP 2 final |
|---|---|---|---|---|---|---|---|---|
| no sign | 50.6 | 57.3 | 47.8 | 55.1 | 60.2 | 68.5 | 38.1 | 48.0 |
| 50 | 52.7 | 20.9 | 49.6 | 36.0 | 22.5 | 33.3 | 56.2 | 45.3 |
| 70 | 54.6 | 18.1 | 48.6 | 30.1 | 57.0 | 45.4 | 50.2 | 51.0 |
| 80 | 6.2 | 30.7 | 1.6 | 13.0 | 29.7 | 54.7 | 34.4 | 60.4 |
