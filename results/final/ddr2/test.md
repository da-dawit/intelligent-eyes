# DDR second attempt, test photos

Looks by the large encoder at 448 px. Accuracy (%) and quadratic kappa, mean of 3 seeds.

| | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | 67.9 (0.647) | 69.2 (0.670) | 65.5 (0.608) | 65.9 (0.613) |
| 2 random looks | 67.7 (0.689) | 68.7 (0.700) | 64.1 (0.639) | 63.6 (0.638) |
| 2 looks by attention | 67.7 (0.691) | 69.7 (0.709) | 63.4 (0.628) | n/a |
| 2 looks by EIG | 67.0 (0.693) | 68.1 (0.708) | 63.2 (0.645) | 63.1 (0.647) |
| EIG decides how many | 68.6 (0.695) | 68.3 (0.698) | 64.4 (0.643) | 64.3 (0.642) |
| every crop | 64.8 (0.682) | 65.9 (0.692) | 62.3 (0.645) | 61.6 (0.649) |
| whole photo at 448 px, small encoder | 71.4 (0.703) | 71.8 (0.704) | 65.3 (0.598) | 65.7 (0.588) |
| best pair (knows the grade) | 78.5 (0.801) | 78.5 (0.804) | 74.0 (0.753) | 74.4 (0.771) |
| **EIG - glance**, points | -0.9 [-2.0, +0.2] | -1.1 [-2.3, -0.1] | -2.4 [-3.4, -1.3] | -2.8 [-3.9, -1.7] |
| **EIG - random**, points | -0.6 [-1.2, -0.1] | -0.6 [-1.2, -0.1] | -0.9 [-1.4, -0.4] | -0.5 [-1.0, +0.0] |
| **every crop - glance**, points | -3.1 [-4.2, -1.9] | -3.3 [-4.5, -2.1] | -3.3 [-4.4, -2.2] | -4.3 [-5.5, -3.1] |
| McNemar p, EIG against glance, largest of the seeds | 0.365 | 0.142 | 8.45e-05 | 1.3e-05 |

EIG gains at least 2 points over the glance for 0 of 4 encoders (needed: 3). EIG minus random looks is -0.66 points on average (needed: +1).
