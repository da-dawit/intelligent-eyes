# DDR test results

## A: as proposed, every crop gets the photo's grade

| | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | 67.8 (kappa 0.651) | 69.1 (kappa 0.671) | 65.2 (kappa 0.602) | 65.8 (kappa 0.611) |
| 2 random looks | 66.3 (kappa 0.679) | 66.7 (kappa 0.684) | 63.8 (kappa 0.643) | 63.9 (kappa 0.653) |
| 2 looks by attention | 66.8 (kappa 0.681) | 68.3 (kappa 0.696) | 63.5 (kappa 0.637) | n/a |
| 2 looks by EIG | 65.4 (kappa 0.682) | 66.1 (kappa 0.689) | 63.3 (kappa 0.657) | 63.2 (kappa 0.663) |
| every crop | 63.3 (kappa 0.670) | 63.1 (kappa 0.678) | 61.9 (kappa 0.648) | 61.7 (kappa 0.669) |
| whole photo at 2x | 71.3 (kappa 0.702) | 71.2 (kappa 0.699) | 64.9 (kappa 0.593) | 65.6 (kappa 0.585) |
| best pair (knows the grade) | 77.8 (kappa 0.801) | 77.4 (kappa 0.797) | 73.7 (kappa 0.756) | 73.9 (kappa 0.768) |
| **EIG - glance**, points | -2.4 [-3.4, -1.5] | -3.1 [-4.0, -2.0] | -1.9 [-2.9, -0.9] | -2.6 [-3.6, -1.6] |
| **EIG - random**, points | -0.9 [-1.4, -0.5] | -0.7 [-1.1, -0.2] | -0.6 [-1.0, -0.2] | -0.7 [-1.1, -0.3] |
| **every crop - glance**, points | -4.5 [-5.6, -3.5] | -6.0 [-7.2, -4.9] | -3.3 [-4.4, -2.2] | -4.0 [-5.1, -2.9] |
| McNemar p, EIG against glance, largest of the seeds | 0.000108 | 2.52e-06 | 0.00536 | 0.000215 |

Against the fixed thresholds: EIG gains at least 2 points over the glance for 0 of 4 encoders (needed: 3). Every crop is not below the glance for 0 of 4. EIG minus random looks is -0.71 points on average (needed: +1).

## B: crop labels from lesion masks

| | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | 67.8 (kappa 0.651) | 69.1 (kappa 0.671) | 65.2 (kappa 0.602) | 65.8 (kappa 0.611) |
| 2 random looks | 67.0 (kappa 0.640) | 68.5 (kappa 0.662) | 64.7 (kappa 0.593) | 65.1 (kappa 0.597) |
| 2 looks by attention | 67.2 (kappa 0.643) | 69.0 (kappa 0.668) | 64.4 (kappa 0.592) | n/a |
| 2 looks by EIG | 66.7 (kappa 0.636) | 68.2 (kappa 0.660) | 64.2 (kappa 0.586) | 64.8 (kappa 0.594) |
| every crop | 66.5 (kappa 0.633) | 68.0 (kappa 0.657) | 64.3 (kappa 0.588) | 64.7 (kappa 0.593) |
| whole photo at 2x | 71.3 (kappa 0.702) | 71.2 (kappa 0.699) | 64.9 (kappa 0.593) | 65.6 (kappa 0.585) |
| best pair (knows the grade) | 71.7 (kappa 0.696) | 72.2 (kappa 0.704) | 68.0 (kappa 0.637) | 68.7 (kappa 0.646) |
| **EIG - glance**, points | -1.2 [-1.8, -0.6] | -0.9 [-1.5, -0.4] | -0.9 [-1.5, -0.4] | -0.9 [-1.5, -0.4] |
| **EIG - random**, points | -0.4 [-0.7, -0.1] | -0.3 [-0.5, -0.0] | -0.4 [-0.7, -0.2] | -0.3 [-0.5, -0.1] |
| **every crop - glance**, points | -1.4 [-2.0, -0.7] | -1.1 [-1.7, -0.6] | -0.9 [-1.4, -0.4] | -1.0 [-1.6, -0.5] |
| McNemar p, EIG against glance, largest of the seeds | 0.0119 | 0.0381 | 0.0279 | 0.063 |

Against the fixed thresholds: EIG gains at least 2 points over the glance for 0 of 4 encoders (needed: 3). Every crop is not below the glance for 0 of 4. EIG minus random looks is -0.34 points on average (needed: +1).
