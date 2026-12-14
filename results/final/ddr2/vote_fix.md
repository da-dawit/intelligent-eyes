# DDR second attempt, test photos, with the vote fix

The same run as test.md with `--vote-prior tempered` and nothing else changed (docs/vote_fix.md). These test photos were seen before, so it is a repeat after a bug fix, not a fresh test.

Looks by the large encoder at 448 px. Accuracy (%) and quadratic kappa, mean of 3 seeds.

| | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | 68.2 (0.641) | 69.4 (0.667) | 65.7 (0.602) | 66.2 (0.611) |
| 2 random looks | 67.3 (0.691) | 68.4 (0.701) | 63.5 (0.645) | 62.2 (0.650) |
| 2 looks by attention | 67.3 (0.693) | 69.7 (0.710) | 62.7 (0.633) | n/a |
| 2 looks by EIG | 66.5 (0.699) | 67.7 (0.710) | 62.1 (0.648) | 60.7 (0.660) |
| EIG decides how many | 68.0 (0.698) | 68.3 (0.699) | 63.9 (0.649) | 62.1 (0.651) |
| every crop | 63.4 (0.685) | 64.8 (0.699) | 60.8 (0.660) | 58.3 (0.661) |
| whole photo at 448 px, small encoder | 71.5 (0.692) | 72.1 (0.702) | 65.2 (0.577) | 65.6 (0.579) |
| best pair (knows the grade) | 78.4 (0.801) | 78.6 (0.805) | 73.6 (0.757) | 73.0 (0.778) |
| **EIG - glance**, points | -1.6 [-2.8, -0.5] | -1.8 [-2.9, -0.7] | -3.5 [-4.6, -2.4] | -5.5 [-6.7, -4.3] |
| **EIG - random**, points | -0.8 [-1.3, -0.2] | -0.8 [-1.3, -0.2] | -1.3 [-1.8, -0.8] | -1.4 [-2.0, -0.9] |
| **every crop - glance**, points | -4.8 [-6.0, -3.7] | -4.7 [-5.9, -3.4] | -4.8 [-6.0, -3.7] | -7.9 [-9.1, -6.6] |
| McNemar p, EIG against glance, largest of the seeds | 0.0138 | 0.00655 | 3.03e-08 | 6.67e-18 |

EIG gains at least 2 points over the glance for 0 of 4 encoders (needed: 3). EIG minus random looks is -1.07 points on average (needed: +1).

## With the fix minus as committed, points

| | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only | +0.3 [+0.0, +0.5] | +0.2 [-0.1, +0.5] | +0.1 [-0.1, +0.3] | +0.3 [+0.1, +0.5] |
| 2 random looks | -0.4 [-0.5, -0.3] | -0.3 [-0.3, -0.2] | -0.6 [-0.8, -0.5] | -1.4 [-1.7, -1.1] |
| 2 looks by EIG | -0.5 [-0.9, -0.2] | -0.4 [-0.7, -0.1] | -1.0 [-1.4, -0.6] | -2.4 [-2.9, -1.8] |
| every crop | -1.5 [-1.9, -1.0] | -1.1 [-1.5, -0.7] | -1.5 [-1.9, -1.0] | -3.3 [-4.0, -2.6] |
