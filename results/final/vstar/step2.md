# V* Bench, step 2 of docs/vstar_protocol.md: the zero-shot eyes

Accuracy (%) with 95% intervals over questions. Two looks unless said otherwise. Each half of the questions is answered with scalars fitted on the other half. The target crop knows where the answer is.

## CLIP (B/16 glances, L/14 looks)

Fitted on the other half: beta 0.10, sigma2 0.45, lambda 0.0; beta 0.02, sigma2 0.44, lambda 0.0.

| | direct attributes | relative position |
|---|---|---|
| glance only | 27.8 [20.0, 35.7] | 43.4 [32.9, 55.3] |
| 2 random looks | 28.2 [20.3, 36.1] | 44.9 [34.3, 55.8] |
| 2 looks by attention | 27.8 [19.1, 35.7] | 44.7 [34.2, 56.6] |
| 2 looks by EIG | 27.8 [20.0, 35.7] | 44.7 [34.2, 55.3] |
| every crop | 27.8 [19.1, 35.7] | 47.4 [36.8, 57.9] |
| the target crop (knows where) | 39.1 [30.4, 47.8] | 47.4 [36.8, 57.9] |
| **EIG - glance**, points | +0.0 [+0.0, +0.0] | +1.3 [+0.0, +3.9] |
| **EIG - random**, points | -0.3 [-1.7, +0.8] | -0.1 [-2.8, +2.9] |
| **EIG - attention**, points | +0.0 [-2.6, +2.6] | +0.0 [-3.9, +3.9] |

## SigLIP 2 (B/16 glances, So400m looks)

Fitted on the other half: beta 0.62, sigma2 0.53, lambda 0.3; beta 0.69, sigma2 0.38, lambda 0.1.

| | direct attributes | relative position |
|---|---|---|
| glance only | 26.1 [18.3, 33.9] | 47.4 [36.8, 57.9] |
| 2 random looks | 25.6 [17.8, 33.5] | 47.1 [36.4, 57.9] |
| 2 looks by EIG | 26.1 [18.3, 33.9] | 47.4 [36.8, 57.9] |
| every crop | 27.8 [20.0, 35.7] | 42.1 [31.6, 53.9] |
| the target crop (knows where) | 37.4 [28.7, 46.1] | 39.5 [28.9, 50.0] |
| **EIG - glance**, points | +0.0 [-2.6, +2.6] | +0.0 [+0.0, +0.0] |
| **EIG - random**, points | +0.5 [-0.8, +2.5] | +0.3 [+0.0, +0.7] |

