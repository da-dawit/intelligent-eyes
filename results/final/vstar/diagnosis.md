# V* Bench, diagnosis of step 2

Direct-attribute questions (115). Step 2 is not changed. A window holds the target when it contains the centre of a target box. The oracle runs give one part of the eyes the truth from the boxes of the questions being answered, so they only show which part fails. Every other scalar is still fitted on the other half.

## CLIP (B/16 glances, L/14 looks)

| finding the target | |
|---|---|
| windows that hold the target (what 2 random looks hit) | 28.5% |
| AUC of the preview score for holding the target (before a look) | 0.51 |
| AUC of the look's own score (after the look, used by the gate) | 0.56 |
| the 2 windows with the highest preview score: share that hold the target | 23.0% |
| 2 looks by EIG: share that hold the target | 22.2% |
| 2 looks by attention: share that hold the target | 20.0% |
| gate: share of target windows let in | 3.7% |
| gate: share of other windows let in | 1.1% |

| accuracy (%) | as in step 2 | true gate | true where | true gate and where |
|---|---|---|---|---|
| glance only | 27.8 [20.0, 35.7] | 27.8 [20.0, 35.7] | 27.8 [20.0, 35.7] | 27.8 [20.0, 35.7] |
| 2 random looks | 28.2 [20.3, 36.1] | 30.8 [23.2, 38.5] | 28.2 [20.3, 36.1] | 30.8 [23.2, 38.5] |
| 2 looks by EIG | 27.8 [20.0, 35.7] | 26.1 [18.3, 33.9] | 27.8 [19.1, 35.7] | 33.0 [24.3, 40.9] |
| every crop | 27.8 [19.1, 35.7] | 34.8 [26.1, 43.5] | 27.8 [19.1, 35.7] | 34.8 [26.1, 43.5] |
| the target crop alone | 39.1 [30.4, 47.8] | | | |

With the true gate and where, EIG - random = +2.3 [-3.8, +8.2] points.

## SigLIP 2 (B/16 glances, So400m looks)

| finding the target | |
|---|---|
| windows that hold the target (what 2 random looks hit) | 28.5% |
| AUC of the preview score for holding the target (before a look) | 0.55 |
| AUC of the look's own score (after the look, used by the gate) | 0.61 |
| the 2 windows with the highest preview score: share that hold the target | 31.3% |
| 2 looks by EIG: share that hold the target | 29.1% |
| gate: share of target windows let in | 18.3% |
| gate: share of other windows let in | 2.4% |

| accuracy (%) | as in step 2 | true gate | true where | true gate and where |
|---|---|---|---|---|
| glance only | 26.1 [18.3, 33.9] | 26.1 [18.3, 33.9] | 26.1 [18.3, 33.9] | 26.1 [18.3, 33.9] |
| 2 random looks | 25.6 [17.8, 33.5] | 28.2 [21.0, 35.3] | 25.6 [17.8, 33.5] | 28.2 [21.0, 35.3] |
| 2 looks by EIG | 26.1 [18.3, 33.9] | 27.8 [20.0, 36.5] | 27.0 [19.1, 34.8] | 33.9 [25.2, 42.6] |
| every crop | 27.8 [20.0, 35.7] | 33.9 [25.2, 42.6] | 27.8 [20.0, 35.7] | 33.9 [25.2, 42.6] |
| the target crop alone | 37.4 [28.7, 46.1] | | | |

With the true gate and where, EIG - random = +5.7 [-0.1, +11.1] points.

