# DDR second attempt, validation photos

Accuracy (%) on the half that fits nothing, mean of 5 random halves.

| looks by | look size | method | DINOv2 | DINOv3 | CLIP | SigLIP 2 | mean |
|---|---|---|---|---|---|---|---|
| small | 224 | glance only | 80.6 | 81.3 | 79.6 | 80.0 | 80.39 |
| small | 224 | 2 random looks | 78.8 | 79.1 | 76.4 | 76.6 | 77.74 |
| small | 224 | 2 looks by attention | 78.8 | 79.4 | 76.0 | n/a | 78.08 |
| small | 224 | 2 looks by EIG | 77.8 | 77.8 | 74.9 | 74.6 | 76.26 |
| small | 224 | every crop | 76.7 | 75.0 | 73.3 | 72.6 | 74.39 |
| small | 448 | glance only | 80.6 | 81.3 | 79.6 | 80.0 | 80.39 |
| small | 448 | 2 random looks | 80.4 | 80.2 | 75.9 | 76.8 | 78.32 |
| small | 448 | 2 looks by attention | 80.1 | 80.6 | 75.0 | n/a | 78.57 |
| small | 448 | 2 looks by EIG | 79.6 | 79.5 | 74.8 | 75.4 | 77.31 |
| small | 448 | every crop | 78.7 | 77.2 | 72.7 | 74.5 | 75.78 |
| small | 896 | glance only | 80.6 | 81.3 | 79.6 | 80.0 | 80.39 |
| small | 896 | 2 random looks | 79.2 | 78.6 | 75.8 | 77.3 | 77.75 |
| small | 896 | 2 looks by attention | 79.2 | 79.5 | 75.8 | n/a | 78.16 |
| small | 896 | 2 looks by EIG | 78.1 | 77.7 | 74.8 | 75.9 | 76.61 |
| small | 896 | every crop | 77.0 | 75.8 | 73.5 | 74.5 | 75.20 |
| large | 224 | glance only | 80.6 | 81.3 | 79.6 | 80.0 | 80.39 |
| large | 224 | 2 random looks | 79.6 | 80.2 | 78.9 | 77.1 | 78.95 |
| large | 224 | 2 looks by attention | 78.0 | 80.2 | 78.2 | n/a | 78.80 |
| large | 224 | 2 looks by EIG | 78.3 | 79.9 | 77.5 | 75.6 | 77.81 |
| large | 224 | every crop | 75.8 | 78.4 | 76.5 | 73.6 | 76.07 |
| large | 448 | glance only | 80.6 | 81.3 | 79.6 | 80.0 | 80.39 |
| large | 448 | 2 random looks | 81.0 | 80.9 | 77.1 | 75.9 | 78.71 |
| large | 448 | 2 looks by attention | 80.1 | 81.2 | 77.6 | n/a | 79.63 |
| large | 448 | 2 looks by EIG | 79.9 | 79.9 | 76.9 | 75.3 | 78.02 |
| large | 448 | every crop | 78.6 | 79.1 | 75.2 | 72.8 | 76.41 |

Highest mean accuracy of two EIG looks: the large encoder at 448 px (78.02). This variant goes to the test.
