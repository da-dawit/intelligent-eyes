# iWildCam test cameras with the vote fix, all four families (docs/iwildcam_fix_protocol.md)

3,930 test clips from 48 cameras, clip accuracy (%) without / with visit memory, mean of 3 seeds. Differences without memory, in points, with the 95% interval from resampling the test cameras. DINOv2 and DINOv3 ran with the fix on the committed features (FDR-027). CLIP and SigLIP 2 ran on large features encoded again on another GPU, so the check row is the committed flags on those new features, and the fix is compared with the check.

| | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| final method, committed | 87.9 / 92.7 | 87.0 / 92.0 | 81.1 / 86.0 | 83.9 / 89.0 |
| final method, committed flags on the new features (check) | 87.9 / 92.7 | 87.0 / 92.0 | 81.1 / 86.0 | 83.9 / 89.0 |
| final method with the vote fix | 88.1 / 92.9 | 87.5 / 92.3 | 81.7 / 87.1 | 84.2 / 89.3 |
| glance only, committed | 81.7 / 85.1 | 77.9 / 78.0 | 60.2 / 59.5 | 66.8 / 64.2 |
| glance only, check | 81.7 / 85.1 | 77.9 / 78.0 | 60.1 / 59.5 | 66.8 / 64.2 |
| glance only with the vote fix | 82.0 / 86.9 | 78.4 / 81.4 | 61.8 / 62.5 | 68.1 / 70.5 |

| difference, points, without memory | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| check minus committed, final method | same run | same run | -0.0 [-0.1, +0.0] | +0.0 [-0.0, +0.1] |
| fix minus check, final method | +0.2 [-0.1, +0.5] | +0.5 [+0.2, +0.8] | +0.6 [+0.2, +1.0] | +0.3 [-0.1, +0.6] |
| with the fix: final minus glance | +6.2 [+4.1, +8.9] | +9.0 [+7.0, +12.2] | +19.9 [+12.3, +29.6] | +16.2 [+13.0, +19.4] |
| with the fix: final minus 2 random looks | +4.3 [+2.9, +6.0] | +5.7 [+4.2, +7.7] | +9.6 [+8.1, +11.1] | +9.2 [+8.2, +10.4] |

| check: same species as the committed run, share of clips | DINOv2 | DINOv3 | CLIP | SigLIP 2 |
|---|---|---|---|---|
| glance only (small features, copied unchanged) | same run | same run | 99.9% | 99.8% |
| final method (large features encoded again) | same run | same run | 99.9% | 99.7% |
