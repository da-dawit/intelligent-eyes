# Final test protocol (written before the test cameras are used for it)

Date: 2026-12-04. Everything below was chosen on training cameras only. Five different splits hold out 10% of the
training cameras as dev cameras, and another 10% to fit the scalars. The test cameras are run once, with exactly
the settings on this page, and every row is reported whatever it shows.

The midpoint results were measured on these same test cameras, so I had already seen them for the midpoint method.
None of the changes below was chosen with them.

## The final method

1. A small frozen encoder glances at every frame (DINOv2-B, DINOv3-B, CLIP-B/16, SigLIP 2-B/16).
2. A larger frozen encoder of the same family takes the looks (DINOv2-L, DINOv3-L, CLIP-L/14, SigLIP 2 So400m).
   The small encoder's tokens decide where, by the two-branch EIG. Two looks per clip.
3. Beliefs are combined by eq. (1) with the fitted R, as at the midpoint.
4. The linear heads weight every training camera equally (`--balance 1`).
5. One output temperature per method, fitted on held-out cameras. It changes how sure a method says it is, never
   what it predicts (checked on the dev cameras, no prediction changed).
6. Visit memory (`eyes/memory.py`) carries the belief from clip to clip of one camera with a Bayes filter.

    --crop-labels boxes --predictor preview --vote-shape none --fusion gated --crop-effect fit --balance 1 --memory --calibrate

## What is reported

- Clip accuracy on the 3,930 test clips, mean of 3 seeds, with intervals from resampling the 48 test cameras.
- Every method with and without visit memory. Every baseline (glance, random, motion, attention, every crop) gets the
  same sharp eye, the same balanced heads, its own temperature and its own visit memory. The high-res baseline (B1) gets
  the same balanced head, without memory.
- Encoder time per clip next to every accuracy, because a pass of the large encoder costs more than one of the small.
- The five success metrics of the proposal with the thresholds fixed there, for the final method without and with memory.
- The method as proposed and the midpoint method next to the final one.

## Ablation, one change removed at a time

| Removed | Setting |
|---|---|
| sharp eye | looks by the small encoder |
| balanced cameras | `--balance 0` |
| visit memory | the same run, methods without `_mem` |
| two-branch EIG (9) | the same run, `eyes_b2` instead of `eyesmix_b2` |
| shared crop error (8) | `--crop-effect none` |
| gated fusion (7) | `--fusion all` |
| look predictor from a guess (10) | `--predictor ridge`, which also removes (9) |
| empty class from boxes (6) | `--crop-labels clip --predictor ridge --fusion all`, which also removes (7), (9) and (10) |

## Tried on the dev cameras and not used

Choosing the two looks together, one error variance per crop, extra noise in R for crops that look like background,
stronger weight decay of the heads, motion and attention as extra inputs when EIG asks where the animal is, DINOv2-g instead of DINOv2-L for the looks, 4x looks from the original photos, and a
memory of everything a camera has seen (it repeated its own mistakes and lost accuracy).

## Boxes and labels

MegaDetector boxes label crops of the training cameras. They are never read at test time. The visit memory uses the
method's own beliefs and the timestamps, no labels, and only clips that have already ended.

## Dev results these choices are based on

5 splits, two looks by EIG, accuracy without and with visit memory: DINOv2 80.0 and 86.9, DINOv3 78.8 and 86.0,
CLIP 68.5 and 73.4, SigLIP 2 71.9 and 75.7. The same method as at the midpoint has 76.9 for DINOv2. Calibration error is
0.034 to 0.039 without memory. With memory it is 0.029 to 0.031 for DINOv2 and DINOv3, and 0.058 and 0.073 for CLIP and
SigLIP 2, above the limit of 0.05. Training the heads for 8, 50 or 100 epochs instead of 25 was not better.
