# CCT-20 protocol (written before any feature or accuracy is computed)

Date: 2026-12-07. A fourth test, on a camera-trap benchmark that other people built to measure generalisation to new
places. So far I have read only the annotation files (to build the clips and count them). No photo has been encoded.

## Why this test, and what I predict

The three tests after iWildCam suggest the looks help when four things hold: the label sits in one place (DDR breaks
this), something trained says where to look (V* breaks this), a 2x look makes the object clear, and there are enough
training images for the heads (speed limits break the last two). CCT-20 meets all four: one animal per clip, human
boxes on the training photos, a median animal of about 90 px in a look (57 px on iWildCam), and 5,522 training clips.
So this test checks two things: does the iWildCam result hold on another team's data, and does the four-condition
rule predict when the looks help?

Prediction, fixed now. Without visit memory, the final method (2 looks by EIG) beats the glance with the same heads by
at least 2 points with the 95% interval above 0, and beats 2 random looks by at least 1 point, for at least 3 of the 4
encoder families. These are the thresholds of success metrics 1 and 2 of my proposal. I expect a smaller gain than on
iWildCam, because the animals are larger and the glance already sees more of them.

## Data

CCT-20 (Beery, Van Horn and Perona, ECCV 2018), Caltech Camera Traps on LILA, the benchmark images resized to at most
1024 px on a side (`eccv_18_all_images_sm.tar.gz`) and the published split files (`eccv_18_annotations.tar.gz`).

| split | file | locations | clips | frames |
|---|---|---|---|---|
| train | train_annotations.json | 10 | 5,522 | 13,538 |
| scalars | trans_val_annotations.json | 1 (new) | 534 | 1,600 |
| test | trans_test_annotations.json | 9 (new) | 8,255 | 21,461 |

The cis splits (same locations as training) are not used. Clips are built as for iWildCam (`build_cct` in
`eyes/data.py`): a clip is one sequence (bursts of up to 3 frames, 2.56 on average), clips that name two species or
none are dropped, and species are the 15 classes of the benchmark. The location plays the camera. Test clips of a
species never seen in training are left out, as on iWildCam.

## How the data enters the method

- The human boxes of the training photos play the part of the MegaDetector boxes on iWildCam (crop labels only, never
  read for a test or scalar photo). CCT labels whole sequences, so a frame with the species but no box is left out of
  crop training, like a frame on iWildCam where MegaDetector found nothing.
- The scalars (temperatures, look predictor, R, shrinkage, gate, memory) are fitted on the official trans_val
  location (`--held valid`), not on 10% of the training locations, because there are only 10 training locations.
  The heads train on all training clips.
- Visit memory uses the capture times of the photos (`hours` in frames.csv).
- Views as everywhere: the frame squashed to 448 x 448, glance at 224 px, a look one of the 9 half-side windows (2x).

## Runs, 3 seeds each (0, 1, 2), the same encoders and flags as the final iWildCam test

| run | flags (all with `--held valid`) | glance | looks | read |
|---|---|---|---|---|
| as proposed | none | small | small | `glance` (vanilla), `eyes_b2` |
| midpoint | `--crop-labels boxes --predictor preview --vote-shape none --fusion gated --crop-effect fit` | small | small | `eyesmix_b2` |
| final | `--crop-labels boxes --predictor preview --vote-shape none --calibrate --fusion gated --crop-effect none --balance 1 --memory` | small | large | every method, with and without memory |
| large on every frame | the final flags | large | large | `glance`, `glance_mem` |

Families: DINOv2 (B glances, L looks), DINOv3 (B, L), CLIP (B/16, L/14), SigLIP 2 (B/16, So400m). The final run also
gives 2 random, motion and attention looks, EIG decides how many, every crop, the best pair (knows the label, a
ceiling), and the whole frame at 448 px (B1).

## What is reported

- Clip accuracy on the test clips, mean of 3 seeds, and balanced accuracy (mean of the per-species accuracies), with
  and without memory.
- Differences with 95% intervals from resampling the 9 test locations (2000 resamples, seed 0). Nine is few, so the
  intervals are wide.
- Vanilla, the method as proposed, the midpoint method and the final method, and the final method against the large
  encoder on every frame and the whole frame at 448 px.
- Within the final method: EIG against random, motion, attention and every crop, and the best pair minus EIG.
- How often a look lands on the animal (a taken look holds at least half of a box), from the test boxes, only to
  describe what happened.
- Encoder time per clip on my laptop (latency_mac.json), as on iWildCam.
- The prediction above, met or not, for each family.

## Rules

No setting changes after this page is committed. Features are computed once on a rented RTX 5090. Before the test runs
I run the final flags once on the scalar location only to check that the code runs (`--dev` splits trans_val in two),
and choose nothing from it. Every row is reported whatever it shows. A bug found after the test run is fixed, the run
repeated, and both numbers reported.

## Addendum, 2026-12-08, after the dev check and before any test number

The dev check showed the glance of the final run far below its own head (4.6% against 17 to 22% of frames right for
DINOv2). Eq. (1) adds up the frame votes log q - log pi, so with a flat head (temperatures of 3 to 6 on the new
location) each frame pushes toward the rarest training species. Nothing above changes, and every row is still
reported. I add one baseline: the plain glance (`scripts/plain_glance.py`), the same glance head with its log
probabilities averaged over the frames of a clip, no prior division and no temperature. It is reported next to the
protocol rows with "final minus the plain glance", and the prediction is also checked against it, marked as not
pre-registered.
