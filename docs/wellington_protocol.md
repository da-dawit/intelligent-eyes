# Wellington Camera Traps protocol (written before any feature or accuracy is computed)

Date: 2026-12-08. A fresh test of the method with the vote fix (`docs/vote_fix.md`), on camera-trap photos I have not
used before. So far I have read only the annotation files and the MegaDetector results, to build the clips and count
them. No photo has been encoded or looked at.

## Why this test, and what I predict

The CCT-20 test failed as committed and showed a bug in how a vote is built. With the fix, run again on CCT-20, the
method met its prediction, but those test clips had been seen. This test has not been seen. It is in the setting the
method is for (one animal per clip, a trained guess of where to look, enough training photos), on another place,
other cameras and other species.

Predictions, fixed now, both without visit memory, for the final method with the vote fix:

1. It beats the glance with the same heads by at least 2 points with the 95% interval above 0, and 2 random looks by
   at least 1 point, for at least 3 of the 4 encoder families (success metrics 1 and 2 of my proposal, as on CCT-20).
2. It beats the plain glance (the same glance head, frames averaged, no prior) by at least 2 points with the 95%
   interval above 0, and 2 random looks by at least 1 point, for at least 3 of the 4 families.

Birds are three quarters of the test clips and many are small in the frame, so I expect the looks to help, but the
majority class makes accuracy easy to get without them. Balanced accuracy is reported too.

## Data

Wellington Camera Traps (Anton et al., 2018), LILA: 270,450 photos from camera locations around Wellington, New
Zealand. Every trigger takes a burst of 3 photos, and the whole burst has one label.

- Metadata `wellington_camera_traps.json` (COCO Camera Traps, version 1.01) and the MegaDetector v5a results with
  repeat-detection elimination that LILA publishes
  (`wellington-camera-traps_images_mdv5a.0.0_results.filtered_rde_0.150_0.850_10_0.200.json`).
- Photos downloaded one by one from the unzipped folder on Google Cloud and saved at most 1024 px on a side
  (`scripts/fetch_images.py`). The method squashes every frame to 448 px anyway.
- Clips (`build_wellington` in `eyes/data.py`): a clip is one burst. Bursts labelled empty or unclassifiable are
  dropped, as on iWildCam, and so are bursts with a photo without a capture time (3,852, the visit memory needs one).
  Each location keeps its first 80 bursts in time, so busy cameras do not fill the set and visits stay in order. A
  random 30% of the locations (numpy seed 0) is the test set.

| split | locations | clips | frames |
|---|---|---|---|
| train | 149 | 10,255 | 30,651 |
| test | 64 | 4,129 | 12,289 |

15 species (bird, cat, deer, dog, goat, hare, hedgehog, mouse, mustelid, norway rat, pig, possum, rabbit, rat, ship
rat), numbered in alphabetical order as given. Test clips of a species with no training clip are left out.

## How the data enters the method

- The MegaDetector boxes label the training crops, exactly as on iWildCam (a crop holds the animal if it holds at
  least half of a box with confidence 0.5 or more). They are never read for a test photo.
- The scalars are fitted on 10% of the training locations, as on iWildCam. The heads train on the other 90%.
- Visit memory uses the capture times.
- Views as everywhere: the frame squashed to 448 x 448, glance at 224 px, a look one of the 9 half-side windows (2x).

## Runs, 3 seeds each (0, 1, 2), all with `--vote-prior tempered` unless said

| run | flags | glance | looks | read |
|---|---|---|---|---|
| as proposed | the fix only | small | small | `glance` (vanilla), `eyes_b2` |
| midpoint | `--crop-labels boxes --predictor preview --vote-shape none --fusion gated --crop-effect fit` | small | small | `eyesmix_b2` |
| final | `--crop-labels boxes --predictor preview --vote-shape none --calibrate --fusion gated --crop-effect none --balance 1 --memory` | small | large | every method |
| final without the fix | the final flags, no `--vote-prior` | small | large | `eyesmix_b2`, for comparison |
| large on every frame | the final flags | large | large | `glance`, `glance_mem` |
| plain glance | `scripts/plain_glance.py --dataset wellington --held train` | small | none | `glance_plain` |

Families: DINOv2 (B glances, L looks), DINOv3 (B, L), CLIP (B/16, L/14), SigLIP 2 (B/16, So400m). Runner
`scripts/wellington.sh`, tables `scripts/summarize_cct.py --dataset wellington --fixed`.

## What is reported

The tables of the CCT-20 test: accuracy and balanced accuracy with and without memory, differences with 95% intervals
from resampling the 64 test locations (2000 resamples, seed 0), EIG against random, motion, attention and every crop,
the best pair, how often a look lands on the animal (from the MegaDetector boxes of the test photos, only to
describe), encoder time per clip on my laptop, and both predictions, met or not, for each family.

## Rules

No setting changes after this page is committed. Features are computed once on a rented RTX 4090. Before the test I
run the final flags once with `--dev` (another 10% of the training locations is scored) to check that the code runs,
and choose nothing from it. Every row is reported whatever it shows. A bug found after the test is fixed, the run
repeated, and both numbers reported.
