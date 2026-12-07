# Speed-limit protocol (written before any accuracy is computed)

Date: 2026-12-07. This replaces V* Bench as the third test of the project. V* needed the method to work with no
training data, and the method relies on trained heads. So far I have only read the annotation files (to rebuild the
split and to count the photos and the sign sizes below). No feature has been computed.

## The question

On a benchmark that was built for "look at the whole image, then zoom in" methods by other people, before this
project existed, how do these compare?

1. vanilla: the small encoder on the whole photo with a linear head (glance only)
2. the method as proposed
3. the midpoint method
4. the final method

And within the final method, how does EIG compare with other ways of choosing the two looks, up to the best pair
of looks that could have been chosen?

## Data

The speed-limit subset of the Swedish Traffic Signs dataset (Larsson and Felsberg, 2011), built exactly as in
`scripts/speed_limits.py` of Katharopoulos and Fleuret (ICML 2019, github.com/idiap/attention-sampling), seed 0.
Their script decides every photo and label. Set1 gives the training photos, Set2 the test photos. A photo is kept
if it has no sign (class "no sign"), or if its most visible and largest speed-limit sign is VISIBLE (class 50, 70
or 80). Signs marked MISC_SIGNS are ignored. Photos with other signs but no speed limit are dropped. The annotation
files match the md5 sums in their script.

| | no sign | 50 | 70 | 80 | all |
|---|---|---|---|---|---|
| training (Set1) | 486 | 79 | 123 | 59 | 747 |
| test (Set2) | 451 | 86 | 83 | 64 | 684 |

The photos are 1280 x 960. The median sign is 44 px wide in training and 40 px in test (14 to 168 px). In the
glance (the photo at 224 px) a median sign is about 7 px wide, and in a look about 15 px.

## How the photos enter the method (nothing is tuned)

- Every photo is a clip of one frame.
- The part of the camera is played by the recording sequence, the number in front of "Image" in the file name
  (207 sequences in training, 117 in test). The held-out 10% that fits the scalars, the camera balancing and the
  intervals all use it. Photos of one sequence come from the same stretch of road and are not independent.
- The sign boxes of the annotations play the part of the MegaDetector boxes on iWildCam. They label the crops of
  the training photos and are never read for a test photo. A visible speed-limit sign of the photo's class is a box
  with confidence 1. Any other speed-limit sign (another class, or not visible) gets confidence 0.3, so a crop that
  touches it is left out of training instead of being called empty. Every crop of a photo with no sign is empty.
  Other signs (give way, pedestrian crossing and so on) are not boxes, so a crop that shows only those is empty.
  The published methods use only the photo label. The boxes are a difference I declare, and the method as proposed
  does not use them.
- Visit memory is not used. It needs one camera seen again and again over time, and these are single photos. The
  motion baseline is not run either, because it needs frames over time.
- Views exactly as everywhere else: the photo squashed to 448 x 448, the glance at 224 px, a look one of the 9
  half-side windows at 224 px (2x).

## Runs, 3 seeds each (0, 1, 2), the same encoders as the final test

Families: DINOv2 (B glances, L looks), DINOv3 (B, L), CLIP (B/16, L/14), SigLIP 2 (B/16, So400m).

| run | flags | glance | looks | method read |
|---|---|---|---|---|
| as proposed | none (every crop gets the photo's label) | small | small | `eyes_b2`, and its `glance` |
| midpoint | `--crop-labels boxes --predictor preview --vote-shape none --fusion gated --crop-effect fit` | small | small | `eyesmix_b2` |
| final | `--crop-labels boxes --predictor preview --vote-shape none --calibrate --fusion gated --crop-effect none --balance 1` | small | large | `eyesmix_b2`, and its `glance` |
| large on every photo | the final flags | large | large | `glance` |

The final run also gives, with the same heads and fusion: 2 random looks (10 draws), 2 looks by attention (not for
SigLIP 2, which has no CLS token), EIG decides how many, every crop, the best pair of looks (over all 36 pairs, it
knows the label, so it is a ceiling and not a method), and the whole photo at 448 px in one pass by the small
encoder (B1, its own head).

## What is reported

- Accuracy on the 684 test photos, as in the published papers, mean of 3 seeds.
- Balanced accuracy, the mean of the four per-class accuracies, because two thirds of the test photos have no sign.
- Differences with a 95% interval from resampling the 117 test sequences (2000 resamples, seed 0).
- Encoder time per photo on my laptop (latency_mac.json).
- How often the looks find the sign: on test photos with a sign, the share where a taken look holds at least half
  of the sign box, for EIG, attention and random. This reads the test boxes, only to describe what happened.
- Headline: final minus vanilla, final minus the method as proposed, final minus the midpoint method, and EIG
  minus random, attention and every crop. Also the best pair minus EIG, which is how far EIG is from the best it
  could do.
- The published numbers, as context only: those methods train whole networks on the full 1280 x 960 photos, and
  mine are frozen encoders with linear heads.

## Rules

No threshold, and nothing on this page changes after the first test run. Before it I run the final flags once with
`--dev` on training sequences only, to check that the code runs. No setting is chosen from it. Every row is
reported whatever it shows. If a bug is found after the test run, it is fixed, the run is repeated, and both
numbers are reported.

What I expect, written now: the looks help the three sign classes and the final method beats vanilla. I do not know
whether a 15 px sign is enough to tell 50, 70 and 80 apart, so the gain may be small.
