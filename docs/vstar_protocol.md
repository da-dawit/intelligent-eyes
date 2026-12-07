# V* Bench protocol (written before any accuracy is computed)

Date: 2026-12-07. V* Bench is the stretch goal of the proposal: zero-shot, no threshold. This page fixes what I
measure before I measure it. So far I have only read the annotation files (format, boxes, option texts).

## The question

V* Bench asks about small objects in large photos. Can the eyes, which glance at the whole photo and then zoom
2x into a few crops, answer more of these questions than the glance alone, without any training on V*?

## Data

V* Bench (Wu and Xie, CVPR 2024), Hugging Face `craigwu/vstar_bench`, revision d9ae62c903da0c98336e85c5ee89cd863b04b4da.
115 direct-attribute questions (2 to 4 options) and 76 relative-position questions (2 options), one photo each.
In the annotation files the first option is the correct one, and each question names its target objects and gives
their boxes. The other two folders (OCR, GPT4V-hard) are not part of the benchmark and are not used.

## Fixed settings

- Two families have a text tower and are used: CLIP (B/16 glances, L/14 looks) and SigLIP 2 (B/16 glances,
  So400m looks). DINOv2 and DINOv3 have no text tower.
- Views as for the DDR looks: the photo is squashed to a square. The glance is the whole photo at 224 px, a look is
  one of the 9 half-side windows at 224 px (2x).
- The vote of a view for option y is the zero-shot log probability over the options, log softmax(s cos(v, t_y)),
  with t_y the text embedding of the option sentence as written and s the model's own logit scale. The prior over
  options is uniform.
- 95% intervals come from resampling the questions (2000 resamples, seed 0).

## Step 1: is there anything to gain at 2x?

Computed first, for both families and both question types:

- glance only
- the crop that holds the target (the window that contains the centre of the first target box). This knows where
  the answer is, so it is an upper reference, not a method.
- every crop with the glance, combined by eq. (1) with R the crop overlap table (shrinkage as in step 2)
- the size of the targets: longest side of the box in pixels of the glance and of a look

**Rule.** I build the zero-shot eyes (step 2) only if the target crop beats the glance by at least 3 points on the
direct-attribute questions for at least one family. Otherwise V* is reported with the numbers of step 1 and the
reason (2x is not enough for these targets), and step 2 is not run.

## Step 2: the zero-shot eyes

The final method with every fitted piece replaced by something that needs no training data:

- Preview of a crop: the glance's own patch tokens inside the window, pooled into the joint image-text space
  (CLIP: mean of the tokens, then its projection. SigLIP 2: its attention-pooling head on those tokens).
  No extra encoder pass.
- P(target in crop) from the preview's similarity to "a photo of a {target}", through a logistic curve.
- The predicted vote of a look is the preview's vote times a scale, with a prediction error variance sigma2.
- Gated fusion: a taken look enters eq. (1) only if its own similarity to the target text is above a threshold.
- R is the crop overlap table, shrunk by lambda. Two-branch EIG as in the final method.
- The scalars (logistic curve, scale, sigma2, lambda, gate threshold) are fitted by 2-fold cross-fitting. The
  questions are split into two random halves (seed 0). Each half is answered with scalars fitted on the other half.
  The boxes are only used to fit the logistic curve and the gate on the other half, never for the questions being answered.

Methods, each with 2 looks unless said otherwise: glance only, 2 random looks (10 draws), 2 looks by attention
(CLIP only, SigLIP 2 has no CLS token), 2 looks by EIG, every crop, and the target crop as the upper reference.
The main result is the direct-attribute questions. The relative-position questions are reported too.

There is no threshold. Nothing on this page changes after the first run of step 2. If step 2 is not working by the
evening of 2026-12-10, I stop and report step 1.
