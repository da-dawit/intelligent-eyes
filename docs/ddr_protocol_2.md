# DDR, second attempt (written before any of its results exist)

Date: 2026-12-05. The first DDR test (docs/ddr_protocol.md) was a null result for both versions and stays in the report as
it is. This is a second attempt with a different question. It is reported as a second attempt.

## Why a second attempt

The eyes work on a copy of the photo that is 448 px high. The originals are about 1,776 px high. I measured 150 masked train
photos. A typical microaneurysm is 1.0 px wide in the glance and 1.9 px in a 2x look, a hemorrhage 1.8 and 3.6 px. One
DINOv2 patch is 14 px. So in the first attempt a closer look could hardly show a lesion. The question now is whether looks
help when they show the pixels of the original photo.

## What changes

- A look is the same window as before (half of the photo's side, 9 windows). It is cut from the original photo and encoded
  at 448 px (4 times the tokens) or 896 px (16 times). At 896 px a microaneurysm is about 7.6 px wide.
- The scalars (temperatures, R, look predictor, stopping) are fitted on the official validation photos and not on held-out
  train photos. Held-out train photos turned out to be too easy (nearest train photo has the same grade for 69% against
  60% of the test photos). The linear heads use the whole train set.
- Everything else is the method as proposed. Every crop is trained with the photo's grade, the looks are chosen by EIG from
  the glance, beliefs are combined by eq. (1).

## Choosing on the validation photos

The 2,503 gradable validation photos have not been used for anything before. Five random halves: the scalars are fitted on
one half and the variants are compared on the other. Compared are looks at 224, 448 and 896 px, taken by the small encoder
of the glance or by the large one of the same family, for the four encoder families. The variant with the highest accuracy
of two EIG looks, averaged over the four families, is used for the test. One variant for all families.

## The test, once

The chosen variant on the 3,759 test photos, 3 seeds, scalars fitted on all validation photos, with the same baselines
(glance, two random looks, two looks by attention, every crop, the whole photo at 448 px). Thresholds are the ones of the
proposal: two EIG looks gain at least 2 points over the glance on at least 3 of 4 families, and beat two random looks by
at least 1 point on average. I also report accuracy against the encoder time, because a look at 448 or 896 px costs about
4 or more than 16 times a glance. The glance itself sees almost no lesion, so I expect EIG to choose little better than random.

If two looks gain on the test photos, the conclusion is that the first null result came from the resolution. If they do not,
the null result stands also with the original pixels.

## Added on 2026-12-05, before any comparison of the variants

The rented machine stopped answering while it encoded the last variant, looks by the large encoder at 896 px. Of those four
feature sets only the first of seven parts of one existed. They take hours on two RTX 5090 and days on my Mac. So the choice is between the other five
variants (the small encoder at 224, 448 and 896 px, the large one at 224 and 448 px). The variant is missing because of
the machine and not because of a result. When I wrote this I had not computed the comparison. It is also the most
expensive one, more than 16 glances of the large encoder per look.

The rule stays. The variant with the highest mean accuracy of two EIG looks over the four families goes to the test, once.
If the missing variant is ever encoded, I only report it on the validation photos.
