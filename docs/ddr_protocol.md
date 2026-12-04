# DDR protocol (written before the fix is run)

Date: 2026-12-04. This page fixes the DDR comparison before I run it, so the result means something either way.

## The question

At the midpoint the method as proposed lost on DDR. With two looks it was 0.9 to 1.5 points below the glance for all
four encoders, and encoding every crop lost 1 to 4 points. That is the pattern iWildCam showed before its crop labels
were fixed. My explanation is that the crop classifier is the problem and EIG is not. Every crop was trained with the
photo's grade, also the crops that show no lesion. This page tests that explanation.

## What I report if I stop before the fix

The null result as it is, with the midpoint numbers. EIG looks lose about one point of accuracy against the glance.
Every crop together loses too, so choosing better crops cannot repair it. Random looks raise quadratic kappa as much
as EIG looks do. The best pair of crops, picked with the true label, is about 10 points above the glance, so the
detail is in the photos. My conclusion would be that the crop votes are wrong and that EIG was not tested fairly on DDR.

## The fix

DDR has lesion masks for 757 photos (hard exudates, hemorrhages, microaneurysms, soft exudates). 427 of them are in
the grading train set and are used. The 185 that are in the grading test set are never read. The masks only make
training labels for crops.

- A crop of a masked photo holds a lesion if at least 0.05% of its pixels are lesion (any of the four types).
  It is empty if it has no lesion pixel. Anything between is not used.
- All crops of grade 0 train photos are empty, because grade 0 means no visible lesion.
- Crops of other photos without a mask are not used.
- The crop classifier learns the grade for crops with a lesion and "empty" for the others.

The vote needs one change. On iWildCam a background crop says nothing about the species. On DDR a crop without a lesion
is evidence for a healthy eye. Let a_y be the share of crops with a lesion at grade y, measured on the masked train
photos, with a_0 = 0.01. Bayes' rule on the classifier's output q, trained with label frequencies pi, gives

    l(y) = log( a_y q(y | crop) / pi_y  +  (1 - a_y) q(empty | crop) / pi_empty )

If a_y is the same for every y this is the iWildCam vote. Every look enters eq. (1), because an empty crop now carries
evidence. The EIG has the same two branches, lesion or no lesion, each with its own vote.

## Fixed settings

- Data: the 10,019 photos of the midpoint, grades 0 to 4, test set of 3,759 photos, one-frame clips.
- 10% of the train photos are held out to fit temperatures, R, the look predictor and the stopping threshold.
- Four encoders (DINOv2-B, DINOv3-B, CLIP-B/16, SigLIP 2-B/16), each taking its own looks, 3 seeds. This is the main result.
- The same with the larger encoder taking the looks is a second result. It does not decide the question.
- Camera balancing and visit memory do not exist here, because every photo is its own patient visit.
- Baselines with the same crop classifier: glance, two random looks, two looks by attention, every crop, best pair (oracle).
- Metrics: accuracy and quadratic weighted kappa on the test photos, 95% intervals from resampling photos, McNemar's test.

## What counts as what

Thresholds are the ones of the proposal.

| Result (at least 3 of 4 encoders) | What I conclude |
|---|---|
| Every crop is no longer below the glance, and two EIG looks gain at least 2 points over the glance | The explanation holds and the fix works. Same failure and same cure as on iWildCam. |
| Every crop is no longer below the glance, but two EIG looks gain less than 2 points | The crop classifier was the problem. Choosing crops brings little on DDR. Reported as a null result for EIG. |
| Every crop is still below the glance | The explanation is wrong or 427 masked photos are too few. Reported as a null result, with the crop classifier's accuracy on held-out masked photos. |

EIG is also compared with random looks (threshold: 1 point on average). All rows are reported for every encoder.
Nothing on this page changes after the first run.
