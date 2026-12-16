# The vote fix (written before any test is run again)

Date: 2026-12-08. After the CCT-20 test I found a mistake in how a vote is built. This page says what it is, how I
checked the fix without test data, and how every test is run again.

## The mistake

Eq. (1) adds votes l_j(y) = log q_j(y) - log pi(y). This is the evidence of photo j only if q_j is the posterior of a
head that assumes the class mix pi. But every head is temperature scaled on held-out photos (assumption A3). A
linear head's logits are log p(f|y) + log pi(y) + c(f), and temperature scaling divides all of it by T, so the
scaled head assumes pi^(1/T), not pi. Dividing by pi takes (1 - 1/T) log pi(y) away once per vote. Over a clip this
is a push toward rare classes that grows with the number of votes.

On iWildCam the glance temperatures were 1.2 to 1.3, so the extra term was 0.2 log pi per vote and never showed. On
CCT-20 they are 3 to 6 on the new locations, and the extra term is 0.7 to 0.8 log pi per vote. That is why the glance
of eq. (1) named badger and fox, why every crop and visit memory made it worse, and why the method as proposed
collapsed (its crop heads have T of 2 to 3).

## The fix

Each vote divides by the mix its own head assumes, pi^(1/T) with that head's temperature (`--vote-prior tempered`,
`eyes.belief.tempered_prior`). Eq. (1) still starts from pi, once. Nothing is fitted, and nothing else changes. Two
tests check that the vote then holds only the evidence.

## How I checked it, without test data

| dev photos | final method, as committed | with the fix |
|---|---|---|
| iWildCam dev cameras (10% of training cameras), DINOv2 / DINOv3 | 81.0 / 80.1 | 81.1 / 80.1 |
| CCT-20, heads on 8 training locations, scored on another one, DINOv2 / DINOv3 / CLIP / SigLIP 2 | 53.9 / 47.9 / 31.9 / 47.3 | 71.5 / 69.7 / 59.1 / 65.6 |
| the same, plain glance (frames averaged) | 50.0 / 46.5 / 40.9 / 45.4 | (unchanged) |
| speed limits, 75 held-out training photos, DINOv2 / DINOv3 / CLIP / SigLIP 2 | 63.6 / 70.7 / 68.9 / 74.7 | 68.4 / 70.7 / 74.7 / 81.8 |

I also tried dividing by the mean of q on the held-out photos. It was better on CCT-20 but cost iWildCam 5 to 6
points, and it estimates something where the fix above follows from the derivation, so I do not use it.

## Running the tests again

Every test is run once more with `--vote-prior tempered` and nothing else changed: the CCT-20 test (all 48 runs), the
speed-limit test, the second DDR attempt and the final iWildCam test. Both numbers are reported, the committed one
first. The test photos of these sets have been seen, so the new numbers are a repeat after a bug fix, not a fresh
test. A fresh test would need a data set I have not looked at.

## Note added 2026-12-17

Two numbers above, checked again for the report. The glance temperatures of the final iWildCam runs are 1.21 to
1.37 over the four families and three seeds (`T_glance` in each run's fit.json), so "1.2 to 1.3" should read 1.2 to
1.4. The extra term is still at most 0.27 log pi per vote. On CCT-20 the camera-balanced training prior is 0.0219%
for badger, 0.0365% for fox and 9.17% for bobcat. At T = 4 a vote with no evidence then favours badger over bobcat by
0.75 ln(0.0917 / 0.000219) = 4.5 nats, once per frame (report, Sec. V).
