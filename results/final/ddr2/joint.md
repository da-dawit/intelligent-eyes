# DDR: one head on the glance and the crops together (validation photos)

Set up in ADR-016 before any number. Heads fitted on the 6,260 training photos, accuracy (%) and quadratic kappa on the 2,503 validation photos, mean of 3 seeds. The test photos are not read. Crops: large encoder, 448 px, cut from the original photo. Intervals: 95% over validation photos.

| | A glance | B glance + mean of crops | C glance + 9 crops | joint (chosen on training photos) | joint - glance, points | D whole photo at 448 |
|---|---|---|---|---|---|---|
| DINOv2 | 80.3 (kappa 0.827) | 84.0 (kappa 0.886) | 82.6 (kappa 0.872) | B | +3.8 [+2.6, +5.0] | 82.9 (kappa 0.854) |
| DINOv3 | 81.0 (kappa 0.836) | 84.1 (kappa 0.883) | 83.0 (kappa 0.864) | B | +3.1 [+1.9, +4.4] | 83.6 (kappa 0.863) |
| CLIP | 79.7 (kappa 0.810) | 82.2 (kappa 0.849) | 79.6 (kappa 0.842) | B | +2.6 [+1.3, +3.9] | 78.1 (kappa 0.779) |
| SigLIP 2 | 79.7 (kappa 0.814) | 81.0 (kappa 0.841) | 78.8 (kappa 0.831) | B | +1.3 [+0.1, +2.5] | 80.0 (kappa 0.794) |

Rule of ADR-016: the joint head beats the glance by at least 1 point with the interval above 0 for 4 of 4 families (3 needed). The explanation is supported.
