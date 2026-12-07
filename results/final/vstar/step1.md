# V* Bench, step 1 of docs/vstar_protocol.md

Accuracy (%) with 95% intervals over questions. The target crop knows where the answer is, so it is an upper reference.

## CLIP (B/16 glances, L/14 looks)

Shrinkage of the overlap table, chosen on the other half: 0.4 and 0.4.

| | questions | glance only | target crop | every crop | target crop - glance | every crop - glance |
|---|---|---|---|---|---|---|
| direct attributes | 115 | 27.8 [20.0, 35.7] | 39.1 [30.4, 47.8] | 33.0 [24.3, 40.9] | +11.3 [+1.7, +20.9] | +5.2 [-4.3, +14.8] |
| relative position | 76 | 43.4 [32.9, 55.3] | 47.4 [36.8, 57.9] | 55.3 [44.7, 67.1] | +3.9 [-7.9, +15.8] | +11.8 [-1.3, +25.0] |

## SigLIP 2 (B/16 glances, So400m looks)

Shrinkage of the overlap table, chosen on the other half: 0.4 and 0.4.

| | questions | glance only | target crop | every crop | target crop - glance | every crop - glance |
|---|---|---|---|---|---|---|
| direct attributes | 115 | 26.1 [18.3, 33.9] | 37.4 [28.7, 46.1] | 33.0 [24.3, 41.7] | +11.3 [+0.0, +22.6] | +7.0 [-2.6, +16.5] |
| relative position | 76 | 47.4 [36.8, 57.9] | 39.5 [28.9, 50.0] | 40.8 [30.3, 51.3] | -7.9 [-22.4, +5.3] | -6.6 [-19.7, +6.6] |

## Size of the first target (longest side of its box, pixels)

| | photo side (median) | in the glance: median [quartiles] | in a look (2x) |
|---|---|---|---|
| direct attributes | 2250 | 7.3 [4.3, 11.7] | 14.6 [8.6, 23.4] |
| relative position | 2250 | 7.8 [4.8, 13.8] | 15.5 [9.6, 27.6] |

Rule of the protocol: the target crop beats the glance by at least 3 points on the direct attributes for 2 of 2 families (clip +11.3, siglip2 +11.3). Step 2 is run.
