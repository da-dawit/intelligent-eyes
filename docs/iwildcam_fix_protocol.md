# iWildCam with CLIP and SigLIP 2, run again with the vote fix (written before any feature is encoded)

Date: 2026-12-14. On 2026-12-08 I ran the iWildCam test again with the vote fix (`docs/vote_fix.md`) for DINOv2 and
DINOv3 only (FDR-027), since the large CLIP and SigLIP 2 features of every frame were not on my laptop. The large
encoder on every frame (ADR-015) is also "not run" for these two families. This closes both gaps. It is a repeat run on
test cameras I have already seen, not a fresh test. Wellington stays the fresh test of the fix.

## What runs

Same 3,930 test clips from 48 cameras, seeds 0, 1 and 2, and the flags of the final test (`docs/final_protocol.md`,
`scripts/final_test.sh`), on one rented GPU.

1. CLIP-L/14 and SigLIP 2 So400m are encoded again (the glance and the 9 windows of every frame). The small CLIP and
   SigLIP 2 features are copied from my laptop, the same files the committed runs used.
2. Check run. The final method with the committed flags on the new large features. It should give the committed
   numbers (CLIP 81.1 / 86.0, SigLIP 2 83.9 / 89.0 without / with memory) up to GPU numerics. I report how far off it is.
3. The final method with the vote fix, the same flags plus `--vote-prior tempered`. It is compared with run 2, so the
   fix is the only change.
4. The large encoder on every frame (CLIP-L/14, SigLIP 2 So400m) with the committed flags, as was done for DINOv2 and
   DINOv3.

## What is reported

All of it, whatever it shows, next to the committed numbers. Nothing is chosen from these numbers and no setting
changes. The committed test table stays as it is, and the new numbers are added beside it.

I expect the fix to move the final method by less than 1 point, as for DINOv2 (+0.2) and DINOv3 (+0.5), because the
head temperatures on iWildCam are close to 1. I expect the large encoder on every frame to stay below the final method,
as for DINOv2 and DINOv3.
