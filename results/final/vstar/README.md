# V* Bench (the stretch goal, zero-shot)

Set up in [docs/vstar_protocol.md](../../../docs/vstar_protocol.md) before the first result. Made by `scripts/vstar.py`.

- `step1.md`: is there anything to gain at 2x? The crop that holds the target beats the glance by 11 points on the
  direct-attribute questions for both families, so step 2 was run.
- `step2.md`: the zero-shot eyes. Two looks by EIG answer exactly as many questions as the glance (27.8 and 26.1%).
- `diagnosis.md`: why. Without training, neither the preview nor the look itself can tell which window holds the
  target (AUC 0.51 to 0.61), and the gate lets almost no look in. Given the true gate and the true place of the target, the
  same EIG controller gets 33.0 and 33.9% with two looks, as much as every crop.

The first version of `step1.md` (commit 2aeed09) had wrong CLIP glance numbers (23.5% instead of 27.8% on direct
attributes). The cached CLIP-B/16 download had no tokenizer files, so every option text got the same tokens and
the glance votes were flat. The script now stops when a tokenizer gives the same tokens to different sentences.
The CLIP looks and SigLIP 2 were not affected, and iWildCam and DDR use no text tower.
