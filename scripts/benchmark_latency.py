"""Encoder time on this GPU (CUDA or Apple), one clip at a time, in ms. Run it alone, with nothing else on the GPU.

    python scripts/benchmark_latency.py latency.json

one_look is a single crop, glance_7 all glances of a 7-frame clip and all_crops_63 its nine crops per frame.
With --sizes 448 896 it measures a single look at these input sizes instead (DDR, docs/ddr_protocol_2.md).
"""
import json
import sys
import time

import numpy as np
import torch

from eyes.encoders import FrozenEncoder, pick_device

USED = ["dinov2", "dinov3", "clip", "siglip2", "dinov2l", "dinov3l", "clipl", "siglip2so"]
SIZES = [int(x) for x in sys.argv[sys.argv.index("--sizes") + 1:]] if "--sizes" in sys.argv else []
DEV = pick_device()
gpu = torch.mps if DEV.type == "mps" else torch.cuda
out = {}
for n in USED:
    e = FrozenEncoder(n)
    def ms(b, reps=40, size=224):
        x = torch.rand(b, 3, size, size, device=DEV); t = []
        with torch.inference_mode():
            for i in range(reps + 10):
                gpu.synchronize(); s = time.perf_counter(); e(x)[0].cpu(); gpu.synchronize(); t.append(time.perf_counter() - s)
        return round(1e3 * float(np.median(t[10:])), 2)
    if SIZES:
        out[n] = {f"look_{z}": ms(1, size=z) for z in [224, *SIZES]} | {f"nine_looks_{z}": ms(9, size=z) for z in [224, *SIZES]}
        print(n, out[n], flush=True); del e; gpu.empty_cache()
        continue
    with torch.inference_mode(): ok = bool(torch.isfinite(e(torch.rand(32, 3, 224, 224, device=DEV))[0]).all())
    out[n] = dict(one_look=ms(1), glance_7=ms(7), all_crops_63=ms(63), finite=ok)
    print(n, out[n], flush=True); del e; gpu.empty_cache()
json.dump(out, open(sys.argv[1], "w"), indent=1)
