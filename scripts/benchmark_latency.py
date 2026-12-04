"""Encoder time on this GPU, one clip at a time, in ms. Run it alone, with nothing else on the GPU.

    python scripts/benchmark_latency.py latency.json

one_look is a single crop, glance_7 all glances of a 7-frame clip and all_crops_63 its nine crops per frame.
"""
import json
import sys
import time

import numpy as np
import torch

from eyes.encoders import ENCODERS, FrozenEncoder
out = {}
for n in ENCODERS:
    e = FrozenEncoder(n)
    def ms(b, reps=40):
        x = torch.rand(b, 3, 224, 224, device="cuda"); t = []
        with torch.inference_mode():
            for i in range(reps + 10):
                torch.cuda.synchronize(); s = time.perf_counter(); e(x)[0].cpu(); torch.cuda.synchronize(); t.append(time.perf_counter() - s)
        return round(1e3 * float(np.median(t[10:])), 2)
    ok = True
    with torch.inference_mode(): ok = bool(torch.isfinite(e(torch.rand(32, 3, 224, 224, device="cuda"))[0]).all())
    out[n] = dict(one_look=ms(1), glance_7=ms(7), all_crops_63=ms(63), finite=ok)
    print(n, out[n], flush=True); del e; torch.cuda.empty_cache()
json.dump(out, open(sys.argv[1], "w"), indent=1)
