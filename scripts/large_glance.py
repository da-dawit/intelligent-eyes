"""The large encoder on every whole frame, against the final method (ADR-015, a baseline added after the test run).

    EYES_RESULTS=results/final python scripts/large_glance.py

The runs come from run_eval.py with the final flags and --encoder X --look-encoder X, X a large encoder, 3 seeds.
Their "glance only" is the large encoder on every frame, with the same heads, balancing, calibration and memory.
Writes results/final/iwildcam/large_glance.md.
"""
import json

import numpy as np

from eyes import paths
from summarize_final import diff, fmt, runs_of
from summarize_iwildcam_fix import load

PAIRS = [("dinov2", "dinov2l", "DINOv2-B", "DINOv2-L"), ("dinov3", "dinov3l", "DINOv3-B", "DINOv3-L"),
         ("clip", "clipl", "CLIP-B/16", "CLIP-L/14"), ("siglip2", "siglip2so", "SigLIP 2-B", "SigLIP 2 So400m")]
TAG = "-boxes-preview-gated-mem-bal1-cal"


def acc(runs, m):
    return 100 * np.mean([df[df.method == m].correct.mean() for df in runs.values()])


def main():
    lat = json.load(open(paths.RESULTS / "latency_mac.json"))
    lines = ["# The large encoder on every frame (added after the test run, ADR-015)\n",
             "iWildCam test cameras (3,930 clips, 48 cameras), clip accuracy (%), mean of 3 seeds. Every row has the same heads, "
             "camera balancing, calibration and visit memory. Encoder time per clip on my laptop for the mean clip "
             "length (latency_mac.json). Differences with the 95% interval over test cameras. CLIP-L/14 and SigLIP 2 So400m "
             "were encoded again in December (docs/iwildcam_fix_protocol.md), so for them the final method is the check "
             "run on the same new features.\n"]
    for small, large, s_name, l_name in PAIRS:
        L = runs_of(large + TAG, False)
        if not L:
            lines.append(f"## {s_name} / {l_name}\n\nnot run\n")
            continue
        check = paths.RESULTS / "iwildcam_check" / f"{small}_{large}{TAG}"
        F = load(check) if check.exists() else runs_of(f"{small}_{large}" + TAG, False)
        what = " (committed flags on the large features encoded again, docs/iwildcam_fix_protocol.md)" if check.exists() else ""
        T = np.mean([df[df.method == "glance"]["T"].mean() for df in F.values()])
        g_small, g_large = (lat[e]["glance_7"] * T / 7 for e in (small, large))      # glance at every frame
        look = lat[large]["one_look"]
        rows = [(f"final method: glance by {s_name}, 2 looks by {l_name}{what}", g_small + 2 * look, F, "eyesmix_b2"),
                (f"{l_name} on every frame", g_large, L, "glance"),
                (f"{l_name} on every frame, then 2 looks by {l_name}", g_large + 2 * look, L, "eyesmix_b2")]
        lines += [f"## {s_name} / {l_name}\n", "| | encoder ms | accuracy | with visit memory |", "|---|---|---|---|"]
        lines += [f"| {name} | {ms:.0f} | {acc(r, m):.1f} | {acc(r, m + '_mem'):.1f} |" for name, ms, r, m in rows]
        lines += [f"| **final minus {l_name} on every frame**, points | | {fmt(diff(F, 'eyesmix_b2', L, 'glance'))} | "
                  f"{fmt(diff(F, 'eyesmix_b2_mem', L, 'glance_mem'))} |", ""]
    text = "\n".join(lines)
    print(text)
    (paths.RESULTS / "iwildcam" / "large_glance.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
