"""Accuracy per method of two sets of runs, side by side (a diagnosis helper, dev or validation runs only).

    python scripts/compare_dev.py <dir A> <dir B> [methods...]
Each dir holds seed*/clips.csv.gz. Mean over seeds and draws.
"""
import sys
from pathlib import Path

import pandas as pd


def acc(d):
    fs = sorted(Path(d).glob("seed*/clips.csv.gz"))
    if not fs:
        return None
    df = pd.concat([pd.read_csv(f, low_memory=False).assign(seed=i) for i, f in enumerate(fs)])
    return df.groupby(["method", "seed"]).correct.mean().groupby("method").mean() * 100


a, b = acc(sys.argv[1]), acc(sys.argv[2])
ms = sys.argv[3:] or ["glance", "glance_mem", "eyes_b2", "all9", "random_b2", "motion_b2", "attention_b2", "eyesmix_b2", "eyesmix_b2_mem", "best_pair", "hires"]
for m in ms:
    x = "n/a" if a is None or m not in a else f"{a[m]:5.1f}"
    y = "n/a" if b is None or m not in b else f"{b[m]:5.1f}"
    print(f"  {m:16s} {x:>6s} -> {y:>6s}")
