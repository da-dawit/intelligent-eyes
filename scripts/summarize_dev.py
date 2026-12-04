"""Compare methods and encoder pairs on the dev cameras (held-out training cameras, never the test set).

    python scripts/summarize_dev.py [--suffix -boxes-preview-gated-tau-mem-bal1-dev] [--latency latency.json]

Every seed holds out a different set of dev cameras. Accuracies are clip accuracy (%) averaged over the seeds.
Differences come with a 95% interval from resampling the cameras inside every seed. With --latency (written by
scripts/benchmark_latency.py) the table also gives the encoder time per clip, for the average clip length.
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

from eyes import paths

SUFFIX = "-boxes-preview-gated-tau-mem-bal1-dev"
METHODS = ["glance", "random_b2", "motion_b2", "attention_b2", "eyesmix_b2", "eyesmix_stop", "all9"]


def load(tag, suffix):
    cols = ["method", "draw", "clip_id", "camera", "T", "correct", "passes"]
    return {int(re.search(r"seed(\d+)", str(f)).group(1)): pd.read_csv(f, usecols=cols)
            for f in sorted((paths.RESULTS / "iwildcam" / (tag + suffix)).glob("seed*/clips.csv.gz"))}


def per_clip(df, method):
    g = df[df.method == method].groupby("clip_id")
    return pd.DataFrame(dict(camera=g["camera"].first(), ok=g["correct"].mean()))


def difference(a, ma, b, mb, n_boot=1000):
    """Method ma of runs a minus method mb of runs b, in points, paired by clip inside each seed."""
    rng = np.random.default_rng(0)
    point, boots = [], []
    for s in sorted(set(a) & set(b)):
        x = per_clip(a[s], ma).join(per_clip(b[s], mb)["ok"].rename("ok_b"), how="inner")
        d = (100 * (x["ok"] - x["ok_b"])).groupby(x["camera"]).agg(["sum", "size"]).values
        k = rng.integers(len(d), size=(n_boot, len(d)))
        point.append(d[:, 0].sum() / d[:, 1].sum())
        boots.append(d[k, 0].sum(1) / d[k, 1].sum(1))
    lo, hi = np.percentile(np.mean(boots, axis=0), [2.5, 97.5])
    return f"{np.mean(point):+.1f} [{lo:+.1f}, {hi:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default=SUFFIX)
    ap.add_argument("--latency", default="")
    args = ap.parse_args()
    lat = json.load(open(args.latency)) if args.latency else None
    tags = sorted(p.name[: -len(args.suffix)] for p in (paths.RESULTS / "iwildcam").glob("*" + args.suffix)
                  if "-" not in p.name[: -len(args.suffix)])
    for t in tags:
        runs = load(t, args.suffix)
        glance, look = t.split("_") if "_" in t else (t, t)
        rows = []
        for m in METHODS:
            for mem in ("", "_mem"):
                d = [r[r.method == m + mem] for r in runs.values()]
                if not len(d) or not len(d[0]):
                    continue
                looks = np.mean([(x.passes - x["T"]).mean() for x in d])
                row = dict(method=m, memory="yes" if mem else "", acc=round(100 * np.mean([x.correct.mean() for x in d]), 1), looks=round(looks, 2))
                if lat:
                    T = np.mean([x["T"].mean() for x in d])
                    row["encoder ms"] = round(lat[glance]["glance_7"] * T / 7 + looks * lat[look]["one_look"], 1) if m != "all9" else np.nan
                rows.append(row)
        print(f"\nglance by {glance}, looks by {look}: dev cameras, {len(runs)} splits")
        print(pd.DataFrame(rows).to_string(index=False))
        has = lambda m: (next(iter(runs.values())).method == m).any()
        pairs = [("eyesmix_b2", "motion_b2", "EIG vs motion"), ("eyesmix_b2_mem", "eyesmix_b2", "memory"),
                 ("eyesmix_b2_mem", "motion_b2_mem", "EIG vs motion, both with memory"), ("eyesmix_b2_mem", "random_b2_mem", "EIG vs random, both with memory"),
                 ("eyesmix_b2_mem", "glance_mem", "two looks vs glance only, both with memory"), ("eyesmix_stop_mem", "motion_b2_mem", "EIG stopping vs motion with 2 looks, both with memory")]
        for a, b, name in pairs:
            if has(a) and has(b):
                print(f"  {name}: {difference(runs, a, runs, b)}")


if __name__ == "__main__":
    main()
