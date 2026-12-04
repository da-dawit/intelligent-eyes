"""Where the final method still fails on the test cameras, by animal size and clip length (side question c).

    python scripts/failure_analysis.py          writes results/iwildcam/failures.md

It only reads the saved predictions of the test runs. The MegaDetector boxes are used here to sort the test clips by
the size of the animal after the predictions were made. They are never an input of the method.

Size is the side of a square with the area of the largest animal box of the clip, in pixels of the 224 px glance.
Every number is a mean over the 3 seeds, intervals come from resampling the cameras.
"""
import numpy as np
import pandas as pd

from eyes import paths
from eyes.boxes import load_detections
from summarize_final import NAMES, PAIRS, fmt, interval, runs_of

SIZE_BINS = [0, 16, 32, 64, 112, 1e9]                       # 16 px is about one patch of the glance, the guess of the proposal
SIZE_NAMES = ["under 16 px", "16 to 32", "32 to 64", "64 to 112", "over 112"]
T_BINS, T_NAMES = [0, 1, 3, 6, 10], ["1 frame", "2 to 3", "4 to 6", "7 to 10"]
TAG = "-boxes-preview-gated-mem-bal1-cal"
METHODS = {"glance": "glance", "random_b2": "2 random", "motion_b2": "2 by motion", "eyesmix_b2": "2 by EIG", "all9": "every crop"}


def clip_table(frames, det, conf=0.5):
    """Animal size in glance pixels, share of frames with an animal box, for every test clip."""
    rows = []
    for cid, d in frames[frames.split == "test"].groupby("clip_id"):
        best = []
        for p in d.path:
            b = [w * h for c, x, y, w, h in det.get(p.split("/")[-1], []) if c >= conf]
            best.append(max(b) if b else 0.0)
        rows.append((cid, 224 * np.sqrt(max(best)), np.mean(np.array(best) > 0), len(d)))
    return pd.DataFrame(rows, columns=["clip_id", "size", "seen", "T"]).set_index("clip_id")


def long_table(runs, info):
    """One row per seed and clip: accuracy (%) of every method, with the clip's size and length bin."""
    out = []
    for s, df in runs.items():
        acc = 100 * df[df.method.isin([m + x for m in METHODS for x in ("", "_mem")])].pivot_table(index="clip_id", columns="method", values="correct", aggfunc="mean").astype(float)
        cam = df[df.method == "glance"].set_index("clip_id").camera
        out.append(acc.join(cam).join(info).assign(seed=s))
    t = pd.concat(out).reset_index()
    t["size bin"] = pd.cut(t["size"], SIZE_BINS, labels=SIZE_NAMES, right=False).astype(object)
    t.loc[t["size"] == 0, "size bin"] = "no box found"
    t["length bin"] = pd.cut(t["T"], T_BINS, labels=T_NAMES).astype(object)
    return t


def section(t, by, names, title):
    out = [f"### {title}\n", "| | clips | share of all errors | " + " | ".join(METHODS.values()) + " | EIG - glance | EIG - random | 2 by EIG with memory |",
           "|---|---|---|" + "---|" * (len(METHODS) + 3)]
    wrong = (100 - t.eyesmix_b2_mem).sum()
    for n in names:
        d = t[t[by] == n]
        if not len(d):
            continue
        out.append(f"| {n} | {len(d) // t.seed.nunique() // t.encoder.nunique()} | {(100 - d.eyesmix_b2_mem).sum() / wrong:.0%} | " + " | ".join(f"{d[m].mean():.1f}" for m in METHODS) +
                   f" | {fmt(interval(d.assign(d=d.eyesmix_b2 - d.glance)))} | {fmt(interval(d.assign(d=d.eyesmix_b2 - d.random_b2)))} | {d.eyesmix_b2_mem.mean():.1f} |")
    return out + [""]


def main():
    frames = pd.read_csv(paths.processed("iwildcam") / "frames.csv")
    info = clip_table(frames, load_detections(paths.DATA / "raw" / "iwildcam_mdv4" / "iwildcam2022_mdv4_detections.json"))
    tabs = []
    for g, l in PAIRS:
        F = runs_of(f"{g}_{l}{TAG}", False)
        if F:
            tabs.append(long_table(F, info).assign(encoder=NAMES[g]))
    both = pd.concat(tabs)
    out = ["# Where the final method fails on the test cameras\n", "Accuracy (%) without memory unless the column says otherwise.\n"]
    sizes = ["no box found", *SIZE_NAMES]
    for name, t in [("All four encoders together", both.assign(seed=both.encoder + both.seed.astype(str))), *[(x.encoder.iloc[0], x) for x in tabs]]:
        one = t if name != "All four encoders together" else t.assign(encoder="all")
        out += [f"## {name}\n"] + section(one, "size bin", sizes, "By animal size (largest box of the clip, in pixels of the glance)") + section(one, "length bin", T_NAMES, "By clip length")
    e = both
    out += ["## What is behind the errors (2 looks by EIG with memory, all encoders)\n"]
    w = e[e.eyesmix_b2_mem < 50]
    out += [f"- {100 * (w.all9_mem < 50).mean():.0f}% of the clips it gets wrong are also wrong when every crop is encoded. For these, better choices of looks cannot help.",
            f"- {100 * (w['size'] == 0).mean():.0f}% of the errors are clips where no animal box was found. These are {100 * (e['size'] == 0).mean():.0f}% of all clips.",
            f"- Memory repairs {100 * ((e.eyesmix_b2 < 50) & (e.eyesmix_b2_mem > 50)).mean():.1f}% of all clips and breaks {100 * ((e.eyesmix_b2 > 50) & (e.eyesmix_b2_mem < 50)).mean():.1f}%."]
    c = e.groupby("camera").agg(clips=("clip_id", "nunique"), wrong=("eyesmix_b2_mem", lambda x: (100 - x).sum())).sort_values("wrong", ascending=False)
    out.append(f"- The 5 cameras with the most errors have {100 * c.wrong.head(5).sum() / c.wrong.sum():.0f}% of the errors and {100 * c.clips.head(5).sum() / c.clips.sum():.0f}% of the clips.\n")
    print("\n".join(out))
    (paths.RESULTS / "iwildcam" / "failures.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
