"""The tables of docs/speed_protocol.md from the runs of scripts/speed.sh.

    EYES_RESULTS=results/final python scripts/summarize_speed.py [--dev]      writes results/final/speed/speed.md

Accuracy (%) on the test photos, mean of 3 seeds. Balanced accuracy is the mean of the four per-class accuracies.
Intervals come from resampling the test sequences (the part of the camera), the same resample for every seed.
Encoder time per photo on my laptop (latency_mac_ddr.json, one image at a time).
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

from eyes import paths
from eyes.boxes import crop_labels, load_detections
from summarize_final import NAMES, PAIRS, table

CLASSES = ["no sign", "50", "70", "80"]
FLAGS = "-boxes-preview-gated-bal1-cal"


def runs_of(tag, dev):
    d = paths.RESULTS / "speed" / (tag + ("-dev" if dev else ""))
    files = sorted(d.glob("seed*/clips.csv.gz")) or sorted(d.glob("seed*/clips_slim.csv.gz"))
    return {int(re.search(r"seed(\d+)", str(f)).group(1)): pd.read_csv(f) for f in files}


def weighted(x, col="ok"):
    """Per photo and seed: the score, a weight for plain accuracy (1) and one for balanced accuracy (1 / photos of its class)."""
    n = x.groupby("seed")["label"].transform(lambda s: s.map(s.value_counts()))
    k = x.groupby("seed")["label"].transform("nunique")
    return x.assign(d=x[col], w_acc=1.0, w_bal=1.0 / (n * k))


def with_labels(runs, m):
    t = table(runs, m)
    lab = pd.concat([df[df.method == m].groupby("clip_id")["label"].first().rename("label").to_frame().assign(seed=s)
                     for s, df in runs.items()]).reset_index()
    return t.merge(lab, on=["seed", "clip_id"])


def interval(x, w, n_boot=2000):
    """Weighted mean of d with a 95% interval from resampling sequences (column camera)."""
    rng = np.random.default_rng(0)
    g = x.assign(dw=x.d * x[w]).groupby(["camera", "seed"])[["dw", w]].sum().unstack("seed").fillna(0)
    s, n = g["dw"].values, g[w].values
    point = np.mean(s.sum(0) / n.sum(0))
    k = rng.integers(len(g), size=(n_boot, len(g)))
    b = [np.mean(s[i].sum(0) / np.maximum(n[i].sum(0), 1e-12)) for i in k]
    return point, *np.percentile(b, [2.5, 97.5])


def score(runs, m):
    """(accuracy, balanced accuracy) of method m, or None if the run is missing."""
    if not runs or not (runs[next(iter(runs))].method == m).any():
        return None
    x = weighted(with_labels(runs, m))
    return interval(x, "w_acc")[0], interval(x, "w_bal")[0]


def diff(ra, ma, rb, mb, w="w_acc"):
    a, b = weighted(with_labels(ra, ma)), with_labels(rb, mb)
    x = a.merge(b[["seed", "clip_id", "ok"]], on=["seed", "clip_id"], suffixes=("", "_b"))
    return interval(x.assign(d=x.ok - x.ok_b), w)


def fmt(z):
    return "n/a" if z is None else f"{z[0]:+.1f} [{z[1]:+.1f}, {z[2]:+.1f}]"


def cell(z):
    return "n/a" if z is None else f"{z[0]:.1f} / {z[1]:.1f}"


def per_class(runs, m):
    x = with_labels(runs, m)
    return x.groupby(["seed", "label"]).ok.mean().groupby("label").mean()


def found(runs, m, holds):
    """On photos with a sign: share (%) where a taken look holds at least half of the sign box, mean over seeds and draws."""
    out = []
    for df in runs.values():
        d = df[(df.method == m) & (df.label > 0)]
        hit = [any(holds[c][int(p.split("-")[1]) - 1] for p in str(l).split(";") if p and p != "nan") for c, l in zip(d.clip_id, d.looks)]
        out.append(100 * np.mean(hit))
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="the check on training sequences (final flags only)")
    ap.add_argument("--fixed", action="store_true", help="the runs with the vote fix (docs/vote_fix.md), writes speed_fixed.md")
    args = ap.parse_args()
    lat = json.load(open(paths.RESULTS / "latency_mac_ddr.json"))
    frames = pd.read_csv(paths.processed("speed") / "frames.csv")
    content = crop_labels(frames, load_detections(paths.processed("speed") / "boxes.json"))
    holds = dict(zip(frames.clip_id, content == 1))

    V = "-vpt" if args.fixed else ""
    R = {g: dict(proposed=runs_of(g + V, args.dev), midpoint=runs_of(g + "-boxes-preview-gated-tau" + V, args.dev),
                 final=runs_of(f"{g}_{l}{FLAGS}{V}", args.dev), large=runs_of(l + FLAGS + V, args.dev)) for g, l in PAIRS}
    some = next(r for f in R.values() for r in f.values() if r)
    n = some[next(iter(some))].query("method == 'glance'").clip_id.nunique()
    where = "training sequences held out as a dev set (a check that the code runs)" if args.dev else "the 684 test photos of Set2"
    L = [f"# Speed limits ({'dev check' if args.dev else 'test'}{', run again with the vote fix of docs/vote_fix.md' if args.fixed else ''}, docs/speed_protocol.md)\n",
         f"{n} photos, {where}. Accuracy / balanced accuracy (%), mean of 3 seeds. Encoder time per photo on my laptop. "
         "Differences in points with the 95% interval from resampling the recording sequences.\n"]

    # 1. vanilla, as proposed, midpoint, final
    L += ["## From vanilla to the final method\n", "| method | " + " | ".join(NAMES[g] for g, _ in PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
    rows = [("vanilla: glance only, heads of the proposal", "proposed", "glance", lambda g, l: lat[g]["look_224"]),
            ("as proposed: 2 looks by EIG, small encoder", "proposed", "eyes_b2", lambda g, l: lat[g]["look_224"] * 3),
            ("midpoint method", "midpoint", "eyesmix_b2", lambda g, l: lat[g]["look_224"] * 3),
            ("glance only, heads of the final method", "final", "glance", lambda g, l: lat[g]["look_224"]),
            ("**final method**: glance by the small encoder, 2 looks by the large one", "final", "eyesmix_b2", lambda g, l: lat[g]["look_224"] + 2 * lat[l]["look_224"]),
            ("the large encoder on the whole photo (glance only)", "large", "glance", lambda g, l: lat[l]["look_224"]),
            ("the whole photo at 448 px, small encoder (B1)", "final", "hires", lambda g, l: lat[g]["look_448"])]
    for name, run, m, ms in rows:
        L.append(f"| {name} | " + " | ".join(f"{cell(score(R[g][run], m))} ({ms(g, l):.0f} ms)" for g, l in PAIRS) + " |")
    L += ["", "| final method minus ..., accuracy | " + " | ".join(NAMES[g] for g, _ in PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
    against = [("vanilla", "proposed", "glance"), ("the method as proposed", "proposed", "eyes_b2"), ("the midpoint method", "midpoint", "eyesmix_b2"),
               ("the large encoder on the whole photo", "large", "glance"), ("the whole photo at 448 px", "final", "hires")]
    for w, label in (("w_acc", "accuracy"), ("w_bal", "balanced accuracy")):
        if w == "w_bal":
            L += ["", f"| final method minus ..., {label} | " + " | ".join(NAMES[g] for g, _ in PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
        for name, run, m in against:
            L.append(f"| {name} | " + " | ".join(fmt(diff(R[g]["final"], "eyesmix_b2", R[g][run], m, w)) if score(R[g][run], m) and score(R[g]["final"], "eyesmix_b2") else "n/a"
                                                for g, _ in PAIRS) + " |")

    # 2. how the two looks are chosen, inside the final method
    L += ["", "## How the two looks are chosen (final method: same heads, same fusion)\n", "| looks chosen by | " + " | ".join(NAMES[g] for g, _ in PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
    looks = [("glance only", "glance"), ("2 random looks (10 draws)", "random_b2"), ("2 looks by attention", "attention_b2"),
             ("2 looks by EIG", "eyesmix_b2"), ("EIG decides how many", "eyesmix_stop"), ("every crop (9 looks)", "all9"),
             ("best pair of looks (knows the label, a ceiling)", "best_pair")]
    for name, m in looks:
        L.append(f"| {name} | " + " | ".join(cell(score(R[g]["final"], m)) for g, _ in PAIRS) + " |")
    L += ["", "| difference, accuracy | " + " | ".join(NAMES[g] for g, _ in PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
    for name, a, b in (("EIG minus random", "eyesmix_b2", "random_b2"), ("EIG minus attention", "eyesmix_b2", "attention_b2"),
                       ("EIG minus every crop", "eyesmix_b2", "all9"), ("best pair minus EIG (how far from the best)", "best_pair", "eyesmix_b2")):
        L.append(f"| {name} | " + " | ".join(fmt(diff(R[g]["final"], a, R[g]["final"], b)) if score(R[g]["final"], a) and score(R[g]["final"], b) else "n/a"
                                            for g, _ in PAIRS) + " |")
    stop = [np.mean([df[df.method == "eyesmix_stop"].passes.mean() - 1 for df in R[g]["final"].values()]) if R[g]["final"] else np.nan for g, _ in PAIRS]
    L += ["", "Looks taken on average when EIG decides how many: " + ", ".join(f"{NAMES[g]} {s:.2f}" for (g, _), s in zip(PAIRS, stop)) + "."]

    # 3. does a look find the sign?
    L += ["", "## How often a look finds the sign (test photos with a sign, a taken look holds at least half of it)\n",
          "| looks that find the sign | " + " | ".join(NAMES[g] for g, _ in PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
    for name, m in (("2 random looks", "random_b2"), ("2 looks by attention", "attention_b2"), ("2 looks by EIG", "eyesmix_b2"), ("best pair", "best_pair")):
        L.append(f"| {name} | " + " | ".join(f"{found(R[g]['final'], m, holds):.0f}%" if score(R[g]["final"], m) else "n/a" for g, _ in PAIRS) + " |")

    # 4. per class
    L += ["", "## Accuracy per class (%), glance only and final method\n", "| class | " + " | ".join(f"{NAMES[g]} glance | {NAMES[g]} final" for g, _ in PAIRS) + " |",
          "|---|" + "---|" * 2 * len(PAIRS)]
    pc = {g: (per_class(R[g]["final"], "glance"), per_class(R[g]["final"], "eyesmix_b2")) for g, _ in PAIRS if R[g]["final"]}
    for k, c in enumerate(CLASSES):
        L.append(f"| {c} | " + " | ".join(f"{pc[g][0][k]:.1f} | {pc[g][1][k]:.1f}" if g in pc else "n/a | n/a" for g, _ in PAIRS) + " |")

    text = "\n".join(L)
    print(text)
    out = paths.RESULTS / "speed" / ("speed_dev.md" if args.dev else "speed_fixed.md" if args.fixed else "speed.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")


if __name__ == "__main__":
    main()
