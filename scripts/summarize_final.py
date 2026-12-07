"""The tables of docs/final_protocol.md from the test runs of scripts/final_test.sh.

    python scripts/summarize_final.py [--latency latency.json]      writes results/iwildcam/final.md
    python scripts/summarize_final.py --dev                         the same on the dev cameras, to try it out

Accuracies are clip accuracy (%), mean of the seeds. Intervals come from resampling the cameras (the test
cameras are the same for every seed, so one resample is used for all of them).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from eyes import paths

PAIRS = [("dinov2", "dinov2l"), ("dinov3", "dinov3l"), ("clip", "clipl"), ("siglip2", "siglip2so")]
NAMES = {"dinov2": "DINOv2", "dinov3": "DINOv3", "clip": "CLIP", "siglip2": "SigLIP 2"}
METHODS = {"glance": "glance only", "random_b2": "2 random looks", "motion_b2": "2 looks by motion", "attention_b2": "2 looks by attention",
           "eyesmix_b2": "2 looks by EIG", "eyesmix_stop": "EIG decides how many", "all9": "every crop"}
THRESH = dict(gain=2.0, beats_random=1.0, recovered=2 / 3, near=3 / 4, spearman=0.3, ece=0.05)


def runs_of(tag, dev, root=None):
    """Per-clip outputs of one run, by seed. The repo holds only the slim copies (scripts/slim_results.py), run_eval.py writes the full ones."""
    d = (root or paths.RESULTS) / "iwildcam" / (tag + ("-dev" if dev else ""))
    files = sorted(d.glob("seed*/clips.csv.gz")) or sorted(d.glob("seed*/clips_slim.csv.gz"))
    return {int(re.search(r"seed(\d+)", str(f)).group(1)): pd.read_csv(f) for f in files}


def table(runs, method):
    """(clip, camera, accuracy averaged over draws) of every seed, stacked."""
    out = []
    for s, df in runs.items():
        g = df[df.method == method].groupby("clip_id")
        out.append(pd.DataFrame(dict(seed=s, camera=g["camera"].first(), ok=100 * g["correct"].mean().astype(float))).reset_index())
    return pd.concat(out) if out else pd.DataFrame(columns=["seed", "camera", "ok", "clip_id"])


def interval(d, n_boot=2000):
    """Mean and 95% interval of column d over a frame with seed and camera columns, resampling cameras."""
    rng = np.random.default_rng(0)
    g = d.groupby(["camera", "seed"])["d"].agg(["sum", "size"]).unstack("seed").fillna(0)
    s, n = g["sum"].values, g["size"].values
    point = np.mean(s.sum(0) / n.sum(0))
    k = rng.integers(len(g), size=(n_boot, len(g)))
    b = [np.mean(s[i].sum(0) / np.maximum(n[i].sum(0), 1)) for i in k]
    return point, *np.percentile(b, [2.5, 97.5])


def diff(runs_a, ma, runs_b, mb):
    x = table(runs_a, ma).merge(table(runs_b, mb), on=["seed", "clip_id", "camera"], suffixes=("", "_b"))
    return interval(x.assign(d=x.ok - x.ok_b))


def fmt(z):
    return f"{z[0]:+.1f} [{z[1]:+.1f}, {z[2]:+.1f}]"


def ece(runs, method, bins=15):
    out = []
    for df in runs.values():
        d = df[df.method == method]
        b = np.minimum((d.conf.values * bins).astype(int), bins - 1)
        out.append(sum(abs(d.conf.values[b == i].mean() - d.correct.values[b == i].mean()) * np.mean(b == i) for i in range(bins) if (b == i).any()))
    return float(np.mean(out))


def near_best(tag, dev):
    """Metric 4: information of the greedy pair over the best pair, mean over the clips where some pair is informative."""
    d = paths.RESULTS / "iwildcam" / (tag + ("-dev" if dev else ""))
    r = [pd.read_csv(f) for f in sorted(d.glob("seed*/pairs.csv.gz"))]
    r = [x[x.f_best > 1e-6] for x in r if "f_best" in x]
    return np.mean([(x.f_greedy / x.f_best).mean() for x in r]) if r else np.nan


def macro_f1(runs, method):
    return 100 * np.mean([f1_score(d.label, d.pred, average="macro", labels=np.unique(d.label), zero_division=0) for d in (df[df.method == method] for df in runs.values())])


def spearman(tag, dev):
    d = paths.RESULTS / "iwildcam" / (tag + ("-dev" if dev else ""))
    r = [pd.read_csv(f) for f in sorted(d.glob("seed*/ranking.csv"))]
    return np.mean([x["closed_vs_realised"].mean() for x in r]), np.mean([x["rule_vs_realised"].mean() for x in r])


def history(root):
    """The method as proposed and the midpoint method (runs of the midpoint, in the repo's results folder) next to the final one."""
    out = ["## From the proposal to the final method, accuracy (%) with two looks on the same test clips\n", "| | " + " | ".join(NAMES[g] for g, _ in PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
    acc = lambda runs, m: f"{table(runs, m).groupby('seed').ok.mean().mean():.1f}" if runs and len(table(runs, m)) else "n/a"
    new = {g: runs_of(f"{g}_{l}-boxes-preview-gated-mem-bal1-cal", False) for g, l in PAIRS}
    old, mid = ({g: runs_of(g + x, False, root) for g, _ in PAIRS} for x in ("", "-boxes-preview-gated-tau"))
    for name, R, m in (("glance only, midpoint", old, "glance"), ("as proposed", old, "eyes_b2"), ("midpoint method", mid, "eyesmix_b2"), ("glance only, final heads", new, "glance"),
                       ("final method without memory", new, "eyesmix_b2"), ("final method", new, "eyesmix_b2_mem")):
        out.append(f"| {name} | " + " | ".join(acc(R[g], m) for g, _ in PAIRS) + " |")
    d = [fmt(diff(new[g], "eyesmix_b2_mem", mid[g], "eyesmix_b2")) if new[g] and mid[g] else "n/a" for g, _ in PAIRS]
    return out + ["| **final - midpoint method**, points | " + " | ".join(d) + " |", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--midpoint", default="", help="results folder of the midpoint runs, adds the table from the proposal to the final method")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--latency", default="")
    ap.add_argument("--out", default="", help="where the table goes (default results/iwildcam/final.md, nothing for --dev)")
    args = ap.parse_args()
    lat = json.load(open(args.latency)) if args.latency else None
    out = [f"# Final results on the {'dev' if args.dev else 'test'} cameras\n"]
    acc = lambda runs, m: table(runs, m).groupby("seed").ok.mean().mean()
    metrics = {m: [] for m in ("", "_mem")}
    for g, l in PAIRS:
        tag = lambda flags, look=l: f"{g}_{look}{flags}" if look != g else f"{g}{flags}"
        F = runs_of(tag("-boxes-preview-gated-mem-bal1-cal"), args.dev)
        if not F:
            out.append(f"{NAMES[g]}: not run\n")
            continue
        n = [df[df.method == "glance"] for df in F.values()]
        out.append(f"## {NAMES[g]}: glance by {g}, looks by {l} ({len(F)} seeds, {len(n[0])} clips, {n[0].camera.nunique()} cameras)\n")
        head = "| method | accuracy | with visit memory | looks | looks with memory |" + (" encoder ms |" if lat else "")
        out += [head, "|---|---|---|---|---|" + ("---|" if lat else "")]
        T = np.mean([d["T"].mean() for d in n])
        for m, name in METHODS.items():
            if not len(table(F, m)):
                continue
            k = [np.mean([(d[d.method == m + x].passes - d[d.method == m + x]["T"]).mean() for d in F.values()]) for x in ("", "_mem")]
            ms = ""
            if lat:
                per = lat[l]["all_crops_63"] / 63 if m == "all9" else lat[l]["one_look"]
                ms = f" {lat[g]['glance_7'] * T / 7 + k[0] * per:.0f} / {lat[g]['glance_7'] * T / 7 + k[1] * per:.0f} |"
            out.append(f"| {name} | {acc(F, m):.1f} | {acc(F, m + '_mem'):.1f} | {k[0]:.2f} | {k[1]:.2f} |{ms}")
        E = runs_of(tag("-boxes-preview-gated-tau-mem-bal1-cal"), args.dev)     # the shared error helps when every crop is used
        if E and len(table(E, "all9")):
            out.append(f"| every crop, with the shared error (its best version) | {acc(E, 'all9'):.1f} | {acc(E, 'all9_mem'):.1f} | | |" + (" |" if lat else ""))
        out.append("\nMacro-F1 (%) over the species of the test clips: " + ", ".join(
            f"{name} {macro_f1(F, m):.1f} ({macro_f1(F, m + '_mem'):.1f} with memory)" for m, name in (("glance", "glance only"), ("eyesmix_b2", "2 looks by EIG"))) + ".")
        out += ["", "| difference in points [95% over cameras] | no memory | with visit memory |", "|---|---|---|"]
        for a, b, name in (("eyesmix_b2", "glance", "EIG, 2 looks, against glance only"), ("eyesmix_b2", "random_b2", "EIG against random"),
                           ("eyesmix_b2", "motion_b2", "EIG against motion"), ("eyesmix_b2", "attention_b2", "EIG against attention"),
                           ("eyesmix_b2", "all9", "EIG, 2 looks, against every crop"), ("eyesmix_stop", "motion_b2", "EIG stopping against 2 looks by motion")):
            if len(table(F, b)):
                out.append(f"| {name} | {fmt(diff(F, a, F, b))} | {fmt(diff(F, a + '_mem', F, b + '_mem'))} |")
        out += ["", "| change removed (one is added back) | 2 looks by EIG | change | with visit memory | change |", "|---|---|---|---|---|",
                f"| none (final method) | {acc(F, 'eyesmix_b2'):.1f} | | {acc(F, 'eyesmix_b2_mem'):.1f} | |"]
        abl = [("sharp eye", f"{g}-boxes-preview-gated-mem-bal1-cal", "eyesmix_b2"), ("balanced cameras", tag("-boxes-preview-gated-mem-cal"), "eyesmix_b2"),
               ("two-branch EIG (9)", tag("-boxes-preview-gated-mem-bal1-cal"), "eyes_b2"), ("shared crop error (8) added back", tag("-boxes-preview-gated-tau-mem-bal1-cal"), "eyesmix_b2"),
               ("gated fusion (7)", tag("-boxes-preview-mem-bal1-cal"), "eyesmix_b2"), ("predictor from a guess (10), and (9)", tag("-boxes-gated-mem-bal1-cal"), "eyes_b2"),
               ("empty class (6), and (7), (9), (10)", tag("-mem-bal1-cal"), "eyes_b2")]
        for name, t, m in abl:
            R = runs_of(t, args.dev)
            if not R or not len(table(R, m)):
                out.append(f"| {name} | not run | | | |")
                continue
            mem = len(table(R, m + "_mem")) > 0
            out.append(f"| {name} | {acc(R, m):.1f} | {fmt(diff(R, m, F, 'eyesmix_b2'))} | " + (f"{acc(R, m + '_mem'):.1f} | {fmt(diff(R, m + '_mem', F, 'eyesmix_b2_mem'))} |" if mem else "not run | |"))
        out.append("")
        near = near_best(tag("-boxes-preview-gated-mem-bal1-cal"), args.dev)
        sp, sp_rule = spearman(tag("-boxes-preview-gated-mem-bal1-cal"), args.dev)
        for x in ("", "_mem"):
            e, gl, ra, al = (acc(F, m + x) for m in ("eyesmix_b2", "glance", "random_b2", "all9"))
            metrics[x].append(dict(encoder=NAMES[g], gain=e - gl, beats_random=e - ra, recovered=(e - gl) / (al - gl) if al - gl >= 2 else np.nan,
                                   near=near, spearman=sp, spearman_rule=sp_rule, ece=ece(F, "eyesmix_b2" + x)))
    for x, name in (("", "without memory"), ("_mem", "with visit memory")):
        if not metrics[x]:
            continue
        M = pd.DataFrame(metrics[x])
        out += [f"## Success metrics of the proposal, final method {name}\n", "| metric | threshold | " + " | ".join(M.encoder) + " | result |", "|---|---|" + "---|" * (len(M) + 1)]
        v = lambda c, f: " | ".join("n/a" if np.isnan(z) else format(z, f) for z in M[c])
        res = lambda ok: "pass" if ok else "fail"
        out += [f"| 1. gain over glance (pts) | >= 2 on 3 of 4 | {v('gain', '+.1f')} | {res((M.gain >= THRESH['gain']).sum() >= 3)} |",
                f"| 2. EIG minus random (pts) | >= 1, mean | {v('beats_random', '+.1f')} | {res(M.beats_random.mean() >= THRESH['beats_random'])} |",
                f"| 3. share of the gain of every crop | >= 2/3 | {v('recovered', '.2f')} | {res((M.recovered.dropna() >= THRESH['recovered']).all())} |",
                f"| 4. information of greedy pair / best pair (dropped at the midpoint) | >= 3/4 | {v('near', '.2f')} | {res((M.near.dropna() >= THRESH['near']).all() and M.near.notna().any())} |",
                f"| 5. Spearman, eq. (3) as in the proposal | >= 0.3, mean | {v('spearman', '.2f')} | {res(M.spearman.mean() >= THRESH['spearman'])} |",
                f"| 5b. Spearman of the two-branch EIG | reported only | {v('spearman_rule', '.2f')} | |",
                f"| 6. ECE | <= 0.05 | {v('ece', '.3f')} | {res((M.ece <= THRESH['ece']).all())} |", ""]
    if args.midpoint:
        out += history(Path(args.midpoint))
    text = "\n".join(out)
    print(text)
    if args.out or not args.dev:
        Path(args.out or paths.RESULTS / "iwildcam" / "final.md").write_text(text)


if __name__ == "__main__":
    main()
