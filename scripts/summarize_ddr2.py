"""Tables of docs/ddr_protocol_2.md.

    python scripts/summarize_ddr2.py dev      every variant on five halves of the validation photos, writes chosen.json and dev.md
    python scripts/summarize_ddr2.py test     the chosen variant on the test photos, writes test.md
    python scripts/summarize_ddr2.py fix      the same run again with --vote-prior tempered (docs/vote_fix.md), writes vote_fix.md

The variant is the one with the highest accuracy of two EIG looks, averaged over the four encoder families.
Photos are resampled for the intervals, with the same resample for every seed.
"""
import json
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

from eyes import paths

FAMILIES = [("dinov2", "dinov2l", "DINOv2"), ("dinov3", "dinov3l", "DINOv3"), ("clip", "clipl", "CLIP"), ("siglip2", "siglip2so", "SigLIP 2")]
METHODS = {"glance": "glance only", "random_b2": "2 random looks", "attention_b2": "2 looks by attention", "eyes_b2": "2 looks by EIG",
           "eyes_stop": "EIG decides how many", "all9": "every crop", "hires": "whole photo at 448 px, small encoder",
           "best_pair": "best pair (knows the grade)"}
VARIANTS = [("small", 224), ("small", 448), ("small", 896), ("large", 224), ("large", 448)]      # large at 896 px was never encoded, see the protocol
OUT = paths.RESULTS / "ddr2"


def tag(small, large, eye, size):
    e = small if eye == "small" else large
    look = e if size == 224 else f"{e}_z{size}"
    return small if look == small else f"{small}_{look}"


def load(name, end):
    """{seed: clips table} of one variant. end is -val-dev or -val."""
    return {int(re.search(r"seed(\d+)", str(f)).group(1)): pd.read_csv(f) for f in sorted((OUT / (name + end)).glob("seed*/clips.csv.gz"))}


def acc(runs, m):
    return np.mean([100 * d.loc[d.method == m, "correct"].mean() for d in runs.values()])


def kappa(runs, m):
    return np.mean([cohen_kappa_score(d.label[d.method == m], d.pred[d.method == m], weights="quadratic") for d in runs.values()])


def per_photo(runs, m):
    return pd.concat([d[d.method == m].groupby("clip_id").correct.mean() for d in runs.values()], axis=1).sort_index().values * 100.0


def interval(x):
    rng = np.random.default_rng(0)
    b = [x[rng.integers(len(x), size=len(x))].mean() for _ in range(2000)]
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def fmt(z):
    return f"{z[0]:+.1f} [{z[1]:+.1f}, {z[2]:+.1f}]"


def dev():
    out, means = ["# DDR second attempt, validation photos\n", "Accuracy (%) on the half that fits nothing, mean of 5 random halves.\n",
                  "| looks by | look size | method | " + " | ".join(n for *_, n in FAMILIES) + " | mean |", "|---|---|---|" + "---|" * 5], {}
    for eye, size in VARIANTS:
        R = [load(tag(s, l, eye, size), "-val-dev") for s, l, _ in FAMILIES]
        if any(len(r) != 5 for r in R):
            raise SystemExit(f"runs missing for {eye} {size}: {[len(r) for r in R]}")
        for m in ("glance", "random_b2", "attention_b2", "eyes_b2", "all9"):
            a = [acc(r, m) for r in R]
            out.append(f"| {eye} | {size} | {METHODS[m]} | " + " | ".join("n/a" if np.isnan(x) else f"{x:.1f}" for x in a) + f" | {np.nanmean(a):.2f} |")
            if m == "eyes_b2":
                means[eye, size] = float(np.mean(a))
    eye, size = max(means, key=means.get)
    out.append(f"\nHighest mean accuracy of two EIG looks: the {eye} encoder at {size} px ({means[eye, size]:.2f}). This variant goes to the test.\n")
    print("\n".join(out))
    (OUT / "dev.md").write_text("\n".join(out))
    (OUT / "chosen.json").write_text(json.dumps(dict(eye=eye, size=size, means={f"{e} {s}": v for (e, s), v in means.items()}), indent=1))


def test(fixed=False):
    c = json.load(open(OUT / "chosen.json"))
    runs = lambda end: {n: load(tag(s, l, c["eye"], c["size"]), end) for s, l, n in FAMILIES}
    R = runs("-vpt-val" if fixed else "-val")
    N = list(R)
    title = "# DDR second attempt, test photos, with the vote fix\n" if fixed else "# DDR second attempt, test photos\n"
    note = ("The same run as test.md with `--vote-prior tempered` and nothing else changed (docs/vote_fix.md). "
            "These test photos were seen before, so it is a repeat after a bug fix, not a fresh test.\n") if fixed else ""
    out = [title] + ([note] if note else []) + [f"Looks by the {c['eye']} encoder at {c['size']} px. Accuracy (%) and quadratic kappa, mean of {len(R[N[0]])} seeds.\n",
           "| | " + " | ".join(N) + " |", "|---|" + "---|" * len(N)]
    for m, name in METHODS.items():
        out.append(f"| {name} | " + " | ".join(f"{acc(R[n], m):.1f} ({kappa(R[n], m):.3f})" if (R[n][0].method == m).any() else "n/a" for n in N) + " |")
    d = {}
    for k, a, b in (("EIG - glance", "eyes_b2", "glance"), ("EIG - random", "eyes_b2", "random_b2"), ("every crop - glance", "all9", "glance")):
        d[k] = [interval(per_photo(R[n], a) - per_photo(R[n], b)) for n in N]
        out.append(f"| **{k}**, points | " + " | ".join(fmt(z) for z in d[k]) + " |")
    p = []
    for n in N:
        q = []
        for r in R[n].values():
            a, b = (r[r.method == m].set_index("clip_id").correct.astype(bool) for m in ("eyes_b2", "glance"))
            b = b.reindex(a.index)
            n1, n2 = int((a & ~b).sum()), int((~a & b).sum())
            q.append(binomtest(n1, n1 + n2).pvalue if n1 + n2 else 1.0)
        p.append(f"{max(q):.3g}")
    out.append("| McNemar p, EIG against glance, largest of the seeds | " + " | ".join(p) + " |")
    gain, rnd = sum(z[0] >= 2 for z in d["EIG - glance"]), np.mean([z[0] for z in d["EIG - random"]])
    out.append(f"\nEIG gains at least 2 points over the glance for {gain} of 4 encoders (needed: 3). "
               f"EIG minus random looks is {rnd:+.2f} points on average (needed: +1).\n")
    if fixed:
        C = runs("-val")
        out += ["## With the fix minus as committed, points\n", "| | " + " | ".join(N) + " |", "|---|" + "---|" * len(N)]
        for m in ("glance", "random_b2", "eyes_b2", "all9"):
            out.append(f"| {METHODS[m]} | " + " | ".join(fmt(interval(per_photo(R[n], m) - per_photo(C[n], m))) for n in N) + " |")
        out.append("")
    print("\n".join(out))
    (OUT / ("vote_fix.md" if fixed else "test.md")).write_text("\n".join(out))


if __name__ == "__main__":
    dev() if sys.argv[1] == "dev" else test(fixed=sys.argv[1] == "fix")
