"""The DDR test table of docs/ddr_protocol.md. Writes ddr_final.md next to the results.

    EYES_RESULTS=results/final python scripts/summarize_ddr.py

Accuracy (%) and quadratic weighted kappa on the 3,759 test photos, mean of 3 seeds. The intervals come from
resampling photos, with the same resample for every seed.
"""
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

from eyes import paths

ENC = [("dinov2", "DINOv2"), ("dinov3", "DINOv3"), ("clip", "CLIP"), ("siglip2", "SigLIP 2")]
RUNS = {"A": ("", "as proposed, every crop gets the photo's grade", "eyes_b2"),
        "B": ("-lesions-preview-tau", "crop labels from lesion masks", "eyesmix_b2")}
ROWS = [("glance", "glance only"), ("random_b2", "2 random looks"), ("attention_b2", "2 looks by attention"), ("EIG", "2 looks by EIG"),
        ("all9", "every crop"), ("hires", "whole photo at 2x"), ("best_pair", "best pair (knows the grade)")]


def load(tag):
    d = paths.RESULTS / "ddr" / tag
    return [pd.read_csv(f) for f in sorted(d.glob("seed*/clips.csv.gz"), key=lambda f: int(re.search(r"seed(\d+)", str(f)).group(1)))]


def ok(runs, m):
    """(photos, seeds) accuracy of method m, averaged over its random draws."""
    return pd.concat([r[r.method == m].groupby("clip_id").correct.mean() for r in runs], axis=1).sort_index().values * 100.0


def interval(x):
    rng = np.random.default_rng(0)
    b = [x[rng.integers(len(x), size=len(x))].mean() for _ in range(2000)]
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def fmt(z):
    return f"{z[0]:+.1f} [{z[1]:+.1f}, {z[2]:+.1f}]"


def main():
    out, verdict = ["# DDR test results\n"], {}
    for run, (suffix, text, eig) in RUNS.items():
        out += [f"## {run}: {text}\n", "| | " + " | ".join(n for _, n in ENC) + " |", "|---|" + "---|" * len(ENC)]
        R = {e: load(e + suffix) for e, _ in ENC}
        for m, name in ROWS:
            cells = []
            for e, _ in ENC:
                k = eig if m == "EIG" else m
                d = [r[r.method == k] for r in R[e]]
                cells.append("n/a" if not len(d[0]) else f"{np.mean([x.correct.mean() for x in d]) * 100:.1f} (kappa {np.mean([cohen_kappa_score(x.label, x.pred, weights='quadratic') for x in d]):.3f})")
            out.append(f"| {name} | " + " | ".join(cells) + " |")
        g = {e: {"EIG - glance": interval(ok(R[e], eig) - ok(R[e], "glance")), "every crop - glance": interval(ok(R[e], "all9") - ok(R[e], "glance")),
                 "EIG - random": interval(ok(R[e], eig) - ok(R[e], "random_b2"))} for e, _ in ENC}
        for k in ("EIG - glance", "EIG - random", "every crop - glance"):
            out.append(f"| **{k}**, points | " + " | ".join(fmt(g[e][k]) for e, _ in ENC) + " |")
        p = []
        for e, _ in ENC:
            q = []
            for r in R[e]:
                a, b = (r[r.method == m].set_index("clip_id").correct for m in (eig, "glance"))
                n1, n2 = int((a & ~b.reindex(a.index)).sum()), int((~a & b.reindex(a.index)).sum())
                q.append(binomtest(n1, n1 + n2).pvalue if n1 + n2 else 1.0)
            p.append(f"{max(q):.3g}")
        out += ["| McNemar p, EIG against glance, largest of the seeds | " + " | ".join(p) + " |", ""]
        n_gain = sum(g[e]["EIG - glance"][0] >= 2 for e, _ in ENC)
        n_crop = sum(g[e]["every crop - glance"][0] >= 0 for e, _ in ENC)
        mean_random = np.mean([g[e]["EIG - random"][0] for e, _ in ENC])
        verdict[run] = (n_gain, n_crop, mean_random)
        out.append(f"Against the fixed thresholds: EIG gains at least 2 points over the glance for {n_gain} of 4 encoders (needed: 3). "
                   f"Every crop is not below the glance for {n_crop} of 4. EIG minus random looks is {mean_random:+.2f} points on average (needed: +1).\n")
    print("\n".join(out))
    (paths.RESULTS / "ddr" / "ddr_final.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
