"""The iWildCam runs of docs/iwildcam_fix_protocol.md: the vote fix for all four families, and the check that the
large CLIP and SigLIP 2 features, encoded again, give the committed numbers.

    EYES_RESULTS=results/final python scripts/summarize_iwildcam_fix.py

Writes results/final/iwildcam/vote_fix.md. DINOv2 and DINOv3 ran with the fix on the committed features (FDR-027), so
their committed run is also their check. For CLIP and SigLIP 2 the check run (committed flags on the new large
features) is in results/final/iwildcam_check.
"""
import re

import pandas as pd

from eyes import paths
from summarize_final import NAMES, PAIRS, diff, fmt, runs_of, table

TAG = "-boxes-preview-gated-mem-bal1-cal"
CHECKED = {"clip", "siglip2"}


def load(d):
    files = sorted(d.glob("seed*/clips.csv.gz")) or sorted(d.glob("seed*/clips_slim.csv.gz"))
    return {int(re.search(r"seed(\d+)", str(f)).group(1)): pd.read_csv(f) for f in files}


def acc(runs, m):
    return table(runs, m).groupby("seed").ok.mean().mean()


def pair(runs, m):
    return f"{acc(runs, m):.1f} / {acc(runs, m + '_mem'):.1f}"


def agree(runs_a, runs_b, m):
    """Share of (seed, clip) where the two runs give the same species, a stricter check than equal accuracy."""
    a, b = (pd.concat(df[df.method == m].assign(seed=s) for s, df in r.items()) for r in (runs_a, runs_b))
    x = a.merge(b, on=["seed", "clip_id"])
    return f"{100 * (x.pred_x == x.pred_y).mean():.1f}%"


def main():
    R = {}
    for g, l in PAIRS:
        committed = runs_of(f"{g}_{l}{TAG}", False)
        check = load(paths.RESULTS / "iwildcam_check" / f"{g}_{l}{TAG}") if g in CHECKED else committed
        R[g] = dict(committed=committed, check=check, fix=runs_of(f"{g}_{l}{TAG}-vpt", False))
    names = [NAMES[g] for g, _ in PAIRS]
    out = ["# iWildCam test cameras with the vote fix, all four families (docs/iwildcam_fix_protocol.md)\n",
           "3,930 test clips from 48 cameras, clip accuracy (%) without / with visit memory, mean of 3 seeds. "
           "Differences without memory, in points, with the 95% interval from resampling the test cameras. "
           "DINOv2 and DINOv3 ran with the fix on the committed features (FDR-027). CLIP and SigLIP 2 ran on large "
           "features encoded again on another GPU, so the check row is the committed flags on those new features, "
           "and the fix is compared with the check.\n",
           "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    rows = [("final method, committed", "committed", "eyesmix_b2"),
            ("final method, committed flags on the new features (check)", "check", "eyesmix_b2"),
            ("final method with the vote fix", "fix", "eyesmix_b2"),
            ("glance only, committed", "committed", "glance"),
            ("glance only, check", "check", "glance"),
            ("glance only with the vote fix", "fix", "glance")]
    for label, k, m in rows:
        out.append(f"| {label} | " + " | ".join(pair(R[g][k], m) if R[g][k] else "not run" for g, _ in PAIRS) + " |")
    out += ["", "| difference, points, without memory | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    diffs = [("check minus committed, final method", "check", "eyesmix_b2", "committed", "eyesmix_b2"),
             ("fix minus check, final method", "fix", "eyesmix_b2", "check", "eyesmix_b2"),
             ("with the fix: final minus glance", "fix", "eyesmix_b2", "fix", "glance"),
             ("with the fix: final minus 2 random looks", "fix", "eyesmix_b2", "fix", "random_b2")]
    for label, a, ma, b, mb in diffs:
        cells = []
        for g, _ in PAIRS:
            if not (R[g][a] and R[g][b]):
                cells.append("not run")
            elif a == "check" and b == "committed" and g not in CHECKED:
                cells.append("same run")
            else:
                cells.append(fmt(diff(R[g][a], ma, R[g][b], mb)))
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out += ["", "| check: same species as the committed run, share of clips | " + " | ".join(names) + " |",
            "|---|" + "---|" * len(names)]
    for label, m in [("glance only (small features, copied unchanged)", "glance"),
                     ("final method (large features encoded again)", "eyesmix_b2")]:
        out.append(f"| {label} | " + " | ".join(agree(R[g]["check"], R[g]["committed"], m) if g in CHECKED
                                                 else "same run" for g, _ in PAIRS) + " |")
    path = paths.RESULTS / "iwildcam" / "vote_fix.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print("wrote", path)


if __name__ == "__main__":
    main()
