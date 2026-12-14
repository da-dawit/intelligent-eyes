"""Figures of the final report, from the saved test runs.

    EYES_RESULTS=results/final python scripts/make_figures.py --midpoint results --latency latency.json --out docs/figures

results.pdf   a: proposal, midpoint and final method. b: accuracy against encoder time (bars: range over the 3 seeds).
              c: one change removed at a time (lines: 95% intervals over the test cameras)
failures.pdf  a: accuracy by animal size. b: what choosing adds by animal size. c: accuracy by clip length
memory.pdf    a: how long a visit lasts (training cameras). b: accuracy by the time since the last clip of the camera
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eyes import paths  # noqa: E402
from eyes.boxes import load_detections  # noqa: E402
from eyes.data import clip_times  # noqa: E402
from eyes.memory import VisitCurve  # noqa: E402
from failure_analysis import SIZE_NAMES, T_NAMES, TAG, clip_table, long_table  # noqa: E402
from summarize_final import NAMES, PAIRS, diff, interval, runs_of, table  # noqa: E402

COL = {"dinov2": "#1f77b4", "dinov3": "#d95f02", "clip": "#2ca02c", "siglip2": "#8c564b"}
MARK = {"dinov2": "o", "dinov3": "s", "clip": "^", "siglip2": "D"}
C_GLANCE, C_RANDOM, C_EIG, C_MEM = "#9a9a9a", "#2ca02c", "#1f77b4", "#0b3c5d"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3.8,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def letter(ax, ch, x):
    ax.text(x, 1.03, ch, transform=ax.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold")


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=220)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def acc(runs, m):
    return table(runs, m).groupby("seed").ok.mean().mean()


def seed_range(runs, m):
    """(mean, lowest, highest) accuracy over the seeds, for the bars of a and b."""
    a = table(runs, m).groupby("seed").ok.mean()
    return a.mean(), a.min(), a.max()


def fig_results(F, old_root, lat, out):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 2.15), layout="constrained", gridspec_kw={"width_ratios": [1.0, 1.15, 1.2]})
    fig.get_layout_engine().set(w_pad=0.05, wspace=0.05)
    for g, _ in PAIRS:                                                  # a: the three versions with two looks
        if not F[g]:
            continue
        z = np.array([seed_range(runs_of(g, False, old_root), "eyes_b2"), seed_range(runs_of(g + "-boxes-preview-gated-tau", False, old_root), "eyesmix_b2"),
                      seed_range(F[g], "eyesmix_b2"), seed_range(F[g], "eyesmix_b2_mem")])
        a.errorbar(range(4), z[:, 0], yerr=[z[:, 0] - z[:, 1], z[:, 2] - z[:, 0]], color=COL[g], marker=MARK[g], label=NAMES[g], capsize=1.5, elinewidth=0.8)
    a.set_xticks(range(4), ["as\nproposed", "midpoint", "final, no\nmemory", "final"])
    a.set_xlim(-0.25, 3.25)
    a.set_ylabel("accuracy, 2 looks (%)")
    a.legend(loc="lower right", handlelength=1.6, borderaxespad=0.3)
    letter(a, "a", -0.18)

    show = [("glance", "glance", C_GLANCE, "o"), ("random_b2", "2 random", C_RANDOM, "s"), ("motion_b2", "2 by motion", "#9467bd", "^"),
            ("eyesmix_b2", "2 by EIG", C_EIG, "o"), ("eyesmix_stop", "EIG stops", C_MEM, "D"), ("all9", "every crop", "#333333", "*")]
    g, l = "dinov2", "dinov2l"                                          # b: cost, DINOv2 with memory
    T = np.mean([d[d.method == "glance"]["T"].mean() for d in F[g].values()])
    for m, name, col, mk in show:
        k = np.mean([(d[d.method == m + "_mem"].passes - d[d.method == m + "_mem"]["T"]).mean() for d in F[g].values()])
        per = lat[l]["all_crops_63"] / 63 if m == "all9" else lat[l]["one_look"]
        x, (y, lo, hi) = lat[g]["glance_7"] * T / 7 + k * per, seed_range(F[g], m + "_mem")
        b.errorbar(x, y, yerr=[[y - lo], [hi - y]], color=col, marker=mk, ls="none", ms=8 if mk == "*" else 5, capsize=1.5, elinewidth=0.8)
        dx, dy, ha = dict(eyesmix_stop=(-5, 0, "right"), all9=(0, -10, "center"), eyesmix_b2=(5, 1, "left"), random_b2=(-6, 0, "right")).get(m, (6, 0, "left"))
        b.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=7.5)
    L = runs_of(f"{l}{TAG}", False)                                     # the large encoder on every frame, no looks
    if L:
        x, (y, lo, hi) = lat[l]["glance_7"] * T / 7, seed_range(L, "glance_mem")
        b.errorbar(x, y, yerr=[[y - lo], [hi - y]], color="#d95f02", marker="v", ls="none", ms=5, capsize=1.5, elinewidth=0.8)
        b.annotate("large on every frame", (x, y), xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=7.5)
    b.set_xscale("log")
    b.set_xlabel("encoder time per clip (ms)")
    b.set_ylabel("accuracy, DINOv2 (%)")
    b.margins(x=0.1, y=0.12)
    b.set_xlim(10, 1300)
    b.set_xticks([10, 20, 50, 100, 200, 500, 1000], ["10", "20", "50", "100", "200", "500", "1000"])
    b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    letter(b, "b", -0.16)

    rows = [("sharp eye", lambda g, l: f"{g}-boxes-preview-gated-mem-bal1-cal", "eyesmix_b2_mem"), ("balanced cameras", lambda g, l: f"{g}_{l}-boxes-preview-gated-mem-cal", "eyesmix_b2_mem"),
            ("visit memory", None, "eyesmix_b2"), ("empty class (6)*", lambda g, l: f"{g}_{l}-mem-bal1-cal", "eyes_b2_mem"), ("gated fusion (7)", lambda g, l: f"{g}_{l}-boxes-preview-mem-bal1-cal", "eyesmix_b2_mem"),
            ("shared error (8) back", lambda g, l: f"{g}_{l}-boxes-preview-gated-tau-mem-bal1-cal", "eyesmix_b2_mem"), ("two-branch EIG (9)", None, "eyes_b2_mem"),
            ("guess in eq. (2) (10)*", lambda g, l: f"{g}_{l}-boxes-gated-mem-bal1-cal", "eyes_b2_mem")]
    for i, (name, tag, m) in enumerate(rows):                           # c: one change removed at a time
        vals = []
        for k, (g, l) in enumerate(PAIRS):
            R = F[g] if tag is None else runs_of(tag(g, l), False)
            if F[g] and R and len(table(R, m)):
                z, lo, hi = diff(R, m, F[g], "eyesmix_b2_mem")
                vals.append(z)
                y = i + (k - 1.5) * 0.13                                # the 95% interval over cameras, each encoder on its own line
                c.plot([lo, hi], [y, y], color=COL[g], lw=0.7, zorder=2)
                c.plot(z, y, color=COL[g], marker=MARK[g], ls="none", ms=3.4, zorder=3)
        if vals:
            c.barh(i, np.mean(vals), height=0.62, color="#d9e2ec", zorder=1)
            print(f"  ablation {name}: " + ", ".join(f"{v:+.1f}" for v in vals) + f", mean {np.mean(vals):+.1f}")
    c.axvline(0, color="#333333", lw=0.6)
    c.set_yticks(range(len(rows)), [r[0] for r in rows])
    c.invert_yaxis()
    c.set_xlim(right=1)
    c.tick_params(axis="y", length=0)
    c.set_xlabel("change in accuracy (points)")
    letter(c, "c", -0.02)
    save(fig, out, "results")


def fig_failures(both, out):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 1.95), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1.1, 0.85]})
    fig.get_layout_engine().set(w_pad=0.05, wspace=0.05)
    sizes, ticks = ["no box found", *SIZE_NAMES], ["no\nbox", "<16", "16–\n32", "32–\n64", "64–\n112", ">112"]
    lines = [("glance", "glance only", C_GLANCE, "o"), ("random_b2", "2 random looks", C_RANDOM, "s"), ("eyesmix_b2", "2 looks by EIG", C_EIG, "o"), ("eyesmix_b2_mem", "EIG with memory", C_MEM, "D")]
    for m, name, col, mk in lines:
        a.plot(range(6), [both[both["size bin"] == s][m].mean() for s in sizes], color=col, marker=mk, label=name)
        c.plot(range(4), [both[both["length bin"] == s][m].mean() for s in T_NAMES], color=col, marker=mk)
    a.set_xticks(range(6), ticks)
    a.set_xlabel("animal size in the glance (px)")
    a.set_ylabel("accuracy (%)")
    a.legend(loc="lower right", handlelength=1.6, borderaxespad=0.3)
    letter(a, "a", -0.14)
    z = [interval(both[both["size bin"] == s].assign(d=lambda x: x.eyesmix_b2 - x.random_b2)) for s in sizes]
    b.errorbar(range(6), [v[0] for v in z], yerr=[[v[0] - v[1] for v in z], [v[2] - v[0] for v in z]], color=C_EIG, marker="o", ls="none", capsize=2)
    b.axhline(0, color="#333333", lw=0.6)
    b.axvspan(-0.5, 1.5, color="#f1e3d3", lw=0)
    b.text(0.5, 0.97, "no clear\ngain", transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=7.5)
    b.set_xlim(-0.5, 5.5)
    b.set_xticks(range(6), ticks)
    b.set_xlabel("animal size in the glance (px)")
    b.set_ylabel("EIG $-$ random (points)")
    letter(b, "b", -0.16)
    c.set_xticks(range(4), ["1", "2–3", "4–6", "7–10"])
    c.set_xlabel("frames per clip")
    c.set_ylabel("accuracy (%)")
    letter(c, "c", -0.2)
    save(fig, out, "failures")


def fig_memory(F, frames, out):
    """The visit curve of the training cameras against what it was fitted on, and what the memory adds by the gap to the last clip."""
    times = clip_times(paths.DATA / "raw" / "iwildcam_v2.0" / "metadata.csv", frames)
    info = frames.groupby("clip_id").agg(split=("split", "first"), camera=("camera", "first"), y=("y_clip", "first")).join(times)
    info = info.sort_values(["camera", "end", "start"])
    last_end = info.groupby("camera")["end"].transform(lambda e: e.cummax().shift())
    info["gap"] = np.maximum(info["start"] - last_end, 0) * 60                       # minutes, NaN for the first clip of a camera
    info["same"] = (info["y"] == info.groupby("camera")["y"].shift()).where(info["gap"].notna())
    edges = np.array([0, 1 / 6, 1, 3, 10, 30, 100, 300, 1440, 1e9])
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.4, 2.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.05, wspace=0.06)
    tr = info[(info.split == "train") & info.gap.notna()]
    tr = tr.assign(bin=np.digitize(tr.gap, edges) - 1)
    mid = np.array([0.1, 0.45, 1.8, 5.5, 18, 55, 180, 700, 5000])
    a.plot(mid, [100 * tr[tr.bin == i].same.astype(float).mean() for i in range(9)], color="#333333", marker="o", ls="none", label="training cameras")
    fits = [json.load(open(f)) for f in sorted((paths.RESULTS / "iwildcam" / ("dinov2_dinov2l" + TAG)).glob("seed*/fit.json"))]
    curve, g = VisitCurve(**fits[0]["visit_curve"]), np.geomspace(0.08, 8000, 200)
    a.plot(g, 100 * curve.same_species(g / 60), color=C_EIG, label="same species, fitted")
    a.plot(g, 100 * curve.visit(g / 60), color=C_EIG, ls="--", label="same visit $v$, carried on")
    a.set_xscale("log")
    a.set_ylim(0, 104)
    a.set_ylabel("consecutive clips (%)")
    a.legend(loc="lower left", handlelength=1.8, borderaxespad=0.3)
    letter(a, "a", -0.14)
    t = []
    for e, _ in PAIRS:
        for s, d in F[e].items():
            p = 100 * d[d.method.isin(["eyesmix_b2", "eyesmix_b2_mem"])].pivot_table(index="clip_id", columns="method", values="correct").astype(float)
            t.append(p.join(info["gap"]))
    t = pd.concat(t)
    t = t[t.gap.notna()].assign(bin=lambda x: np.digitize(x.gap, edges) - 1)
    for m, col, mk, name in (("eyesmix_b2", C_EIG, "o", "without memory"), ("eyesmix_b2_mem", C_MEM, "D", "with memory")):
        b.plot(mid, [t[t.bin == i][m].mean() for i in range(9)], color=col, marker=mk, label=name)
    b.set_xscale("log")
    b.set_ylabel("accuracy, test cameras (%)")
    b.legend(loc="lower left", handlelength=1.8, borderaxespad=0.3)
    letter(b, "b", -0.14)
    for ax in (a, b):
        ax.set_xticks([0.1, 1, 10, 60, 1440], ["0", "1 min", "10 min", "1 h", "1 day"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("time since the last clip")
    print("  clips by gap bin:", (t.groupby("bin").size() // max(1, sum(len(F[e]) for e, _ in PAIRS))).to_dict())
    save(fig, out, "memory")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--midpoint", default=str(paths.REPO / "results"))
    ap.add_argument("--latency", required=True)
    ap.add_argument("--out", default=str(paths.REPO / "docs" / "figures"))
    ap.add_argument("--only-results", action="store_true", help="only results.pdf, which needs no data (the quick-run)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    F = {g: runs_of(f"{g}_{l}{TAG}", False) for g, l in PAIRS}
    fig_results(F, Path(args.midpoint), json.load(open(args.latency)), out)
    if args.only_results:
        return
    frames = pd.read_csv(paths.processed("iwildcam") / "frames.csv")
    fig_memory(F, frames, out)
    det = load_detections(paths.DATA / "raw" / "iwildcam_mdv4" / "iwildcam2022_mdv4_detections.json")
    info = clip_table(frames, det)
    fig_failures(pd.concat([long_table(F[g], info).assign(encoder=NAMES[g]) for g, _ in PAIRS if F[g]]), out)


if __name__ == "__main__":
    main()
