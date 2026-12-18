"""Build the project page docs/project_page/index.html and its figures. The videos come from make_videos.py.

    python scripts/make_project_page.py --final-dump final_dinov2.pkl

Layout and styles follow the Nerfies project page (CC BY-SA 4.0, credited in the footer). All files are local, so the
page also works offline. The numbers come from the test runs in results/final/ (final method and ablations, written by
scripts/final_test.sh, plus the two DDR attempts and the speed-limit test) and from the midpoint runs in results/iwildcam/ (the method as
proposed is <encoder>, the midpoint method <encoder>-boxes-preview-gated-tau). The figures of the final report
(docs/figures/, scripts/make_figures.py) are copied next to the page. MegaDetector boxes are used only to measure where
looks land, never by the method. docs/project_page/ is a complete site (GitHub Pages serves docs/ from main).
"""
import argparse
import json
import pickle
import re
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eyes import paths  # noqa: E402
from eyes.boxes import crop_labels, load_detections  # noqa: E402
from eyes.controller import run  # noqa: E402
from eyes.geometry import boxes  # noqa: E402
from summarize_final import diff, runs_of  # noqa: E402

ENCODERS = [("dinov2", "DINOv2"), ("dinov3", "DINOv3"), ("clip", "CLIP"), ("siglip2", "SigLIP 2")]
LOOKER = dict(dinov2="dinov2l", dinov3="dinov3l", clip="clipl", siglip2="siglip2so")
FINAL_ROOT = paths.REPO / "results" / "final"
MID = "-boxes-preview-gated-tau"                                       # the midpoint method
C_FINAL, C_FIRST, C_RANDOM, C_REF, C_BASE = "#1f77b4", "#ff7f0e", "#2ca02c", "#7f7f7f", "#b0b0b0"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
    "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04})


def final_tag(enc, flags="-boxes-preview-gated-mem-bal1-cal"):
    return f"{enc}_{LOOKER[enc]}{flags}"


def load(run_name, root=None, dataset="iwildcam"):
    files = sorted(((root or paths.RESULTS) / dataset / run_name).glob("seed*/clips.csv.gz"))
    return pd.concat([pd.read_csv(f).assign(seed=f.parent.name) for f in files])


def acc(r, m):
    x = r[r.method == m]
    return None if x.empty else 100 * float(x.correct.mean())


def acc_seeds(r, m):
    """Accuracy (%) per seed. For random looks this also averages over the draws."""
    return 100 * r[r.method == m].groupby("seed").correct.mean().values


def looks_per_clip(r, m):
    x = r[r.method == m]
    return float((x.passes - x["T"]).mean())


METHODS = [("glance", "Glance", "T"), ("random_b2", "Random", "T+2"), ("motion_b2", "Motion (B4)", "T+2"),
           ("attention_b2", "Attention (B3)", "T+2"), ("eyesmix_b2", "Final method", "T+2"),
           ("eyesmix_stop", "Final + stopping", "looks"), ("all9", "Every crop", "10T")]


def numbers():
    """Test accuracy of every method of the final run, with and without visit memory, and of the earlier versions."""
    out = {}
    for enc, name in ENCODERS:
        F, first, mid = load(final_tag(enc), FINAL_ROOT), load(enc), load(enc + MID)
        d = dict(name=name, proposed=acc(first, "eyes_b2"), midpoint=acc(mid, "eyesmix_b2"), T=float(F[F.method == "glance"]["T"].mean()))
        for m, _, _ in METHODS:
            d[m] = (acc(F, m + "_mem"), acc(F, m))
        d["stop_looks"] = (looks_per_clip(F, "eyesmix_stop_mem"), looks_per_clip(F, "eyesmix_stop"))
        d["curve"] = [acc_seeds(F, "glance")] + [acc_seeds(F, f"eyesmix_b{b}") for b in (1, 2, 3, 4)]
        d["curve_mem"] = [acc_seeds(F, "glance_mem")] + [acc_seeds(F, f"eyesmix_b{b}_mem") for b in (1, 2, 3, 4)]
        d["random_curve"] = [acc_seeds(F, "glance")] + [acc_seeds(F, f"random_b{b}") for b in (1, 2, 3, 4)]
        d["first_curve"] = [acc_seeds(first, "glance")] + [acc_seeds(first, f"eyes_b{b}") for b in (1, 2, 3, 4)]
        out[enc] = d
    return out


def video_stats():
    """Numbers of the video section. The videos replay DINOv2 with the vote fix (seed 0, the -vpt run), so these do too."""
    F = load(final_tag("dinov2") + "-vpt", FINAL_ROOT)
    P = load("dinov2")                                                   # the method as proposed
    ok = lambda r, m: r[(r.method == m) & (r.seed == "seed0")].groupby("clip_id").correct.mean()
    x = pd.concat(dict(pg=ok(P, "glance"), pe=ok(P, "eyes_b2"), fg=ok(F, "glance"), fe=ok(F, "eyesmix_b2"),
                       fm=ok(F, "eyesmix_b2_mem")), axis=1).dropna()
    return dict(pool=int(((x.pg == 0) & (x.fg == 0) & (x.pe == 0) & (x.fe == 1)).sum()),
                better=int(((x.fe == 1) & (x.pe == 0)).sum()), worse=int(((x.fe == 0) & (x.pe == 1)).sum()),
                fixes=int(((x.fm == 1) & (x.fe == 0)).sum()), breaks=int(((x.fm == 0) & (x.fe == 1)).sum()),
                vs_motion=float(np.mean(acc_seeds(F, "eyesmix_b2") - acc_seeds(F, "motion_b2"))),
                stop_looks=looks_per_clip(F, "eyesmix_stop"))


WORDS = "none one two three four five six".split()


def baseline_counts(video_dir):
    """How many of the baseline videos each rule gets right, in words."""
    rows = video_rows(video_dir, "baselines.txt")
    right = np.array([[int(v) for v in r[3].split(",")] for r in rows]).sum(axis=0)
    return {rule: WORDS[n] for rule, n in zip(rows[0][4].split(","), right)}


def look_hits(frames):
    """Share of the 2 looks (3 seeds) that land on a crop holding the animal.

    Only crops that clearly hold the animal or clearly don't are counted (crop_labels in eyes/boxes.py).
    The boxes are used only to measure this."""
    content = crop_labels(frames, load_detections(paths.DATA / "raw" / "iwildcam_mdv4" / "iwildcam2022_mdv4_detections.json"))
    rows_of = {cid: np.sort(idx) for cid, idx in frames.groupby("clip_id").indices.items()}

    def share(r, m):
        r = r[(r.method == m) & (r.draw == 0)]
        hit = tot = 0
        for cid, looks in zip(r.clip_id, r.looks.fillna("")):
            for lk in filter(None, looks.split(";")):
                f, k = map(int, lk.split("-"))
                c = content[rows_of[cid][f], k - 1]
                if c >= 0:
                    tot += 1
                    hit += c == 1
        return 100 * hit / max(tot, 1)

    c = content[frames.index[frames.split == "test"].values]
    out = dict(chance=100 * (c == 1).sum() / (c >= 0).sum())
    first, mid = load("dinov2"), load("dinov2" + MID)
    out.update(random=share(mid, "random_b2"), eig_first=share(first, "eyes_b2"), motion=share(mid, "motion_b2"),
               attention=share(mid, "attention_b2"), eig_mid=share(mid, "eyesmix_b2"))
    out["final"] = {enc: share(load(final_tag(enc), FINAL_ROOT), "eyesmix_b2") for enc, _ in ENCODERS}
    return out


# One part of the final method removed at a time, with visit memory (docs/final_protocol.md).
# Entries are (label, run of the ablation or None for the final run itself, method).
ABLATION = [("Larger encoder for the looks", lambda e: f"{e}-boxes-preview-gated-mem-bal1-cal", "eyesmix_b2_mem"),
            ("Visit memory", None, "eyesmix_b2"),
            ("Balanced training cameras", lambda e: final_tag(e, "-boxes-preview-gated-mem-cal"), "eyesmix_b2_mem"),
            ("Empty class for crops (6), with (7), (9), (10)", lambda e: final_tag(e, "-mem-bal1-cal"), "eyes_b2_mem"),
            ("Gated fusion (7)", lambda e: final_tag(e, "-boxes-preview-mem-bal1-cal"), "eyesmix_b2_mem"),
            ("Shared crop error (8) put back", lambda e: final_tag(e, "-boxes-preview-gated-tau-mem-bal1-cal"), "eyesmix_b2_mem"),
            ("Two-branch EIG (9)", None, "eyes_b2_mem"),
            ("Look predictor from a guess (10), with (9)", lambda e: final_tag(e, "-boxes-gated-mem-bal1-cal"), "eyes_b2_mem")]


def ablation():
    """Change in accuracy (points, 95% interval over cameras) when one part is removed, per encoder."""
    out = {}
    for enc, _ in ENCODERS:
        F = runs_of(final_tag(enc), False, FINAL_ROOT)
        for i, (_, tag, m) in enumerate(ABLATION):
            R = F if tag is None else runs_of(tag(enc), False, FINAL_ROOT)
            out[enc, i] = diff(R, m, F, "eyesmix_b2_mem")
    return out


def history():
    """Final method against the midpoint method on the same test clips, with the interval over cameras."""
    out = {}
    for enc, _ in ENCODERS:
        F, mid = runs_of(final_tag(enc), False, FINAL_ROOT), runs_of(enc + MID, False)
        out[enc] = diff(F, "eyesmix_b2_mem", mid, "eyesmix_b2")
    return out


def md_section(text, title):
    """Rows (lists of cell strings) of the first markdown table after the heading that starts with `title`."""
    lines = text.splitlines()
    i = next(i for i, line in enumerate(lines) if line.startswith("#") and line.lstrip("# ").startswith(title))
    i = next(j for j in range(i + 1, len(lines)) if lines[j].startswith("|"))
    rows = []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def metrics():
    """The success metrics of the proposal for the final method with visit memory, as written by summarize_final.py."""
    return md_section((FINAL_ROOT / "iwildcam" / "final.md").read_text(), "Success metrics of the proposal, final method with visit memory")


def ddr():
    """Both DDR test runs: the first one (A, method as proposed with trained heads) and the second attempt."""
    first = md_section((FINAL_ROOT / "ddr" / "ddr_final.md").read_text(), "A: as proposed")
    second = md_section((FINAL_ROOT / "ddr2" / "test.md").read_text(), "DDR second attempt, test photos")
    return first, second


def md_table(text, first_header):
    """Rows (lists of cell strings) of the markdown table whose header starts with `first_header`."""
    lines = text.splitlines()
    i = next(i for i, line in enumerate(lines) if line.startswith("| " + first_header))
    rows = []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def speed():
    """The speed-limit tables of results/final/speed/speed.md (scripts/summarize_speed.py), by first header."""
    text = (FINAL_ROOT / "speed" / "speed.md").read_text()
    heads = ("method", "final method minus ..., accuracy", "final method minus ..., balanced accuracy", "looks chosen by",
             "difference, accuracy", "looks that find the sign", "class")
    return {h: md_table(text, h) for h in heads}


def cct(fixed=False, dataset="cct"):
    """The CCT-20 tables of results/final/cct/cct.md, or cct_fixed.md (the rerun with the vote fix), by first header.
    dataset="wellington" reads results/final/wellington/wellington.md, written by the same script."""
    name = "wellington.md" if dataset == "wellington" else "cct_fixed.md" if fixed else "cct.md"
    text = (FINAL_ROOT / dataset / name).read_text()
    heads = ("method", "difference, accuracy", "looks chosen by", "difference, accuracy without memory", "looks that find the animal")
    return {h: md_table(text, h) for h in heads}


def synthetic():
    """Looks budget, shrinkage sweep and All-9 from results/synthetic/summary.md (scripts/synthetic_study.py)."""
    text = (paths.RESULTS / "synthetic" / "summary.md").read_text()
    def pm(cell):                                                       # "74.1 +- 1.4" -> (74.1, 1.4)
        return tuple(float(x) for x in cell.split("\u00b1"))
    looks = [(int(r[0]), *pm(r[2]), *pm(r[3])) for r in md_table(text, "looks")]
    lam = [(float(r[0]), float(r[3]), float(r[5])) for r in md_table(text, "lam")]
    all9, all9_passes = map(float, re.search(r"All-9: ([\d.]+)% \(([\d.]+) passes\)", text).groups())
    chosen = [float(x) for x in re.search(r"per seed: \[([^\]]+)\]", text).group(1).split(",")]
    return dict(looks=looks, lam=lam, all9=all9, all9_passes=all9_passes, chosen=chosen)


def letter(ax, ch, x=-0.02, y=1.0):
    """Bold panel letter in the top-left corner, outside the axes (as in journal figures)."""
    ax.text(x, y, ch, transform=ax.transAxes, ha="right", va="bottom", fontsize=14, fontweight="bold")


def fig_curves(data, out):
    """Accuracy against the number of looks, without visit memory. Mean and standard deviation over the 3 seeds."""
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.55), layout="constrained")
    x = np.arange(5)
    for ax, (enc, _) in zip(axes, ENCODERS):
        d = data[enc]
        for ys, col, mk, lab in ((d["first_curve"], C_FIRST, "D", "as proposed"), (d["random_curve"], C_RANDOM, "s", "random looks"),
                                 (d["curve"], C_FINAL, "o", "final method")):
            m = np.array([v.mean() for v in ys])
            s = np.array([v.std() for v in ys])
            ax.errorbar(x, m, yerr=s, color=col, marker=mk, capsize=2, label=lab, ms=4.5)
        ax.axhline(d["all9"][1], color=C_REF, ls="--", lw=1, label="every crop ($10T$ passes)")
        ax.set_xticks(x)
        ax.set_xlabel("looks per clip")
        ax.set_title(d["name"], fontsize=12)
    axes[0].set_ylabel("accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=4)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_diagnosis(hits, out):
    """The midpoint diagnosis. Panel a is the crop classifier alone (scripts/diagnose_crops.py, DINOv2 seed 0), panel b
    where 2 looks land with the method as proposed, the baselines and the midpoint method."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.5), layout="constrained", gridspec_kw={"width_ratios": [1, 1.7]})
    a.bar([0, 1], [42.9, 85.5], width=0.55, color=[C_FIRST, C_FINAL])
    a.axhline(62.5, color=C_REF, ls="--", lw=1, label="glance, whole frame")
    a.legend(loc="upper left")
    a.set_xticks([0, 1])
    a.set_xticklabels(["clip labels", "empty class"])
    a.set_xlim(-0.6, 1.6)
    a.set_ylim(0, 112)
    a.set_yticks([0, 20, 40, 60, 80, 100])
    a.set_ylabel("top-1, animal crops (%)")
    letter(a, "a", x=-0.2)
    names = ["random", "proposed", "motion", "attention", "midpoint"]
    vals = [hits["random"], hits["eig_first"], hits["motion"], hits["attention"], hits["eig_mid"]]
    b.bar(np.arange(5), vals, width=0.6, color=[C_RANDOM, C_FIRST, C_BASE, C_BASE, C_FINAL])
    b.axhline(hits["chance"], color=C_REF, ls="--", lw=1, label="chance")
    b.legend(loc="upper left")
    b.set_xticks(np.arange(5))
    b.set_xticklabels(names)
    b.set_xlim(-0.6, 4.6)
    b.set_ylim(0, 112)
    b.set_yticks([0, 20, 40, 60, 80, 100])
    b.set_ylabel("looks on the animal (%)")
    letter(b, "b", x=-0.12)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_synthetic(syn, out):
    """Synthetic clips with a known R. Panel a is accuracy against looks, panel b against the shrinkage of A."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.55), layout="constrained")
    L = np.array(syn["looks"])                                          # looks, eyes mean, sd, random mean, sd
    a.errorbar(L[:, 0], L[:, 3], yerr=L[:, 4], color=C_RANDOM, marker="s", capsize=2, ms=4.5)
    a.errorbar(L[:, 0], L[:, 1], yerr=L[:, 2], color=C_FINAL, marker="o", capsize=2, ms=4.5)
    a.axhline(syn["all9"], color=C_REF, ls="--", lw=1)
    a.text(L[-1, 0], L[-1, 1] - 4, "eyes (EIG)", color=C_FINAL, ha="right", va="top")           # direct labels
    a.text(L[-1, 0], L[-1, 3] - 4, "random looks", color=C_RANDOM, ha="right", va="top")
    a.text(0, syn["all9"] + 1.5, f"all crops ({syn['all9_passes']:.0f} passes)", color=C_REF, ha="left", va="bottom")
    a.set_xticks(L[:, 0])
    a.set_xlabel("looks per clip")
    a.set_ylabel("accuracy (%)")
    a.set_ylim(30, 90)
    letter(a, "a", x=-0.09)
    lam = np.array(syn["lam"])                                          # lambda, eyes (2 looks), all crops
    b.axvspan(min(syn["chosen"]) - 0.02, max(syn["chosen"]) + 0.02, color="#ececec", zorder=0,
              label="chosen by held-out likelihood")
    b.plot(lam[:, 0], lam[:, 2], color=C_REF, marker="^", ls="--", ms=5, label="all crops")
    b.plot(lam[:, 0], lam[:, 1], color=C_FINAL, marker="o", ms=4.5, label="eyes, 2 looks")
    b.set_xlabel(r"shrinkage $\lambda$ in $A_\lambda = (1-\lambda)A + \lambda I$")
    b.set_ylim(30, 90)
    b.set_xlim(-0.03, 1.03)
    b.legend(loc="lower right")
    letter(b, "b", x=-0.09)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_method(dump, frames, out, clip_id=None):
    """Method figure. Panels are (a) the glance frames, (b) P(animal) per crop, (c) the selected crop at 2x
    and (d) the posterior."""
    D = pickle.load(open(dump, "rb"))                                  # a small dump with the chosen clips
    cats = pd.read_csv(paths.DATA / "raw" / "iwildcam_v2.0" / "categories.csv")
    name_of = dict(zip(cats["y"], cats["name"]))
    names = {i: (lambda n: n[:1].upper() + n[1:])(name_of[int(y)]) for i, y in enumerate(D["classes"])}
    clips = {c.clip_id: c for c in D["clips"]}
    c = clips.get(clip_id, D["clips"][0])
    o0, o2 = run(c, D["model"], D["rule"], budget=0), run(c, D["model"], D["rule"], budget=2)
    rows = frames[frames.clip_id == c.clip_id].sort_values("frame_idx")
    imgs = [Image.open(paths.DATA / "raw" / "iwildcam_v2.0" / p).convert("RGB") for p in rows.path]
    f1, k1 = o2.looks[0]
    W, H = imgs[f1].size

    fig = plt.figure(figsize=(10, 2.15))
    gs = fig.add_gridspec(1, 5, width_ratios=[0.52, 0.5, 0.95, 0.62, 0.78], wspace=0.12,
                          left=0.03, right=0.995, bottom=0.12, top=0.88)
    sub = gs[0].subgridspec(min(len(imgs), 3), 1, hspace=0.05)          # a: the frames
    for i, im in enumerate(imgs[:3]):
        ax = fig.add_subplot(sub[i])
        ax.imshow(np.asarray(im.resize((256, 144))))
        ax.set_xticks([])
        ax.set_yticks([])
        if i == 0:
            letter(ax, "a", x=-0.04, y=1.02)
    ax = fig.add_subplot(gs[1])                                          # b: P(animal), 3 x 3 crop offsets
    pa = c.p_animal[f1].reshape(3, 3)
    ax.imshow(pa, cmap="Blues", vmin=0, vmax=1)
    for r in range(3):
        for q in range(3):
            ax.text(q, r, f"{pa[r, q]:.2f}", ha="center", va="center", fontsize=9.5,
                    color="white" if pa[r, q] > 0.6 else "black")
    r1, q1 = divmod(k1 - 1, 3)
    ax.add_patch(plt.Rectangle((q1 - 0.5, r1 - 0.5), 1, 1, fill=False, ec="black", lw=2))
    ax.set_xticks([])
    ax.set_yticks([])
    letter(ax, "b", x=-0.04, y=1.02)
    ax = fig.add_subplot(gs[2])                                          # c: the selected crop at 2x
    b = boxes()[k1]
    ax.imshow(np.asarray(imgs[f1].crop((b[0] * W, b[1] * H, b[2] * W, b[3] * H))))
    ax.set_xticks([])
    ax.set_yticks([])
    letter(ax, "c", x=-0.02, y=1.02)
    ax = fig.add_subplot(gs[4])                                          # d: posterior (names in gs[3])
    top = list(np.argsort(-o2.p)[:3])[::-1]
    y = np.arange(len(top))
    ax.barh(y + 0.19, [o0.p[k] for k in top], height=0.36, color=C_BASE, label="glance")
    ax.barh(y - 0.19, [o2.p[k] for k in top], height=0.36, color=C_FINAL, label="+ 2 looks")
    ax.set_yticks(y)
    ax.set_yticklabels([names[k] for k in top], fontsize=10.5, fontstyle="italic")
    for lab, k in zip(ax.get_yticklabels(), top):
        if k == c.label:
            lab.set_fontweight("bold")
    ax.tick_params(axis="y", left=False, right=False)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.legend(loc="lower right", fontsize=9.5)
    box = gs[3].get_position(fig)
    fig.text(box.x0 + 0.005, 0.88, "d", ha="left", va="bottom", fontsize=14, fontweight="bold")
    fig.savefig(out, dpi=200, bbox_inches=None)
    plt.close(fig)


def fmt(v):
    return "&ndash;" if v is None else f"{v:.1f}"


def table_html(data):
    """Table 1: every method of the final run, with visit memory, and without it in grey."""
    head = "<tr><th>Encoder</th>" + "".join(f"<th>{lab}<br><span>{n}</span></th>" for _, lab, n in METHODS) + "</tr>"
    rows = []
    for enc, _ in ENCODERS:
        d, cells = data[enc], []
        for m, _, _ in METHODS:
            mem, plain = d[m]
            extra = f" ({d['stop_looks'][0]:.1f})" if m == "eyesmix_stop" else ""
            big = f"<b>{fmt(mem)}</b>" if m == "eyesmix_b2" else fmt(mem)
            cells.append(f"<td>{big}{extra}<span>{fmt(plain)}</span></td>")
        rows.append(f"<tr><td>{d['name']}</td>{''.join(cells)}</tr>")
    return f'<table class="table results-table"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'


def large_runs():
    """With memory, the large encoder on every frame (added after the test run, scripts/large_glance.py), where it was run."""
    out = {}
    for enc, _ in ENCODERS:
        name = LOOKER[enc] + "-boxes-preview-gated-mem-bal1-cal"
        if any((FINAL_ROOT / "iwildcam" / name).glob("seed*/clips.csv.gz")):
            out[enc] = acc(load(name, FINAL_ROOT), "glance_mem")
    return out


def cost_html(lat, data, large):
    """Table 3: encoder time per clip on my laptop, for the mean clip length, next to the accuracy with memory."""
    head = ("<tr><th>Encoder</th><th>Glance<br><span>ms</span></th><th>Glance + 2 looks<br><span>ms</span></th>"
            "<th>Every crop<br><span>ms</span></th><th>Glance<br><span>accuracy</span></th><th>Final method<br><span>accuracy</span></th>"
            "<th>Every crop<br><span>accuracy</span></th><th>Large encoder, every frame<br><span>ms</span></th>"
            "<th>Large encoder, every frame<br><span>accuracy</span></th></tr>")
    rows = []
    for enc, name in ENCODERS:
        g, l, T = lat[enc], lat[LOOKER[enc]], data[enc]["T"]
        glance = g["glance_7"] * T / 7
        two, every = glance + 2 * l["one_look"], glance + 9 * T * l["all_crops_63"] / 63
        d = data[enc]
        rows.append(f"<tr><td>{name}</td><td>{glance:.0f}</td><td>{two:.0f}</td><td>{every:.0f}</td>"
                    f"<td>{fmt(d['glance'][0])}</td><td><b>{fmt(d['eyesmix_b2'][0])}</b></td><td>{fmt(d['all9'][0])}</td>"
                    + (f"<td>{l['glance_7'] * T / 7:.0f}</td><td>{fmt(large[enc])}</td>" if enc in large else "<td>&ndash;</td><td>&ndash;</td>")
                    + "</tr>")
    return f'<table class="table results-table"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'


def history_html(data, hist):
    """Table 3: the method as proposed, the midpoint method and the final method, two looks each, on the same test clips."""
    head = "<tr><th></th>" + "".join(f"<th>{n}</th>" for _, n in ENCODERS) + "</tr>"
    lines = [("As proposed", "proposed"), ("Midpoint method", "midpoint")]
    rows = [f"<tr><td>{lab}</td>" + "".join(f"<td>{fmt(data[e][k])}</td>" for e, _ in ENCODERS) + "</tr>" for lab, k in lines]
    rows.append("<tr><td>Final method without memory</td>" + "".join(f"<td>{fmt(data[e]['eyesmix_b2'][1])}</td>" for e, _ in ENCODERS) + "</tr>")
    rows.append("<tr><td>Final method</td>" + "".join(f"<td><b>{fmt(data[e]['eyesmix_b2'][0])}</b></td>" for e, _ in ENCODERS) + "</tr>")
    rows.append("<tr><td>Final minus midpoint (points)</td>" + "".join(
        f"<td>{hist[e][0]:+.1f}<span>[{hist[e][1]:+.1f}, {hist[e][2]:+.1f}]</span></td>" for e, _ in ENCODERS) + "</tr>")
    return f'<table class="table results-table"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'


def verdict(ok, note=""):
    icon, word = ("check", "pass") if ok else ("times", "fail")
    return f'<span class="verdict {word}"><i class="fas fa-{icon}"></i> {word}</span>' + (f"<span>{note}</span>" if note else "")


METRIC_NAMES = {"1.": "1. Gain over the glance (points)", "2.": "2. Gain over random looks (points)", "3.": "3. Share of the gain of every crop",
                "4.": "4. Greedy pair against the best pair (dropped at the midpoint)", "5.": "5. EIG of eq. (3) ranks the looks (Spearman)",
                "5b.": "5b. Two-branch EIG ranks the looks (Spearman)", "6.": "6. Calibration error (ECE)"}


def metrics_html(rows, hits):
    """Table 4: the success metrics of the proposal, final method with visit memory (rows of final.md)."""
    body = []
    for name, thresh, *cells, result in rows:
        label = METRIC_NAMES[name.split()[0]]
        res = verdict(result == "pass") if result in ("pass", "fail") and not name.startswith("4.") else "&ndash;"
        body.append(f"<tr><td>{label}</td><td>{thresh.replace('>=', '&ge;').replace('<=', '&le;')}</td>"
                    + "".join(f"<td>{c}</td>" for c in cells) + f"<td>{res}</td></tr>")
    body.append(f"<tr><td>Looks that land on the animal (%)</td><td>chance is {hits['chance']:.0f}</td>"
                + "".join(f"<td>{hits['final'][e]:.0f}</td>" for e, _ in ENCODERS) + "<td>&ndash;</td></tr>")
    head = "<tr><th>Metric</th><th>Threshold</th>" + "".join(f"<th>{n}</th>" for _, n in ENCODERS) + "<th>Result</th></tr>"
    return f'<table class="table results-table metrics-table"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'


def ablation_html(ab):
    """Table 5: change in accuracy when one part is removed, with visit memory, mean of the four encoders last."""
    head = "<tr><th>Removed</th>" + "".join(f"<th>{n}</th>" for _, n in ENCODERS) + "<th>Mean</th></tr>"
    rows = []
    for i, (label, _, _) in enumerate(ABLATION):
        z = [ab[e, i] for e, _ in ENCODERS]
        rows.append(f"<tr><td>{label}</td>" + "".join(f"<td>{v[0]:+.1f}<span>[{v[1]:+.1f}, {v[2]:+.1f}]</span></td>" for v in z)
                    + f"<td><b>{np.mean([v[0] for v in z]):+.1f}</b></td></tr>")
    return f'<table class="table results-table ladder-table"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'


def ddr_html(rows, names):
    """Table 6 or 7: accuracy (%) with quadratic kappa under it, per encoder, for the rows of a DDR table."""
    head = "<tr><th></th>" + "".join(f"<th>{n}</th>" for _, n in ENCODERS) + "</tr>"
    body = []
    for row in rows:
        if row[0] not in names:
            continue
        cells = []
        for c in row[1:]:
            m = re.match(r"([\d.]+) \((?:kappa )?([\d.]+)\)", c)
            cells.append(f"<td>{m.group(1)}<span>&kappa; {float(m.group(2)):.2f}</span></td>" if m else "<td>&ndash;</td>")
        bold = names[row[0]].startswith("2 looks by EIG")
        label = f"<b>{names[row[0]]}</b>" if bold else names[row[0]]
        body.append(f"<tr><td>{label}</td>{''.join(cells)}</tr>")
    for row in rows:
        if row[0].startswith("**EIG - glance**") or row[0].startswith("**EIG - random**"):
            what = "EIG minus glance (points)" if "glance" in row[0] else "EIG minus random (points)"
            cells = "".join(f"<td>{c.split(' [')[0]}<span>[{c.split(' [')[1]}</span></td>" for c in row[1:])
            body.append(f"<tr><td>{what}</td>{cells}</tr>")
    return f'<table class="table results-table ddr-table"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'


def speed_html(t):
    """Tables 8 and 9: speed limits. Cells 'accuracy / balanced (ms)' become the accuracy with the rest under it."""
    names = [n for _, n in ENCODERS]
    head = "<tr><th></th>" + "".join(f"<th>{n}</th>" for n in names) + "</tr>"

    def acc_cell(c):
        m = re.match(r"([\d.]+) / ([\d.]+)(?: \((\d+) ms\))?", c)
        if not m:
            return "<td>&ndash;</td>"
        ms = f", {m.group(3)}&nbsp;ms" if m.group(3) else ""
        return f"<td>{m.group(1)}<span>bal. {m.group(2)}{ms}</span></td>"

    def diff_cell(c):
        return f"<td>{c.split(' [')[0]}<span>[{c.split(' [')[1]}</span></td>" if " [" in c else "<td>&ndash;</td>"

    def rows_html(rows, labels, cell):
        out = []
        for r in rows:
            if r[0] in labels:
                lab = labels[r[0]]
                out.append(f"<tr><td>{lab}</td>{''.join(cell(c) for c in r[1:])}</tr>")
        return out

    first = rows_html(t["method"], SPEED_ROWS, acc_cell) + rows_html(t["final method minus ..., accuracy"], SPEED_DIFFS, diff_cell)
    second = (rows_html(t["looks chosen by"], SPEED_LOOKS, acc_cell) + rows_html(t["difference, accuracy"], SPEED_LOOK_DIFFS, diff_cell)
              + [f"<tr><td>{SPEED_FIND[r[0]]}</td>" + "".join(f"<td>{c}</td>" for c in r[1:]) + "</tr>" for r in t["looks that find the sign"] if r[0] in SPEED_FIND])
    table = lambda body: f'<table class="table results-table"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'
    return table(first), table(second)


def cct_html(t, rows=None, diffs=None, look_diffs=None):
    """Tables 10 and 11: CCT-20 (and 13, 14: Wellington, with their own rows). Same cells as the speed tables, and
    'no memory / memory' in the looks table."""
    rows, diffs, look_diffs = rows or CCT_ROWS, diffs or CCT_DIFFS, look_diffs or CCT_LOOK_DIFFS
    names = [n for _, n in ENCODERS]
    head = "<tr><th></th>" + "".join(f"<th>{n}</th>" for n in names) + "</tr>"

    def acc_cell(c):
        m = re.match(r"([\d.]+) / ([\d.]+)(?: \((\d+) ms\))?", c)
        if not m:
            return "<td>&ndash;</td>"
        ms = f", {m.group(3)}&nbsp;ms" if m.group(3) else ""
        return f"<td>{m.group(1)}<span>bal. {m.group(2)}{ms}</span></td>"

    def mem_cell(c):
        m = re.match(r"([\d.]+)(?: / ([\d.]+))?", c)
        if not m:
            return "<td>&ndash;</td>"
        return f"<td>{m.group(1)}" + (f"<span>memory {m.group(2)}</span>" if m.group(2) else "") + "</td>"

    def diff_cell(c):
        return f"<td>{c.split(' [')[0]}<span>[{c.split(' [')[1]}</span></td>" if " [" in c else "<td>&ndash;</td>"

    def rows_html(rows, labels, cell):
        by = {r[0]: r for r in rows}
        return [f"<tr><td>{lab}</td>{''.join(cell(c) for c in by[k][1:])}</tr>" for k, lab in labels.items() if k in by]

    first = rows_html(t["method"], rows, acc_cell) + rows_html(t["difference, accuracy"], diffs, diff_cell)
    second = (rows_html(t["looks chosen by"], CCT_LOOKS, mem_cell) + rows_html(t["difference, accuracy without memory"], look_diffs, diff_cell)
              + [f"<tr><td>{CCT_FIND[r[0]]}</td>" + "".join(f"<td>{c}</td>" for c in r[1:]) + "</tr>" for r in t["looks that find the animal"] if r[0] in CCT_FIND])
    table = lambda body: f'<table class="table results-table"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'
    return table(first), table(second)


def video_rows(video_dir, name):
    """Rows of a tab-separated list written by make_videos.py. The page shows the videos in this order."""
    path = video_dir / name
    return [line.split("\t") for line in path.read_text().splitlines() if line] if path.exists() else []


def video_tag(rel):
    """A looping, muted video that loads and plays only while on screen (script at the end of the page)."""
    return (f'<video poster="{rel[:-4]}.jpg" data-inview controls muted loop playsinline preload="none" width="100%">'
            f'<source src="{rel}" type="video/mp4"></video>')


def and_list(xs):
    """'a', 'a and b', 'a, b and c'."""
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def who(names, right, noun):
    """One sentence saying which panels get the species right, from the panel names and a '1,0,...' string."""
    ok = [n for n, r in zip(names, right.split(",")) if r == "1"]
    bad = [n for n, r in zip(names, right.split(",")) if r != "1"]
    if not bad:
        return f"All four {noun} get it right."
    if not ok:
        return f"All four {noun} get it wrong."
    verb = lambda xs: "gets" if len(xs) == 1 else "get"
    s = f"{and_list(ok)} {verb(ok)} it right, and {and_list(bad)} {verb(bad)} it wrong."
    return s[0].upper() + s[1:]


def tabbed(items):
    """One video at a time, with a button per clip (script at the end of the page)."""
    if not items:
        return ""
    buttons = "".join(f'<button class="tag is-medium{" is-active" if i == 0 else ""}">{label}</button>'
                      for i, (label, _) in enumerate(items))
    blocks = "".join(block.replace('<div class="video-block', '<div hidden class="video-block', 1) if i else block
                     for i, (_, block) in enumerate(items))
    return f'<div class="clip-tabs">{buttons}</div><div class="clip-panels">{blocks}</div>'


def grid_items(video_dir, name, num):
    """Clip tabs for the baseline or encoder grids. Rows are file, species, frames, correct per panel, panel names."""
    items = []
    for file, species, T, right, panels in video_rows(video_dir, name):
        items.append((f"<i>{species}</i>", f"""
    <div class="video-block">
      {video_tag(f"static/videos/{file}")}
      <p class="caption"><b>Video {num[0]}.</b> <i>{species}</i>, {T} frame{"" if T == "1" else "s"}. {who(panels.split(","), right, "encoders" if "encoders" in name else "methods")}</p>
    </div>"""))
        num[0] += 1
    return tabbed(items)


def gallery_items(video_dir, num):
    """Clip tabs for the stopping-rule cards. Rows are file, species, frames, looks, correct, predicted."""
    items = []
    for file, species, T, looks, ok, pred in video_rows(video_dir, "gallery.txt"):
        n = int(looks)
        took = ("It stops right after the glance" if n == 0 else "It uses all four looks" if n == 4 else
                f"It takes {n} look{'' if n == 1 else 's'}")
        result = "and gets the species right" if ok == "1" else f"but ends on <i>{pred}</i>, which is wrong"
        label = f"<i>{species}</i>" + ("" if ok == "1" else ' <span class="tab-note">wrong</span>')
        items.append((label, f"""
    <div class="video-block card-block">
      {video_tag(f"static/videos/{file}")}
      <p class="caption"><b>Video {num[0]}.</b> <i>{species}</i>, {T} frame{"" if T == "1" else "s"}. {took} {result}.</p>
    </div>"""))
        num[0] += 1
    return tabbed(items)


def compare_items(video_dir, num):
    """Clip tabs for the side-by-side videos (as proposed | final). Rows are file, species, frames."""
    items = []
    for file, species, T in video_rows(video_dir, "videos.txt"):
        items.append((f"<i>{species}</i>", f"""
    <div class="video-block">
      {video_tag(f"static/videos/{file}")}
      <p class="caption"><b>Video {num[0]}.</b> <i>{species}</i>, {T} frame{"" if T == "1" else "s"}.</p>
    </div>"""))
        num[0] += 1
    return tabbed(items)


def visit_items(video_dir, num):
    """Clip tabs for the visit memory videos. Rows are file, species, clips, right without and with memory, minutes."""
    items = []
    for file, species, n, plain, mem, minutes in video_rows(video_dir, "visits.txt"):
        span = f"over {minutes} minutes" if int(minutes) > 1 else "within a minute"
        label = f"<i>{species}</i>" + ("" if int(mem) >= int(plain) else ' <span class="tab-note">worse</span>')
        items.append((label, f"""
    <div class="video-block">
      {video_tag(f"static/videos/{file}")}
      <p class="caption"><b>Video {num[0]}.</b> {n} clips in a row at one camera, {span}, starting with <i>{species}</i>.
      Without memory {plain} of {n} are right, with memory {mem} of {n}.</p>
    </div>"""))
        num[0] += 1
    return tabbed(items)


PAGE_FILE = Path(__file__).with_name("project_page_template.html")

CSS = """body { font-family: 'Noto Sans', 'Helvetica Neue', Arial, sans-serif; }
.publication-title, .publication-authors, .teaser { font-family: 'Google Sans', 'Noto Sans', 'Helvetica Neue', Arial, sans-serif; }
.publication-authors { color: #4a4a4a; }
.author-block { display: inline-block; }
.link-block a { margin-top: 5px; margin-bottom: 5px; }
.teaser .hero-body { padding-top: 0; padding-bottom: 3rem; }
.figure { display: block; width: 100%; margin: 0.75rem 0 0.25rem; }
.caption { font-size: 0.92rem; color: #4a4a4a; margin-bottom: 1.5rem; text-align: justify; }
.caption b { color: #363636; }
.results-carousel { overflow: hidden; padding: 0 3rem; }
.results-carousel .item { margin: 5px; overflow: hidden; border: 1px solid #ddd; padding: 0; font-size: 0; }
.results-carousel video { margin: 0; }
.results-table { width: 100%; font-variant-numeric: tabular-nums; }
.results-table th { font-weight: 600; font-size: 0.85rem; vertical-align: bottom; text-align: right; white-space: nowrap; }
.results-table th span { font-weight: 400; color: #7a7a7a; }
.results-table td { text-align: right; }
.results-table th:first-child, .results-table td:first-child { text-align: left; }
.results-table td span { display: block; font-size: 0.78rem; color: #7a7a7a; }
.results-table th.group { text-align: center; border-bottom-width: 1px; }
.metrics-table td:nth-child(2) { color: #4a4a4a; white-space: nowrap; }
.metrics-table td:first-child, .ladder-table td:first-child { white-space: nowrap; }
.verdict { font-weight: 600; white-space: nowrap; }
.results-table td span.verdict { display: inline; font-size: inherit; }
.verdict.pass { color: #198754; }
.verdict.fail { color: #c82333; }
.bench-nav { margin: 0.25rem 0 1.25rem; }
.bench-nav .tag { margin: 0 0.35rem 0.4rem 0; }
.bench-nav a.tag:hover { background: #363636; color: #fff; }
.results h3.title { margin-top: 2.5rem; scroll-margin-top: 1rem; }
video { display: block; border-radius: 4px; }
.video-block { margin-top: 1rem; }
.viewer { margin-top: 1rem; border: 1px solid #e4e4e4; border-radius: 8px; padding: 1rem 1.25rem 0.5rem; }
.viewer-cats { display: flex; flex-wrap: wrap; gap: 0.4rem; border-bottom: 1px solid #e4e4e4; padding-bottom: 0.9rem; }
.viewer-cats button { font: inherit; font-size: 0.95rem; padding: 0.45rem 0.9rem; border: 1px solid #dbdbdb;
  border-radius: 999px; background: #fff; color: #363636; cursor: pointer; }
.viewer-cats button span { color: #7a7a7a; font-size: 0.8rem; margin-left: 0.2rem; }
.viewer-cats button.is-active { background: #363636; border-color: #363636; color: #fff; }
.viewer-cats button.is-active span { color: #d0d0d0; }
.viewer-desc { margin: 0.9rem 0 0.25rem; font-size: 0.95rem; }
.card-block { max-width: 560px; margin-left: auto; margin-right: auto; }
.tab-note { font-style: normal; font-size: 0.75rem; color: #c82333; margin-left: 0.2rem; }
.clip-tabs .tag.is-active .tab-note { color: #ffb3b3; }
.videos h3.title { margin-top: 2.5rem; scroll-margin-top: 1rem; }
.clip-tabs { margin: 0.75rem 0 0.25rem; }
.clip-tabs .tag { margin: 0 0.35rem 0.4rem 0; border: 0; cursor: pointer; }
.clip-tabs .tag.is-active { background: #363636; color: #fff; }
@media (max-width: 600px) {
  .metrics-table td:first-child, .ladder-table td:first-child { white-space: normal; min-width: 9rem; }
}
pre { white-space: pre; overflow-x: auto; }
.method h4 { font-size: 1.1rem; margin: 1.6rem 0 0.4rem; }
.method ul { margin-top: 0.25rem; }
.method li { margin-bottom: 0.3rem; }
.katex { font-size: 1.08em; }
.katex-display { margin: 0.7rem 0 0.9rem; padding: 0.2rem 0; overflow-x: auto; overflow-y: hidden; }
@media (max-width: 600px) { .katex-display { font-size: 0.72em; } }
"""


SPEED_ROWS = {"vanilla: glance only, heads of the proposal": "Vanilla: glance only",
              "as proposed: 2 looks by EIG, small encoder": "Method as proposed, 2 looks",
              "midpoint method": "Midpoint method, 2 looks",
              "**final method**: glance by the small encoder, 2 looks by the large one": "<b>Final method, 2 looks</b>",
              "the large encoder on the whole photo (glance only)": "Large encoder on the whole photo",
              "the whole photo at 448 px, small encoder (B1)": "Whole photo at 448&nbsp;px (B1)"}
SPEED_DIFFS = {"vanilla": "Final minus vanilla (points)", "the method as proposed": "Final minus as proposed (points)",
               "the large encoder on the whole photo": "Final minus large encoder (points)"}
SPEED_LOOKS = {"2 random looks (10 draws)": "2 random looks", "2 looks by attention": "2 looks by attention (B3)",
               "2 looks by EIG": "<b>2 looks by EIG</b>", "every crop (9 looks)": "Every crop",
               "best pair of looks (knows the label, a ceiling)": "Best pair of looks*"}
SPEED_LOOK_DIFFS = {"EIG minus random": "EIG minus random (points)", "EIG minus attention": "EIG minus attention (points)",
                    "best pair minus EIG (how far from the best)": "Best pair minus EIG (points)"}
SPEED_FIND = {"2 random looks": "A random look finds the sign (%)", "2 looks by EIG": "A look by EIG finds the sign (%)"}
CCT_ROWS = {"vanilla: glance only, heads of the proposal": "Vanilla: glance only",
            "as proposed: 2 looks by EIG, small encoder": "Method as proposed, 2 looks",
            "midpoint method": "Midpoint method, 2 looks",
            "glance only, heads of the final method": "Glance only, final heads, eq. (1)",
            "plain glance: the same heads, frames averaged, no prior division (added)": "Plain glance: final heads, frames averaged&dagger;",
            "**final method** without memory": "<b>Final method, 2 looks</b>",
            "**final method** with visit memory": "Final method with visit memory",
            "the large encoder on every frame": "Large encoder on every frame",
            "every frame at 448 px, small encoder (B1, time not measured)": "Every frame at 448&nbsp;px (B1)"}
CCT_DIFFS = {"final minus vanilla": "Final minus vanilla (points)",
             "final minus the glance with the same heads (prediction: >= 2)": "Final minus glance, same heads (points)",
             "final minus the plain glance (added)": "Final minus plain glance&dagger; (points)",
             "final minus the large encoder on every frame": "Final minus large encoder (points)"}
CCT_LOOKS = {"glance only": "Glance only (eq. 1)", "2 random looks": "2 random looks", "2 looks by motion": "2 looks by motion (B2)",
             "2 looks by attention": "2 looks by attention (B3)", "2 looks by EIG": "<b>2 looks by EIG</b>",
             "every crop": "Every crop", "best pair of looks (knows the label, a ceiling)": "Best pair of looks*"}
CCT_LOOK_DIFFS = {"EIG minus random (prediction: >= 1)": "EIG minus random (points)",
                  "best pair minus EIG (how far from the best)": "Best pair minus EIG (points)"}
WEL_ROWS = {k.replace(" (added)", ""): v.replace("&dagger;", "") for k, v in CCT_ROWS.items()}     # pre-registered here
WEL_ROWS = dict(list(WEL_ROWS.items())[:6] + [("final method without the vote fix", "Final method without the vote fix")]
                + list(WEL_ROWS.items())[6:])
WEL_DIFFS = {"final minus the glance with the same heads (prediction: >= 2)": "Final minus glance, same heads (points)",
             "final minus the plain glance (prediction 2: >= 2)": "Final minus plain glance (points)",
             "final minus the large encoder on every frame": "Final minus large encoder (points)",
             "final minus the final without the vote fix": "Final minus final without the fix (points)"}
WEL_LOOK_DIFFS = {"EIG minus random (prediction: >= 1)": "EIG minus random (points)", "EIG minus motion": "EIG minus motion (points)",
                  "best pair minus EIG (how far from the best)": "Best pair minus EIG (points)"}
CCT_FIND = {"2 random looks": "A random look finds the animal (%)", "2 looks by EIG": "A look by EIG finds the animal (%)"}
DDR_NAMES = {"glance only": "Glance only", "2 random looks": "2 random looks", "2 looks by attention": "2 looks by attention (B3)",
             "2 looks by EIG": "2 looks by EIG", "EIG decides how many": "EIG decides how many", "every crop": "Every crop",
             "whole photo at 2x": "Whole photo at 448 px (B1)", "whole photo at 448 px, small encoder": "Whole photo at 448 px (B1)",
             "best pair (knows the grade)": "Best pair (knows the grade)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(paths.REPO / "docs" / "project_page"))
    ap.add_argument("--final-dump", default="", help="pickle from run_eval --dump (final DINOv2 method) for the method figure")
    ap.add_argument("--method-clip", default="test-21635")
    ap.add_argument("--latency", default=str(FINAL_ROOT / "latency_mac.json"))
    args = ap.parse_args()
    out = Path(args.out)
    for sub in ("images", "css", "pdf"):
        (out / "static" / sub).mkdir(parents=True, exist_ok=True)
    for name in ("final_report.pdf", "midpoint_memo.pdf"):                                                 # linked from the page
        shutil.copy2(paths.REPO / "docs" / name, out / "static" / "pdf" / name)
    for name in ("results", "failures", "memory"):                                                         # figures of the report
        shutil.copy2(paths.REPO / "docs" / "figures" / f"{name}.png", out / "static" / "images" / f"{name}.png")
    frames = pd.read_csv(paths.processed("iwildcam") / "frames.csv")
    data, lat = numbers(), json.load(open(args.latency))
    hits, hist, syn = look_hits(frames), history(), synthetic()
    first, second = ddr()
    speed_tables = speed_html(speed())
    cct_tables = cct_html(cct())
    cct_fixed = cct_html(cct(fixed=True))
    wel_tables = cct_html(cct(dataset="wellington"), WEL_ROWS, WEL_DIFFS, WEL_LOOK_DIFFS)
    fig_curves(data, out / "static" / "images" / "curves.png")
    fig_diagnosis(hits, out / "static" / "images" / "diagnosis.png")
    fig_synthetic(syn, out / "static" / "images" / "synthetic.png")
    if args.final_dump:
        fig_method(args.final_dump, frames, out / "static" / "images" / "method.png", args.method_clip)
    E = [e for e, _ in ENCODERS]
    final = [data[e]["eyesmix_b2"][0] for e in E]
    times = [(lat[e]["glance_7"] * data[e]["T"] / 7, lat[LOOKER[e]]["one_look"]) for e in E]
    ratio = [(g + 2 * l) / g for g, l in times]
    on_animal = list(hits["final"].values())
    rng = lambda xs, f=".1f": f"{min(xs):{f}}&ndash;{max(xs):{f}}"
    looks = {n: (e, r) for n, e, _, r, _ in syn["looks"]}
    lam = {round(x, 2): a9 for x, _, a9 in syn["lam"]}
    vids, num = out / "static" / "videos", [2]                                    # Video 1 is the teaser
    vs, bc = video_stats(), baseline_counts(vids)
    page = (PAGE_FILE.read_text().replace("__TABLE__", table_html(data))
            .replace("__COST__", cost_html(lat, data, large_runs()))
            .replace("__HISTORY__", history_html(data, hist))
            .replace("__METRICS__", metrics_html(metrics(), hits))
            .replace("__ABLATION__", ablation_html(ablation()))
            .replace("__DDR1__", ddr_html(first, DDR_NAMES))
            .replace("__DDR2__", ddr_html(second, DDR_NAMES))
            .replace("__SPEED1__", speed_tables[0])
            .replace("__SPEED2__", speed_tables[1])
            .replace("__CCT1__", cct_tables[0])
            .replace("__CCT2__", cct_tables[1])
            .replace("__CCT3__", cct_fixed[0])
            .replace("__WEL1__", wel_tables[0])
            .replace("__WEL2__", wel_tables[1])
            .replace("__BASELINES__", grid_items(vids, "baselines.txt", num))
            .replace("__ENCODERS__", grid_items(vids, "encoders.txt", num))
            .replace("__GALLERY__", gallery_items(vids, num))
            .replace("__COMPARE__", compare_items(vids, num))
            .replace("__VISITS__", visit_items(vids, num))
            .replace("__STOP_LOOKS__", f"{vs['stop_looks']:.1f}")
            .replace("__V_POOL__", str(vs["pool"]))
            .replace("__V_BETTER__", str(vs["better"]))
            .replace("__V_WORSE__", str(vs["worse"]))
            .replace("__V_FIXES__", str(vs["fixes"]))
            .replace("__V_BREAKS__", str(vs["breaks"]))
            .replace("__V_VS_MOTION__", f"{vs['vs_motion']:.1f}")
            .replace("__B_EIG__", bc["EIG"])
            .replace("__B_MOTION__", bc["motion"])
            .replace("__NB__", str(len(video_rows(vids, "baselines.txt"))))
            .replace("__NE__", str(len(video_rows(vids, "encoders.txt"))))
            .replace("__NG__", str(len(video_rows(vids, "gallery.txt"))))
            .replace("__NC__", str(len(video_rows(vids, "videos.txt"))))
            .replace("__NV__", str(len(video_rows(vids, "visits.txt"))))
            .replace("__FINAL__", rng(final))
            .replace("__VS_MID__", rng([hist[e][0] for e in E]))
            .replace("__RATIO__", rng(ratio))
            .replace("__HITS__", rng(on_animal, ".0f"))
            .replace("__HIT_MID__", f"{hits['eig_mid']:.0f}")
            .replace("__CHANCE__", f"{hits['chance']:.0f}")
            .replace("__FIRST_HIT__", f"{hits['eig_first']:.0f}")
            .replace("__SYN_EYES2__", f"{looks[2][0]:.0f}")
            .replace("__SYN_RAND2__", f"{looks[2][1]:.0f}")
            .replace("__SYN_GLANCE__", f"{looks[0][0]:.0f}")
            .replace("__SYN_ALL9__", f"{syn['all9']:.0f}")
            .replace("__SYN_ALL9_PASSES__", f"{syn['all9_passes']:.0f}")
            .replace("__SYN_LAM0__", f"{lam[0.0]:.0f}")
            .replace("__SYN_LAMBEST__", f"{max(lam.values()):.0f}"))
    left = sorted(set(re.findall(r"__[A-Z0-9_]+__", page)))
    assert not left, f"placeholders not filled: {left}"
    (out / "static" / "css" / "index.css").write_text(CSS)
    (out / "index.html").write_text(page)
    print(f"wrote {out / 'index.html'}")


if __name__ == "__main__":
    main()
