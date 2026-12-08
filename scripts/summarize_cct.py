"""The tables of docs/cct_protocol.md (scripts/cct.sh) and docs/wellington_protocol.md (scripts/wellington.sh).

    EYES_RESULTS=results/final python scripts/summarize_cct.py [--dev] [--fixed]      writes results/final/cct/cct.md
    EYES_RESULTS=results/final python scripts/summarize_cct.py --dataset wellington --fixed [--dev]

Clip accuracy (%) on the test clips of the 9 new locations, mean of 3 seeds. Balanced accuracy is the mean of the
per-species accuracies. Intervals come from resampling the test locations, the same resample for every seed.
Encoder time per clip on my laptop (latency_mac.json) for the mean clip length.

The plain glance (scripts/plain_glance.py) is a baseline added after the dev check and before any test number: the
glance head of the final method with its log probabilities averaged over the frames, no prior division. It is not in
the protocol, so its rows are marked.
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

from eyes import paths
from eyes.boxes import crop_labels, load_detections
from summarize_final import NAMES, PAIRS
from summarize_speed import cell, diff, fmt, score

FLAGS = "-boxes-preview-gated-mem-bal1-cal"
TITLE = {"cct": "CCT-20", "wellington": "Wellington Camera Traps"}
DS = "cct"
THRESH = dict(gain=2.0, beats_random=1.0)              # success metrics 1 and 2 of the proposal


def runs_of(tag, dev):
    d = paths.RESULTS / DS / (tag + ("-dev" if dev else ""))
    files = sorted(d.glob("seed*/clips.csv.gz")) or sorted(d.glob("seed*/clips_slim.csv.gz"))
    return {int(re.search(r"seed(\d+)", str(f)).group(1)): pd.read_csv(f) for f in files}


def found(runs, m, holds):
    """Share (%) of clips with a box where a taken look holds at least half of an animal box, mean over seeds and draws."""
    out = []
    for df in runs.values():
        d = df[df.method == m]
        hit, n = 0, 0
        for c, looks in zip(d.clip_id, d.looks):
            if not holds.get(c, {}):
                continue
            n += 1
            hit += any(holds[c].get(int(p.split("-")[0]), np.zeros(9, bool))[int(p.split("-")[1]) - 1]
                       for p in str(looks).split(";") if p and p != "nan")
        out.append(100 * hit / max(n, 1))
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="the check on the scalar location (final flags only)")
    ap.add_argument("--fixed", action="store_true", help="the runs with the vote fix (docs/vote_fix.md), writes cct_fixed.md")
    ap.add_argument("--dataset", default="cct", choices=sorted(TITLE))
    args = ap.parse_args()
    global DS
    DS = ds = args.dataset
    lat = json.load(open(paths.RESULTS / "latency_mac.json"))
    frames = pd.read_csv(paths.processed(ds) / "frames.csv")
    content = crop_labels(frames, load_detections(paths.processed(ds) / "boxes.json"))
    holds = {}
    for (c, f), row in zip(zip(frames.clip_id, frames.frame_idx), content == 1):
        if row.any():
            holds.setdefault(c, {})[f] = row

    V = "-vpt" if args.fixed else ""
    val = "-val" if ds == "cct" else ""                 # CCT-20 fits the scalars on its validation location
    fl = FLAGS + V + val
    R = {g: dict(proposed=runs_of(g + V + val, args.dev), midpoint=runs_of(g + "-boxes-preview-gated-tau" + V + val, args.dev),
                 final=runs_of(f"{g}_{l}{fl}", args.dev), large=runs_of(l + fl, args.dev), plain=runs_of(f"plain_glance-{g}", args.dev),
                 unfixed=runs_of(f"{g}_{l}{FLAGS}{val}", args.dev) if args.fixed else {}) for g, l in PAIRS}
    some = next(r for f in R.values() for r in f.values() if r)
    first = some[next(iter(some))]
    n, T = first.query("method == 'glance'").clip_id.nunique(), first.query("method == 'glance'")["T"].mean()
    n_loc = first.query("method == 'glance'").camera.nunique()
    where = (("the scalar location, half fits and half is scored" if ds == "cct" else "another 10% of the training locations")
             + " (a check that the code runs)" if args.dev else f"the test clips of the {n_loc} new locations")
    head = lambda h: ["| " + h + " | " + " | ".join(NAMES[g] for g, _ in PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
    again = ", run again with the vote fix of docs/vote_fix.md" if args.fixed and ds == "cct" else ", with the vote fix" if args.fixed else ""
    L = [f"# {TITLE[ds]} ({'dev check' if args.dev else 'test'}{again}, docs/{ds}_protocol.md)\n",
         f"{n} clips, {where}, {T:.2f} frames per clip. Accuracy / balanced accuracy (%), mean of 3 seeds. Encoder time "
         "per clip on my laptop. Differences in points with the 95% interval from resampling the locations.\n"]

    g7 = lambda e: lat[e]["glance_7"] * T / 7
    added = " (added)" if ds == "cct" else ""             # on CCT-20 the plain glance came after the protocol, on Wellington with it
    pred2 = added or " (prediction 2: >= 2)"
    rows = [("vanilla: glance only, heads of the proposal", "proposed", "glance", lambda g, l: g7(g)),
            ("as proposed: 2 looks by EIG, small encoder", "proposed", "eyes_b2", lambda g, l: g7(g) + 2 * lat[g]["one_look"]),
            ("midpoint method", "midpoint", "eyesmix_b2", lambda g, l: g7(g) + 2 * lat[g]["one_look"]),
            ("glance only, heads of the final method", "final", "glance", lambda g, l: g7(g)),
            (f"plain glance: the same heads, frames averaged, no prior division{added}", "plain", "glance_plain", lambda g, l: g7(g)),
            ("**final method** without memory", "final", "eyesmix_b2", lambda g, l: g7(g) + 2 * lat[l]["one_look"]),
            *([("final method without the vote fix", "unfixed", "eyesmix_b2", lambda g, l: g7(g) + 2 * lat[l]["one_look"])] if args.fixed else []),
            ("glance only with visit memory", "final", "glance_mem", lambda g, l: g7(g)),
            ("**final method** with visit memory", "final", "eyesmix_b2_mem", lambda g, l: g7(g) + 2 * lat[l]["one_look"]),
            ("the large encoder on every frame", "large", "glance", lambda g, l: g7(l)),
            ("the large encoder on every frame, with memory", "large", "glance_mem", lambda g, l: g7(l)),
            ("every frame at 448 px, small encoder (B1, time not measured)", "final", "hires", lambda g, l: None)]
    L += ["## From vanilla to the final method\n"] + head("method")
    for name, run, m, ms in rows:
        L.append(f"| {name} | " + " | ".join(cell(score(R[g][run], m)) + ("" if ms(g, l) is None else f" ({ms(g, l):.0f} ms)") for g, l in PAIRS) + " |")

    against = [("final minus vanilla", "eyesmix_b2", "proposed", "glance"),
               ("final minus the glance with the same heads (prediction: >= 2)", "eyesmix_b2", "final", "glance"),
               ("final minus the glance, both with memory", "eyesmix_b2_mem", "final", "glance_mem"),
               (f"final minus the plain glance{pred2}", "eyesmix_b2", "plain", "glance_plain"),
               (f"final with memory minus the plain glance{added}", "eyesmix_b2_mem", "plain", "glance_plain"),
               ("final minus the method as proposed", "eyesmix_b2", "proposed", "eyes_b2"),
               ("final minus the midpoint method", "eyesmix_b2", "midpoint", "eyesmix_b2"),
               ("final minus the large encoder on every frame", "eyesmix_b2", "large", "glance"),
               ("the same, both with memory", "eyesmix_b2_mem", "large", "glance_mem"),
               ("final minus every frame at 448 px", "eyesmix_b2", "final", "hires"),
               *([("final minus the final without the vote fix", "eyesmix_b2", "unfixed", "eyesmix_b2")] if args.fixed else [])]
    ok = lambda g, run, m: score(R[g][run], m) and score(R[g]["final"], "eyesmix_b2")
    for w, label in (("w_acc", "accuracy"), ("w_bal", "balanced accuracy")):
        L += [""] + head(f"difference, {label}")
        for name, mf, run, m in against:
            L.append(f"| {name} | " + " | ".join(fmt(diff(R[g]["final"], mf, R[g][run], m, w)) if ok(g, run, m) else "n/a" for g, _ in PAIRS) + " |")

    L += ["", "## How the two looks are chosen (final method: same heads, same fusion)\n"] + head("looks chosen by (no memory / with memory)")
    looks = [("glance only", "glance"), ("2 random looks", "random_b2"), ("2 looks by motion", "motion_b2"), ("2 looks by attention", "attention_b2"),
             ("2 looks by EIG", "eyesmix_b2"), ("EIG decides how many", "eyesmix_stop"), ("every crop", "all9"),
             ("best pair of looks (knows the label, a ceiling)", "best_pair")]
    for name, m in looks:
        def both(g):
            a, b = score(R[g]["final"], m), score(R[g]["final"], m + "_mem")
            return "n/a" if a is None else f"{a[0]:.1f} / {b[0]:.1f}" if b else f"{a[0]:.1f}"
        L.append(f"| {name} | " + " | ".join(both(g) for g, _ in PAIRS) + " |")
    L += [""] + head("difference, accuracy without memory")
    for name, a, b in (("EIG minus random (prediction: >= 1)", "eyesmix_b2", "random_b2"), ("EIG minus motion", "eyesmix_b2", "motion_b2"),
                       ("EIG minus attention", "eyesmix_b2", "attention_b2"), ("EIG minus every crop", "eyesmix_b2", "all9"),
                       ("best pair minus EIG (how far from the best)", "best_pair", "eyesmix_b2")):
        L.append(f"| {name} | " + " | ".join(fmt(diff(R[g]["final"], a, R[g]["final"], b)) if score(R[g]["final"], a) and score(R[g]["final"], b) else "n/a"
                                            for g, _ in PAIRS) + " |")

    L += ["", "## How often a look lands on the animal (clips with a box, a taken look holds at least half of it)\n"] + head("looks that find the animal")
    for name, m in (("2 random looks", "random_b2"), ("2 looks by motion", "motion_b2"), ("2 looks by attention", "attention_b2"), ("2 looks by EIG", "eyesmix_b2")):
        L.append(f"| {name} | " + " | ".join(f"{found(R[g]['final'], m, holds):.0f}%" if score(R[g]["final"], m) else "n/a" for g, _ in PAIRS) + " |")

    L += ["", "## The prediction of the protocol (without memory)\n"] + head("prediction")
    gain = {g: diff(R[g]["final"], "eyesmix_b2", R[g]["final"], "glance") if score(R[g]["final"], "glance") else None for g, _ in PAIRS}
    rnd = {g: diff(R[g]["final"], "eyesmix_b2", R[g]["final"], "random_b2") if score(R[g]["final"], "random_b2") else None for g, _ in PAIRS}
    met = {g: gain[g] is not None and gain[g][0] >= THRESH["gain"] and gain[g][1] > 0 and rnd[g][0] >= THRESH["beats_random"] for g, _ in PAIRS}
    L.append("| EIG beats the glance by >= 2 (interval above 0) and random by >= 1 | " + " | ".join("met" if met[g] else "not met" for g, _ in PAIRS) + " |")
    L += ["", f"Met for {sum(met.values())} of 4 families, 3 needed: the prediction {'holds' if sum(met.values()) >= 3 else 'fails'}."]
    plain = {g: diff(R[g]["final"], "eyesmix_b2", R[g]["plain"], "glance_plain") if score(R[g]["plain"], "glance_plain") and score(R[g]["final"], "eyesmix_b2") else None
             for g, _ in PAIRS}
    alt = {g: plain[g] is not None and plain[g][0] >= THRESH["gain"] and plain[g][1] > 0 and rnd[g] is not None and rnd[g][0] >= THRESH["beats_random"]
           for g, _ in PAIRS}
    L += ["", ("Not pre-registered" if ds == "cct" else "The second prediction of the protocol")
          + ": the same test with the plain glance in place of the glance of eq. (1).\n"] + head("prediction")
    L.append("| EIG beats the plain glance by >= 2 (interval above 0) and random by >= 1 | " + " | ".join("met" if alt[g] else "not met" for g, _ in PAIRS) + " |")
    L += ["", f"Met for {sum(alt.values())} of 4 families" + ("." if ds == "cct" else f", 3 needed: it {'holds' if sum(alt.values()) >= 3 else 'fails'}.")]

    text = "\n".join(L)
    print(text)
    out = paths.RESULTS / ds / (ds + ("_dev" if args.dev else "_fixed" if args.fixed and ds == "cct" else "") + ".md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")


if __name__ == "__main__":
    main()
