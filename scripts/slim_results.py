"""Small copies of the per-clip outputs, so that the quick-run works from the repo alone.

    python scripts/slim_results.py            the iWildCam runs
    python scripts/slim_results.py speed      the speed-limit test runs (every draw kept, with the looks)
    python scripts/slim_results.py cct        the CCT-20 test runs (every draw kept, with the looks)
    python scripts/slim_results.py wellington the Wellington test runs, alike

The full outputs (results/**/clips.csv.gz, 226 MB for the final runs) stay out of git. For every final iWildCam
run and the midpoint runs the main table compares with, this writes clips_slim.csv.gz next to them. It keeps the
methods of the main table and figure and the columns they use. The random looks are averaged over their draws for
each clip, which leaves every accuracy of the table as it is (each clip has the same number of draws).
"""

import sys

import pandas as pd

from eyes import paths

RES = paths.REPO / "results"
FINAL = RES / "final" / "iwildcam"
CHECK = RES / "final" / "iwildcam_check"                       # docs/iwildcam_fix_protocol.md, run 2
MIDPOINT = [RES / "iwildcam" / (g + flags) for g in ("dinov2", "dinov3", "clip", "siglip2") for flags in ("", "-boxes-preview-gated-tau")]
FINAL_TAG = "-boxes-preview-gated-mem-bal1-cal"                   # the final method, the other final runs are ablations
MAIN = ["glance", "random_b2", "motion_b2", "attention_b2", "eyesmix_b2", "eyesmix_stop", "all9", "eyes_b2"]
OTHER = ["glance", "eyesmix_b2", "eyes_b2", "all9"]                 # what an ablation or a midpoint run is compared on
COLS = ["method", "clip_id", "camera", "T", "label", "pred", "correct", "conf", "passes"]


def slim(df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    df = df[df.method.isin(methods + [m + "_mem" for m in methods])][COLS].copy()
    df["correct"] = df.correct.astype(float)
    df.loc[~df.method.str.startswith("eyesmix_b2"), "conf"] = float("nan")   # only the ECE of the final method uses it
    first = {c: "first" for c in COLS if c not in ("method", "clip_id", "correct", "passes", "conf")}
    out = df.groupby(["method", "clip_id"], sort=False).agg(correct=("correct", "mean"), passes=("passes", "mean"), conf=("conf", "mean"),
                                                            **{c: (c, f) for c, f in first.items()}).reset_index()
    return out[COLS]


SPEED = RES / "final" / "speed"
SPEED_METHODS = ["glance", "eyes_b2", "eyesmix_b2", "eyesmix_stop", "random_b2", "attention_b2", "all9", "best_pair", "hires"]
SPEED_COLS = ["method", "draw", "clip_id", "camera", "label", "correct", "passes", "looks"]


CCT_METHODS = [m + x for m in ("glance", "random_b2", "motion_b2", "attention_b2", "eyesmix_b2", "eyesmix_stop", "all9") for x in ("", "_mem")]
CCT_METHODS += ["eyes_b2", "best_pair", "hires", "glance_plain"]


def speed(root=SPEED, methods=SPEED_METHODS, cols=SPEED_COLS):
    """The methods and columns scripts/summarize_speed.py (or summarize_cct.py) reads. Draws are kept, because it counts where each look lands."""
    total = 0
    for f in sorted(root.glob("*/seed*/clips.csv.gz")):
        if f.parent.parent.name.endswith("-dev"):
            continue
        dst = f.with_name("clips_slim.csv.gz")
        df = pd.read_csv(f)
        df[df.method.isin(methods)][cols].to_csv(dst, index=False, compression={"method": "gzip", "mtime": 0})
        total += dst.stat().st_size
    print(f"{root.name}: total {total / 1e6:.1f} MB")


CCT_LOOKS = ["random_b2", "motion_b2", "attention_b2", "eyesmix_b2"]        # where summarize_cct.py counts the looks


def cct(root=RES / "final" / "cct"):
    """Like speed(), but each run keeps only what scripts/summarize_cct.py reads from it, and the looks only where it counts them."""
    total, cols = 0, SPEED_COLS[:4] + ["T"] + SPEED_COLS[4:]
    for f in sorted(root.glob("*/seed*/clips.csv.gz")):
        run = f.parent.parent.name.replace("-vpt", "").removesuffix("-val")  # the vote fix and the CCT scalar split alike
        if run.endswith("-dev"):
            continue
        if run.startswith("plain_glance-"):
            methods = ["glance_plain"]
        elif "_" in run.split("-")[0]:                                     # final: small glance, large looks
            methods = CCT_METHODS
        elif run.endswith("-mem-bal1-cal"):                            # the large encoder on every frame
            methods = ["glance", "glance_mem"]
        elif run.endswith("-tau"):                                     # midpoint
            methods = ["eyesmix_b2"]
        else:                                                              # as proposed (and vanilla)
            methods = ["glance", "eyes_b2"]
        df = pd.read_csv(f, low_memory=False)
        df = df[df.method.isin(methods)][cols].copy()
        df["looks"] = df["looks"].astype(object).where(df.method.isin(CCT_LOOKS), "")
        dst = f.with_name("clips_slim.csv.gz")
        df.to_csv(dst, index=False, compression={"method": "gzip", "mtime": 0})
        total += dst.stat().st_size
    print(f"{root.name}: total {total / 1e6:.1f} MB")


def main():
    if sys.argv[1:] == ["speed"]:
        return speed()
    if sys.argv[1:] == ["cct"]:
        return cct()
    if sys.argv[1:] == ["wellington"]:
        return cct(RES / "final" / "wellington")
    runs = sorted(d for d in FINAL.iterdir() if d.is_dir()) + MIDPOINT
    runs += sorted(d for d in CHECK.iterdir() if d.is_dir()) if CHECK.exists() else []
    total = 0
    for run in runs:
        for f in sorted(run.glob("seed*/clips.csv.gz")):
            dst = f.with_name("clips_slim.csv.gz")
            main_run = (run.parent in (FINAL, CHECK) and run.name.removesuffix("-vpt").endswith(FINAL_TAG)
                        and "_" in run.name.split("-")[0])                  # with the vote fix, and the check runs, alike
            slim(pd.read_csv(f), MAIN if main_run else OTHER).to_csv(dst, index=False, compression={"method": "gzip", "mtime": 0})
            total += dst.stat().st_size
            print(dst.relative_to(paths.REPO), f"{dst.stat().st_size / 1e6:.2f} MB")
    print(f"total {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
