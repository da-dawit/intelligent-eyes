"""The plain glance on CCT-20 (ADR-019 in my log): a baseline added after the dev check, before any test number.

The glance head of the final method (same frames, same camera-balanced training rows, same seeds as run_eval.py with
the final flags), with its log probabilities averaged over the frames of a clip. No division by the training prior and
no temperature, so it is what most people would call a linear probe on the glance.

It also prints why the glance of eq. (1) can fall below it: the frame votes log q - log pi are added up, so a clip of
T frames divides by the prior about T times, and a flat head (large temperature) cannot outvote a tiny prior.

    python scripts/plain_glance.py --encoder dinov2 --look-encoder dinov2l [--dev]

Writes results/cct/plain_glance-<encoder>[-dev]/seed<s>/clips.csv.gz (method glance_plain), in the format of run_eval.
"""
import argparse

import numpy as np
import pandas as pd

from eyes import paths
from eyes.cache import load_features
from eyes.classifier import fit_temperature, train_probe
from run_eval import heldout_cameras


def clip_acc(df, logp):
    """Accuracy over clips when each clip takes the argmax of the summed rows of logp (one row per frame)."""
    s = pd.DataFrame(logp).groupby(df["clip_id"].values).sum()
    lab = df.groupby("clip_id")["label"].first().loc[s.index]
    return float(np.mean(s.values.argmax(1) == lab.values)), s, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--look-encoder", required=True, help="only to drop the same unreadable frames as the final run")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dev", action="store_true", help="the scalar location, half fits and half is scored")
    ap.add_argument("--held", choices=["valid", "train"], default="valid",
                    help="train: the scalars on 10%% of the training locations, as run_eval without --held valid. "
                         "With --dev another 10%% is scored instead of the test set")
    ap.add_argument("--dataset", default="cct", help="cct (docs/cct_protocol.md) or wellington (docs/wellington_protocol.md)")
    args = ap.parse_args()

    ds = args.dataset
    frames = pd.read_csv(paths.processed(ds) / "frames.csv")
    feats = load_features(paths.features(ds, args.encoder), len(frames), keys=("g", "ok"))
    ok = feats["ok"].astype(bool) & load_features(paths.features(ds, args.look_encoder), len(frames), keys=("ok",))["ok"].astype(bool)
    hr = paths.features(ds, args.encoder + "_hr")
    if hr.exists() and any(hr.glob("chunk_*.npz")):
        ok &= load_features(hr, len(frames), keys=("ok",))["ok"].astype(bool)
    frames["ok"] = ok

    for seed in args.seeds:
        rng = np.random.default_rng(seed)                 # the same draws as run_eval.run_seed
        f = frames[frames.groupby("clip_id")["ok"].transform("all")].reset_index(drop=True)
        train = f[f["split"] == "train"]
        held_cams = heldout_cameras(train, 0.10, rng)
        if args.held == "train":
            train = rest = train[~train["camera"].isin(held_cams)]
            if args.dev:
                dev_cams = heldout_cameras(rest, 0.10 / 0.90, rng)
                train = rest[~rest["camera"].isin(dev_cams)]
        classes = np.sort(train["y_clip"].unique())
        K = len(classes)
        f = f.assign(label=f["y_clip"].map({y: i for i, y in enumerate(classes)}).fillna(-1).astype(int))
        fit_df = f.loc[train.index]
        val = f[(f["split"] == "valid") & (f["label"] >= 0)]
        held_df, test_df = val, f[(f["split"] == "test") & (f["label"] >= 0)]
        if args.held == "train":
            held_df = f[f["camera"].isin(held_cams) & (f["split"] == "train") & (f["label"] >= 0)]
            if args.dev:
                test_df = f[f["camera"].isin(dev_cams) & (f["split"] == "train") & (f["label"] >= 0)]
        elif args.dev:
            half = rng.permutation(val["clip_id"].unique())
            first = set(half[: len(half) // 2])
            held_df, test_df = val[val["clip_id"].isin(first)], val[~val["clip_id"].isin(first)]

        cam_n = fit_df["camera"].map(fit_df["camera"].value_counts()).values.astype(float)
        row_w = cam_n ** -1.0                             # --balance 1
        counts = np.bincount(fit_df["label"], weights=row_w, minlength=K)
        log_prior = np.log(counts / counts.sum())
        probe = train_probe(feats["g"][fit_df["row"].values].astype(np.float32), fit_df["label"].values, K, seed=seed,
                            weights=row_w)

        X = feats["g"][test_df["row"].values]
        lq = probe.log_probs(X)                           # temperature 1
        plain, s, lab = clip_acc(test_df, lq / test_df["clip_id"].map(test_df["clip_id"].value_counts()).values[:, None])
        T = fit_temperature(probe.logits(feats["g"][held_df["row"].values]), held_df["label"].values)
        probe.temperature = T
        lqT = probe.log_probs(X)
        n_frames = test_df["clip_id"].map(test_df["clip_id"].value_counts()).values[:, None]
        votes = lqT - log_prior + log_prior / n_frames    # summed over a clip: log pi + sum_j (log q_j - log pi)
        eq1, _, _ = clip_acc(test_df, votes)
        frame = float(np.mean(lq.argmax(1) == test_df["label"].values))
        print(f"{args.encoder} seed {seed}: K={K}, {len(lab)} clips, frame acc {frame:.3f}, plain glance {plain:.3f}, "
              f"eq. (1) with every frame weight 1 at T={T:.2f}: {eq1:.3f}", flush=True)

        meta = test_df.groupby("clip_id").agg(camera=("camera", "first"), T=("clip_id", "size")).loc[s.index]
        pred = s.values.argmax(1)
        p = np.exp(s.values - s.values.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        out = pd.DataFrame(dict(method="glance_plain", draw=0, clip_id=s.index, camera=meta["camera"].values, T=meta["T"].values,
                                label=lab.values, pred=pred, correct=pred == lab.values, conf=p.max(1),
                                p_true=p[np.arange(len(p)), lab.values], passes=meta["T"].values, looks="", stopped=False))
        d = paths.RESULTS / ds / (f"plain_glance-{args.encoder}" + ("-train" if args.held == "train" and ds == "cct" else "") + ("-dev" if args.dev else "")) / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        out.to_csv(d / "clips.csv.gz", index=False)


if __name__ == "__main__":
    main()
