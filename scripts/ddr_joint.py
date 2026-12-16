"""Can one head on all crops together predict the DDR grade, though no single crop's vote can? (validation photos only)

    EYES_DATA=../data/ddr2_local EYES_RESULTS=results/final python scripts/ddr_joint.py

Linear heads (train_probe, as everywhere) fitted on the training photos, accuracy on the validation photos. The test
photos are never read. The crops are the variant of the second attempt: large encoder, cut from the original photo,
448 px.
  A  glance           the glance feature g
  B  glance + mean    g and the mean of the 9 crop features
  C  glance + crops   g and the 9 crop features side by side, so the head knows where each crop is
  D  whole at 448     the whole photo in one pass at 448 px by the small encoder, for reference
The joint head is B or C, whichever is more accurate on 20% of the training photos held out (seed 0).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from eyes import paths
from eyes.cache import load_features
from eyes.classifier import train_probe

FAMILIES = [("dinov2", "dinov2l", "DINOv2"), ("dinov3", "dinov3l", "DINOv3"), ("clip", "clipl", "CLIP"), ("siglip2", "siglip2so", "SigLIP 2")]
SEEDS = (0, 1, 2)
K = 5


def fit_predict(X, y, fit, test, seed):
    return train_probe(X[fit].astype(np.float32), y[fit], K, seed=seed).logits(X[test]).argmax(1)


def interval(x, n_boot=2000):
    b = np.random.default_rng(0).integers(len(x), size=(n_boot, len(x)))
    return 100 * x.mean(), *np.percentile(100 * x[b].mean(1), [2.5, 97.5])


def main():
    frames = pd.read_csv(paths.processed("ddr2") / "frames.csv")
    N, y = len(frames), frames["y_clip"].values
    train, valid = np.flatnonzero(frames["split"] == "train"), np.flatnonzero(frames["split"] == "valid")
    rng = np.random.default_rng(0)
    held = rng.permutation(train)[: len(train) // 5]
    inner = np.setdiff1d(train, held)
    lines = ["# DDR: one head on the glance and the crops together (validation photos)\n",
             "Set up before any number. Heads fitted on the 6,260 training photos, accuracy (%) and quadratic kappa on "
             "the 2,503 validation photos, mean of 3 seeds. The test photos are not read. Crops: large encoder, 448 px, cut "
             "from the original photo. Intervals: 95% over validation photos.\n",
             "| | A glance | B glance + mean of crops | C glance + 9 crops | joint (chosen on training photos) | joint - glance, points | D whole photo at 448 |",
             "|---|---|---|---|---|---|---|"]
    passed = 0
    for small, large, name in FAMILIES:
        g = load_features(paths.features("ddr2", small), N, keys=("g", "ok"))["g"].astype(np.float32)
        crops = load_features(paths.features("ddr2", large + "_z448"), N, keys=("crops", "ok"))["crops"].astype(np.float32)
        whole = load_features(paths.features("ddr2", small + "_hr"), N, keys=("g", "ok"))["g"].astype(np.float32)
        sets = {"A": g, "B": np.concatenate([g, crops.mean(1)], 1), "C": np.concatenate([g, crops.reshape(N, -1)], 1), "D": whole}
        held_acc = {s: np.mean(fit_predict(sets[s], y, inner, held, 0) == y[held]) for s in ("B", "C")}
        joint = max(held_acc, key=held_acc.get)
        right, kappa = {}, {}
        for s, X in sets.items():
            preds = np.stack([fit_predict(X, y, train, valid, seed) for seed in SEEDS])
            right[s] = (preds == y[valid]).mean(0)                                  # per photo, mean over seeds
            kappa[s] = np.mean([cohen_kappa_score(y[valid], p, weights="quadratic") for p in preds])
        d = interval(right[joint] - right["A"])
        passed += d[0] >= 1 and d[1] > 0
        cell = lambda s: f"{100 * right[s].mean():.1f} (kappa {kappa[s]:.3f})"
        lines.append(f"| {name} | {cell('A')} | {cell('B')} | {cell('C')} | {joint} | {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] | {cell('D')} |")
        print(lines[-1], flush=True)
    lines += ["", f"Rule set before any number: the joint head beats the glance by at least 1 point with the interval above 0 for {passed} of 4 "
                  f"families (3 needed). The explanation is {'supported' if passed >= 3 else 'not supported'}."]
    text = "\n".join(lines)
    print(text)
    (paths.RESULTS / "ddr2" / "joint.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
