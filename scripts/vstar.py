"""V* Bench, zero-shot (docs/vstar_protocol.md).

    python scripts/vstar.py encode --family clip       the views and texts of every question, by both encoders of a family
    python scripts/vstar.py encode --family siglip2
    python scripts/vstar.py step1                      glance, the crop with the target, every crop: results/final/vstar/step1.md
    python scripts/vstar.py step2                      the zero-shot eyes against the baselines: step2.md
    python scripts/vstar.py diagnose                   why step 2 gives nothing, with parts replaced by the truth: diagnosis.md

The photo is squashed to a square, as for the DDR looks. The glance is the whole photo at 224 px (the base encoder),
a look is one of the 9 half-side windows at 224 px (the large encoder of the same family). The vote of a view for
option y is the zero-shot log probability over the options, minus the log of the uniform prior.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from eyes import paths
from eyes.controller import Clip, Model, run
from eyes.correlation import shrink
from eyes.encoders import ENCODERS, pick_device
from eyes.geometry import OFFSETS, VIEW, boxes, overlap_correlation

FAMILIES = {"clip": ("clip", "clipl"), "siglip2": ("siglip2", "siglip2so")}
NAMES = {"clip": "CLIP (B/16 glances, L/14 looks)", "siglip2": "SigLIP 2 (B/16 glances, So400m looks)"}
TASKS = {"direct_attributes": "direct attributes", "relative_position": "relative position"}
SIDE = 1792
LAMBDAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
ROOT = paths.DATA / "raw" / "vstar"
FEATS = paths.DATA / "features" / "vstar"
OUT = paths.RESULTS / "vstar"


def questions(root=ROOT) -> list[dict]:
    """Every question of the benchmark. The annotation lists the correct option first, so the options are shuffled
    once (seed 0) and `label` is where the correct one went."""
    rng = np.random.default_rng(0)
    out = []
    for task in TASKS:
        for f in sorted((root / task).glob("*.json")):
            a = json.loads(f.read_text())
            perm = rng.permutation(len(a["options"]))
            image = next(p for p in f.parent.glob(f.stem + ".*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
            out.append(dict(id=f"{task}/{f.stem}", task=task, image=image, question=a["question"], targets=a["target_object"],
                            bbox=a["bbox"], options=[a["options"][i] for i in perm], label=int(np.flatnonzero(perm == 0)[0])))
    return out


class ZeroShot:
    """A CLIP or SigLIP 2 checkpoint with both towers, frozen. Image and text embeddings in the joint space."""

    def __init__(self, name, device):
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
        spec = ENCODERS[name]
        self.name, self.device, self.clip = name, device, name.startswith("clip")
        self.model = AutoModel.from_pretrained(spec.hf_name, dtype=torch.float32).to(device).eval()
        self.tok = AutoTokenizer.from_pretrained(spec.hf_name)
        ids = [self.tok(s)["input_ids"] for s in ("a photo of a dog.", "a photo of a red car.")]
        if ids[0] == ids[1] or len(set(ids[0])) < 4:             # a checkpoint without its vocabulary maps every word to one id
            raise SystemExit(f"the tokenizer of {spec.hf_name} has no vocabulary, download its tokenizer files")
        proc = AutoImageProcessor.from_pretrained(spec.hf_name)
        self.mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)
        self.scale = float(self.model.logit_scale.exp())

    @torch.no_grad()
    def image(self, x):
        """x (B, 3, 224, 224) in [0, 1]. Returns unit embeddings (B, D) and the final patch tokens (B, n, n, Dv)."""
        v = self.model.vision_model(pixel_values=(x - self.mean) / self.std)
        n = VIEW // ENCODERS[self.name].patch
        tokens = v.last_hidden_state[:, -n * n:]
        if self.clip:
            tokens = self.model.vision_model.post_layernorm(tokens)       # as eyes/encoders.py does
            emb = self.model.visual_projection(v.pooler_output)
        else:
            emb = v.pooler_output                                        # SigLIP 2 pools with its attention head
        return F.normalize(emb, dim=-1).cpu().numpy(), tokens.reshape(len(x), n, n, -1).half().cpu().numpy()

    @torch.no_grad()
    def text(self, texts):
        kw = dict(padding=True) if self.clip else dict(padding="max_length", max_length=64)
        t = self.tok(texts, return_tensors="pt", truncation=True, **kw).to(self.device)
        out = self.model.get_text_features(**t)
        emb = out if torch.is_tensor(out) else out.pooler_output                  # Transformers 5 returns the projected embedding there
        return F.normalize(emb, dim=-1).cpu().numpy()

    @torch.no_grad()
    def cls_attention(self, x):
        """(B, n, n) last-layer attention of the CLS token, mean over heads (CLIP only, the attention baseline)."""
        from transformers import AutoModel
        if not hasattr(self, "_eager"):
            m = AutoModel.from_pretrained(ENCODERS[self.name].hf_name, dtype=torch.float32, attn_implementation="eager")
            self._eager = m.vision_model.to(self.device).eval()
        att = self._eager(pixel_values=(x - self.mean) / self.std, output_attentions=True).attentions[-1]
        n = VIEW // ENCODERS[self.name].patch
        return att[:, :, 0, -n * n:].mean(1).reshape(len(x), n, n).cpu().numpy()


def views(path):
    """The glance (1, 3, 224, 224) and the 9 looks (9, 3, 224, 224) of a photo, in [0, 1], and its size (W, H)."""
    with Image.open(path) as im:
        size = im.size
        a = np.asarray(im.convert("RGB").resize((SIDE, SIDE), Image.BICUBIC))
    x = torch.from_numpy(a.copy()).permute(2, 0, 1)[None].float() / 255.0
    fit = lambda v: F.interpolate(v, size=(VIEW, VIEW), mode="bilinear", antialias=True, align_corners=False)
    h = SIDE // 2
    looks = torch.cat([fit(x[:, :, int(y0 * SIDE):int(y0 * SIDE) + h, int(x0 * SIDE):int(x0 * SIDE) + h]) for y0 in OFFSETS for x0 in OFFSETS])
    return fit(x), looks, size


def encode(family):
    dev = pick_device()
    small, large = (ZeroShot(n, dev) for n in FAMILIES[family])
    qs, out = questions(), {}
    for i, q in enumerate(qs):
        g, looks, size = views(q["image"])
        g_emb, g_tokens = small.image(g.to(dev))
        l_emb, _ = large.image(looks.to(dev))
        prompts = [f"a photo of a {t}." for t in q["targets"]]
        out[q["id"]] = dict(size=size, g=g_emb[0], g_tokens=g_tokens[0], looks=l_emb,
                            opt_small=small.text(q["options"]), opt_large=large.text(q["options"]),
                            target_small=small.text(prompts), target_large=large.text(prompts),
                            attn=small.cls_attention(g.to(dev))[0] if small.clip else None)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1} of {len(qs)}", flush=True)
    FEATS.mkdir(parents=True, exist_ok=True)
    meta = dict(scale_small=small.scale, scale_large=large.scale, questions=[{k: v for k, v in q.items() if k != "image"} for q in qs])
    with open(FEATS / f"{family}.pkl", "wb") as fh:
        pickle.dump(dict(meta=meta, feats=out), fh)
    print(f"wrote {FEATS / f'{family}.pkl'}")


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def votes(f, meta):
    """(1, 10, K) votes of the glance and the 9 looks, log q - log(1/K)."""
    lg = log_softmax(meta["scale_small"] * f["g"] @ f["opt_small"].T)
    ll = log_softmax(meta["scale_large"] * f["looks"] @ f["opt_large"].T)
    K = lg.shape[-1]
    return (np.concatenate([lg[None], ll]) + np.log(K))[None]


def target_window(q, size):
    """Index 1..9 of the window that holds the centre of the first target box (the most central such window)."""
    x, y, w, h = q["bbox"][0]
    c = np.array([(x + w / 2) / size[0], (y + h / 2) / size[1]])
    b = boxes()[1:]
    inside = (b[:, 0] <= c[0]) & (c[0] <= b[:, 2]) & (b[:, 1] <= c[1]) & (c[1] <= b[:, 3])
    d = np.where(inside, np.linalg.norm((b[:, :2] + b[:, 2:]) / 2 - c, axis=1), np.inf)
    return int(np.argmin(d)) + 1


def every_crop(v, label, lam):
    K = v.shape[-1]
    o = run(Clip(votes=v, mu=np.zeros_like(v), label=label), Model(shrink(overlap_correlation(), lam), 0.0, np.full(K, -np.log(K)), 1.0), "all")
    return o.pred, float(np.log(o.p[label] + 1e-12))


def halves(ids):
    """Two random halves of the questions (seed 0). Each half is answered with scalars fitted on the other."""
    perm = np.random.default_rng(0).permutation(len(ids))
    first = set(np.asarray(ids)[perm[: len(ids) // 2]])
    return [i in first for i in ids]


def interval(x, n_boot=2000):
    x = np.asarray(x, float)
    b = np.random.default_rng(0).integers(len(x), size=(n_boot, len(x)))
    return 100 * x.mean(), *np.percentile(100 * x[b].mean(1), [2.5, 97.5])


def step1():
    lines = ["# V* Bench, step 1 of docs/vstar_protocol.md\n",
             "Accuracy (%) with 95% intervals over questions. The target crop knows where the answer is, so it is an upper reference.\n"]
    gains = {}
    for family in FAMILIES:
        d = pickle.load(open(FEATS / f"{family}.pkl", "rb"))
        meta, feats = d["meta"], d["feats"]
        qs = meta["questions"]
        ids = [q["id"] for q in qs]
        first = halves(ids)
        V = {q["id"]: votes(feats[q["id"]], meta) for q in qs}
        lam = {}
        for h in (True, False):                                       # lambda for each half, from the other half
            other = [q for q, f in zip(qs, first) if f != h]
            nll = {l: -np.mean([every_crop(V[q["id"]], q["label"], l)[1] for q in other]) for l in LAMBDAS}
            lam[h] = min(nll, key=nll.get)
        lines += [f"## {NAMES[family]}\n", f"Shrinkage of the overlap table, chosen on the other half: {lam[True]} and {lam[False]}.\n",
                  "| | questions | glance only | target crop | every crop | target crop - glance | every crop - glance |", "|---|---|---|---|---|---|---|"]
        for task, tname in TASKS.items():
            rows = [(q, f) for q, f in zip(qs, first) if q["task"] == task]
            g = [V[q["id"]][0, 0].argmax() == q["label"] for q, _ in rows]
            t = [V[q["id"]][0, target_window(q, feats[q["id"]]["size"])].argmax() == q["label"] for q, _ in rows]
            e = [every_crop(V[q["id"]], q["label"], lam[f])[0] == q["label"] for q, f in rows]
            fmt = lambda z: f"{z[0]:.1f} [{z[1]:.1f}, {z[2]:.1f}]"
            dt, de = interval(np.subtract(t, g, dtype=float)), interval(np.subtract(e, g, dtype=float))
            lines.append(f"| {tname} | {len(rows)} | {fmt(interval(g))} | {fmt(interval(t))} | {fmt(interval(e))} | {dt[0]:+.1f} [{dt[1]:+.1f}, {dt[2]:+.1f}] | {de[0]:+.1f} [{de[1]:+.1f}, {de[2]:+.1f}] |")
            if task == "direct_attributes":
                gains[family] = dt[0]
        lines.append("")
    sizes = []
    d = pickle.load(open(FEATS / "clip.pkl", "rb"))
    for q in d["meta"]["questions"]:
        W, H = d["feats"][q["id"]]["size"]
        x, y, w, h = q["bbox"][0]
        sizes.append((q["task"], max(w * VIEW / W, h * VIEW / H)))
    lines += ["## Size of the first target (longest side of its box, pixels)\n", "| | photo side (median) | in the glance: median [quartiles] | in a look (2x) |", "|---|---|---|---|"]
    for task, tname in TASKS.items():
        s = np.array([z for t_, z in sizes if t_ == task])
        side = np.median([max(d["feats"][q["id"]]["size"]) for q in d["meta"]["questions"] if q["task"] == task])
        q1, md, q3 = np.percentile(s, [25, 50, 75])
        lines.append(f"| {tname} | {side:.0f} | {md:.1f} [{q1:.1f}, {q3:.1f}] | {2 * md:.1f} [{2 * q1:.1f}, {2 * q3:.1f}] |")
    ok = [f for f, gain in gains.items() if gain >= 3]
    lines += ["", f"Rule of the protocol: the target crop beats the glance by at least 3 points on the direct attributes for "
                  f"{len(ok)} of 2 families ({', '.join(f'{f} {g:+.1f}' for f, g in gains.items())}). "
                  + ("Step 2 is run." if ok else "Step 2 is not run.")]
    text = "\n".join(lines)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step1.md").write_text(text + "\n")


def window_tokens(n):
    """(9, n, n) bool: the glance's patch tokens whose centres lie inside each window."""
    c = (np.arange(n) + 0.5) / n
    return np.stack([np.outer((c >= y0) & (c <= y0 + 0.5), (c >= x0) & (c <= x0 + 0.5)) for y0 in OFFSETS for x0 in OFFSETS])


@torch.no_grad()
def previews(family, feats, dev):
    """(9, D) unit preview embeddings of every question's windows, made from the glance's own tokens (no extra pass).
    CLIP: mean of the tokens inside the window, then its projection. SigLIP 2: its attention-pooling head on them."""
    z = ZeroShot(FAMILIES[family][0], dev)
    n = next(iter(feats.values()))["g_tokens"].shape[0]
    masks = torch.from_numpy(window_tokens(n)).to(dev)
    out = {}
    for qid, f in feats.items():
        tok = torch.from_numpy(f["g_tokens"].astype(np.float32)).to(dev)
        e = [z.model.visual_projection(tok[m].mean(0, keepdim=True)) if z.clip else z.model.vision_model.head(tok[m][None]) for m in masks]
        out[qid] = F.normalize(torch.cat(e), dim=-1).cpu().numpy()
    return out


def holds_target(q, size):
    """(9,) bool: the window holds the centre of one of the question's target boxes (only for fitting, on the other half)."""
    b = boxes()[1:]
    out = np.zeros(9, bool)
    for x, y, w, h in q["bbox"]:
        c = ((x + w / 2) / size[0], (y + h / 2) / size[1])
        out |= (b[:, 0] <= c[0]) & (c[0] <= b[:, 2]) & (b[:, 1] <= c[1]) & (c[1] <= b[:, 3])
    return out


def logistic(x, y):
    """P(y = 1 | x) = sigmoid(a x + b), fitted by maximum likelihood. Returns a function."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e4).fit(np.asarray(x).reshape(-1, 1), np.asarray(y).astype(int))
    return lambda z: m.predict_proba(np.asarray(z).reshape(-1, 1))[:, 1]


def centred(v):
    return v - v.mean(-1, keepdims=True)


def answer(family, dev, oracle=None):
    """Fit the zero-shot eyes on each half and answer the other half with every method.

    oracle (only for the diagnosis): "gate" lets a look in exactly when its window holds the target, "where" gives
    P(target in window) from the boxes (0.95 or 0.05) instead of the preview, "both" does both. They use what a
    method may not know.
    """
    import zlib
    d = pickle.load(open(FEATS / f"{family}.pkl", "rb"))
    meta, feats = d["meta"], d["feats"]
    qs = meta["questions"]
    first = halves([q["id"] for q in qs])
    P = previews(family, feats, dev)
    info = {}
    for q in qs:
        f, K = feats[q["id"]], len(q["options"])
        info[q["id"]] = dict(
            v=votes(f, meta), holds=holds_target(q, f["size"]),
            s_prev=(P[q["id"]] @ f["target_small"].T).max(1),                       # preview vs "a photo of a <target>"
            s_look=(f["looks"] @ f["target_large"].T).max(1),                        # the look itself, once taken
            v_prev=log_softmax(meta["scale_small"] * P[q["id"]] @ f["opt_small"].T) + np.log(K),
            attn=None if f["attn"] is None else np.array([f["attn"][m].sum() for m in window_tokens(f["attn"].shape[0])]))
    res = {m: {} for m in ("glance", "random", "attention", "eig", "every", "target")}
    looks, gates, fitted = {}, {}, []
    for h in (True, False):
        other = [info[q["id"]] for q, f in zip(qs, first) if f != h]
        p_obj = logistic(np.concatenate([o["s_prev"] for o in other]), np.concatenate([o["holds"] for o in other]))
        p_gate = logistic(np.concatenate([o["s_look"] for o in other]), np.concatenate([o["holds"] for o in other]))
        pairs = [(centred(o["v"][0, 1:][o["holds"]]), centred(o["v_prev"][o["holds"]])) for o in other]   # real votes of looks
        beta = float(sum((a * b).sum() for a, b in pairs) / sum((b * b).sum() for a, b in pairs))       # at a target, and previews
        sigma2 = float(np.mean(np.concatenate([((a - beta * b) ** 2).sum(-1) / (a.shape[-1] - 1) for a, b in pairs])))

        def make(o, label, lam):
            pa = np.where(o["holds"], 0.95, 0.05) if oracle in ("where", "both") else p_obj(o["s_prev"])
            gate = o["holds"] if oracle in ("gate", "both") else p_gate(o["s_look"]) >= 0.5
            mu_a = beta * o["v_prev"]
            mu = np.concatenate([np.zeros((1, mu_a.shape[-1])), pa[:, None] * mu_a])
            scores_ = {} if o["attn"] is None else {"attention": o["attn"][None]}
            clip = Clip(votes=o["v"], mu=mu[None], label=label, look_scores=scores_, p_animal=pa[None], mu_animal=mu_a[None], gate=gate[None])
            K = o["v"].shape[-1]
            return clip, Model(shrink(overlap_correlation(), lam), 0.0, np.full(K, -np.log(K)), sigma2)

        other_q = [q for q, f in zip(qs, first) if f != h]
        nll = {}
        for lam in LAMBDAS:                                           # lambda by the NLL of every crop, gated, on the other half
            nll[lam] = -np.mean([np.log(run(*make(info[q["id"]], q["label"], lam), "all").p[q["label"]] + 1e-12) for q in other_q])
        lam = min(nll, key=nll.get)
        fitted.append(f"beta {beta:.2f}, sigma2 {sigma2:.2f}, lambda {lam}")
        for q, f in zip(qs, first):
            if f != h:
                continue
            o, y = info[q["id"]], q["label"]
            clip, model = make(o, y, lam)
            res["glance"][q["id"]] = run(clip, model, "eig", budget=0).pred == y
            e = run(clip, model, "eig_mix", budget=2)
            res["eig"][q["id"]], looks[q["id"]], gates[q["id"]] = e.pred == y, [k for _, k in e.looks], clip.gate[0]
            res["every"][q["id"]] = run(clip, model, "all").pred == y
            res["random"][q["id"]] = np.mean([run(clip, model, "random", budget=2, rng=np.random.default_rng([0, r, zlib.crc32(q["id"].encode())])).pred == y
                                              for r in range(10)])
            if o["attn"] is not None:
                res["attention"][q["id"]] = run(clip, model, "score:attention", budget=2).pred == y
            res["target"][q["id"]] = o["v"][0, target_window(q, feats[q["id"]]["size"])].argmax() == y
    return dict(qs=qs, info=info, res=res, looks=looks, gates=gates, fitted=fitted)


def step2():
    """The zero-shot eyes against the baselines, every scalar fitted on the other half of the questions."""
    dev = pick_device()
    lines = ["# V* Bench, step 2 of docs/vstar_protocol.md: the zero-shot eyes\n",
             "Accuracy (%) with 95% intervals over questions. Two looks unless said otherwise. Each half of the questions "
             "is answered with scalars fitted on the other half. The target crop knows where the answer is.\n"]
    for family in FAMILIES:
        A = answer(family, dev)
        qs, res, fitted = A["qs"], A["res"], A["fitted"]
        fmt = lambda z: f"{z[0]:.1f} [{z[1]:.1f}, {z[2]:.1f}]"
        names = [("glance", "glance only"), ("random", "2 random looks"), ("attention", "2 looks by attention"), ("eig", "2 looks by EIG"),
                 ("every", "every crop"), ("target", "the target crop (knows where)")]
        lines += [f"## {NAMES[family]}\n", "Fitted on the other half: " + "; ".join(fitted) + ".\n",
                  "| | " + " | ".join(TASKS.values()) + " |", "|---|---|---|"]
        for m, name in names:
            cells = []
            for task in TASKS:
                x = [res[m][q["id"]] for q in qs if q["task"] == task and q["id"] in res[m]]
                cells.append(fmt(interval(x)) if x else "")
            if any(cells):
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
        for m, name in (("eig", "EIG - glance"), ("eig", "EIG - random"), ("eig", "EIG - attention")):
            base = {"EIG - glance": "glance", "EIG - random": "random", "EIG - attention": "attention"}[name]
            cells = []
            for task in TASKS:
                ids = [q["id"] for q in qs if q["task"] == task and q["id"] in res[base]]
                if ids:
                    z = interval(np.subtract([res["eig"][i] for i in ids], [res[base][i] for i in ids], dtype=float))
                    cells.append(f"{z[0]:+.1f} [{z[1]:+.1f}, {z[2]:+.1f}]")
                else:
                    cells.append("")
            if any(cells):
                lines.append(f"| **{name}**, points | " + " | ".join(cells) + " |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step2.md").write_text(text + "\n")


def auc(score, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.asarray(y).astype(int), score))


def diagnose():
    """Why the zero-shot eyes of step 2 do not help. Step 2 is not changed. Its parts are measured, and three runs
    replace a part by the truth from the boxes of the questions being answered, so they are diagnoses, not methods."""
    dev = pick_device()
    lines = ["# V* Bench, diagnosis of step 2\n",
             "Direct-attribute questions (115). Step 2 is not changed. A window holds the target when it contains the centre "
             "of a target box. The oracle runs give one part of the eyes the truth from the boxes of the questions being "
             "answered, so they only show which part fails. Every other scalar is still fitted on the other half.\n"]
    fmt = lambda z: f"{z[0]:.1f} [{z[1]:.1f}, {z[2]:.1f}]"
    for family in FAMILIES:
        runs = {o: answer(family, dev, oracle=o) for o in (None, "gate", "where", "both")}
        A = runs[None]
        qs = [q for q in A["qs"] if q["task"] == "direct_attributes"]
        info = A["info"]
        cat = lambda key: np.concatenate([info[q["id"]][key] for q in qs])
        holds, gate = cat("holds"), np.concatenate([A["gates"][q["id"]] for q in qs])
        on = lambda ks, q: np.mean(info[q["id"]]["holds"][np.asarray(ks) - 1])
        eig_on = np.mean([on(A["looks"][q["id"]], q) for q in qs])
        prev_on = np.mean([on(np.argsort(-info[q["id"]]["s_prev"])[:2] + 1, q) for q in qs])
        lines += [f"## {NAMES[family]}\n", "| finding the target | |", "|---|---|",
                  f"| windows that hold the target (what 2 random looks hit) | {100 * holds.mean():.1f}% |",
                  f"| AUC of the preview score for holding the target (before a look) | {auc(cat('s_prev'), holds):.2f} |",
                  f"| AUC of the look's own score (after the look, used by the gate) | {auc(cat('s_look'), holds):.2f} |",
                  f"| the 2 windows with the highest preview score: share that hold the target | {100 * prev_on:.1f}% |",
                  f"| 2 looks by EIG: share that hold the target | {100 * eig_on:.1f}% |"]
        if info[qs[0]["id"]]["attn"] is not None:
            att_on = np.mean([on(np.argsort(-info[q["id"]]["attn"])[:2] + 1, q) for q in qs])
            lines.append(f"| 2 looks by attention: share that hold the target | {100 * att_on:.1f}% |")
        lines += [f"| gate: share of target windows let in | {100 * gate[holds].mean():.1f}% |",
                  f"| gate: share of other windows let in | {100 * gate[~holds].mean():.1f}% |", ""]
        cols = [(None, "as in step 2"), ("gate", "true gate"), ("where", "true where"), ("both", "true gate and where")]
        lines += ["| accuracy (%) | " + " | ".join(c for _, c in cols) + " |", "|---|" + "---|" * len(cols)]
        for m, name in (("glance", "glance only"), ("random", "2 random looks"), ("eig", "2 looks by EIG"), ("every", "every crop")):
            lines.append(f"| {name} | " + " | ".join(fmt(interval([runs[o]["res"][m][q["id"]] for q in qs])) for o, _ in cols) + " |")
        z = interval(np.subtract([runs["both"]["res"]["eig"][q["id"]] for q in qs], [runs["both"]["res"]["random"][q["id"]] for q in qs], dtype=float))
        lines += [f"| the target crop alone | {fmt(interval([A['res']['target'][q['id']] for q in qs]))} | | | |", "",
                  f"With the true gate and where, EIG - random = {z[0]:+.1f} [{z[1]:+.1f}, {z[2]:+.1f}] points.\n"]
    text = "\n".join(lines)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diagnosis.md").write_text(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["encode", "step1", "step2", "diagnose"])
    ap.add_argument("--family", choices=list(FAMILIES))
    args = ap.parse_args()
    {"encode": lambda: encode(args.family), "step1": step1, "step2": step2, "diagnose": diagnose}[args.what]()


if __name__ == "__main__":
    main()
