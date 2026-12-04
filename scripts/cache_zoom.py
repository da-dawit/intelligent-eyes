"""Looks from the original photo at a higher input size (docs/ddr_protocol_2.md).

    python scripts/cache_zoom.py --frames frames.csv --images raw/ddr --encoder dinov2 --size 448 --out-root features/ddr2

Writes <out-root>/<encoder>_z<size>/chunk_*.npz with crops (n, 9, D), g (n, D), the whole photo at that size, and ok.
run_eval.py reads them with --look-encoder <encoder>_z<size>. The photo is squashed to 1792 x 1792 px, as the 448 px
copy is, and a look is one of the 9 half-side windows (896 px), resized to `size`.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from eyes.encoders import FrozenEncoder, pick_device
from eyes.geometry import OFFSETS

SIDE = 1792


class Photos(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            with Image.open(self.paths[i]) as im:
                im.draft("RGB", (SIDE, SIDE))          # decodes at a smaller scale only if that is still >= SIDE
                a = np.asarray(im.convert("RGB").resize((SIDE, SIDE), Image.BICUBIC))
            return torch.from_numpy(a.copy()).permute(2, 0, 1), True
        except Exception:
            return torch.zeros(3, SIDE, SIDE, dtype=torch.uint8), False


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=2048)
    args = ap.parse_args()
    frames = pd.read_csv(args.frames)
    out = Path(args.out_root) / f"{args.encoder}_z{args.size}"
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device()
    enc = FrozenEncoder(args.encoder, dev)
    for c in range(int(np.ceil(len(frames) / args.chunk))):
        dst = out / f"chunk_{c:05d}.npz"
        if dst.exists():
            continue
        rows = frames.iloc[c * args.chunk:(c + 1) * args.chunk]
        loader = DataLoader(Photos([str(Path(args.images) / p) for p in rows["path"]]), batch_size=args.batch, num_workers=args.workers)
        crops, g, ok = [], [], []
        for x, good in loader:
            x = x.to(dev).float() / 255.0
            w = torch.stack([x[:, :, int(y0 * SIDE):int(y0 * SIDE) + SIDE // 2, int(x0 * SIDE):int(x0 * SIDE) + SIDE // 2]
                             for y0 in OFFSETS for x0 in OFFSETS], 1).flatten(0, 1)
            fit = lambda v: v if v.shape[-1] == args.size else F.interpolate(v, size=(args.size, args.size), mode="bilinear", antialias=True, align_corners=False)
            crops.append(torch.cat([enc(fit(v))[0] for v in w.split(16)]).reshape(len(x), 9, -1).half().cpu().numpy())
            g.append(torch.cat([enc(fit(v))[0] for v in x.split(8)]).half().cpu().numpy())
            ok.append(good.numpy())
        np.savez(dst, crops=np.concatenate(crops), g=np.concatenate(g), ok=np.concatenate(ok))
        print(f"chunk {c + 1}: {len(rows)} photos", flush=True)
    (out / "DONE").touch()


if __name__ == "__main__":
    main()
