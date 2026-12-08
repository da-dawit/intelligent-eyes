"""Download the photos a frames.csv names, one by one from a base URL, saved at most --max-side px on a side.

    python scripts/fetch_images.py --frames $EYES_DATA/processed/wellington/frames.csv --out $EYES_DATA/raw/wellington \
        --base-url https://storage.googleapis.com/public-datasets-lila/wellington-unzipped

The path column (for example images/x.JPG) is appended to the base URL and kept under --out. Photos already on disk are
skipped, so it can be run again after an interruption. The method squashes every frame to 448 px, so 1024 px loses nothing.
"""
import argparse
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image


def fetch(url, dst, max_side, tries=4):
    if dst.exists():
        return "had"
    for _ in range(tries):
        try:
            data = urllib.request.urlopen(url, timeout=60).read()
            im = Image.open(io.BytesIO(data)).convert("RGB")
            im.thumbnail((max_side, max_side), Image.BILINEAR)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".part")
            im.save(tmp, "JPEG", quality=92)
            tmp.rename(dst)
            return "ok"
        except Exception as e:                       # network hiccup: try again
            err = e
    return f"fail {err}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th photo starting at i (run n of them)")
    args = ap.parse_args()
    i, n = map(int, args.shard.split("/"))
    paths = pd.read_csv(args.frames)["path"].unique()[i::n]
    out = Path(args.out)
    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(lambda p: fetch(f"{args.base_url.rstrip('/')}/{p}", out / p, args.max_side), paths))
    fails = [(p, r) for p, r in zip(paths, res) if r.startswith("fail")]
    print(f"{len(paths)} photos: {sum(r == 'ok' for r in res)} downloaded, {sum(r == 'had' for r in res)} already there, {len(fails)} failed")
    for p, r in fails[:10]:
        print(" ", p, r)
    print("FETCH_DONE" if not fails else "FETCH_INCOMPLETE")


if __name__ == "__main__":
    main()
