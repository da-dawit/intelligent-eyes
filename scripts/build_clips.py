"""Step 1: build the frame table of clips.

    python scripts/build_clips.py --dataset iwildcam --root $EYES_DATA/raw/iwildcam_v2.0 \
        --out $EYES_DATA/processed/iwildcam [--max-train-clips 20000 --max-test-clips 6000]
    python scripts/build_clips.py --dataset ddr --root $EYES_DATA/raw/ddr --out $EYES_DATA/processed/ddr2 --with-valid
                                                    (the second DDR attempt, docs/ddr_protocol_2.md)
    python scripts/build_clips.py --dataset speed --root $EYES_DATA/raw/sts --out $EYES_DATA/processed/speed
                                                    (speed limits, docs/speed_protocol.md, also writes boxes.json)
    python scripts/build_clips.py --dataset cct --root $EYES_DATA/raw/cct20/eccv_18_annotation_files --out $EYES_DATA/processed/cct
                                                    (CCT-20, docs/cct_protocol.md, also writes boxes.json)
"""
import argparse
import json
from pathlib import Path

from eyes.data import build_cct, build_ddr, build_iwildcam, build_speed, build_wellington


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["iwildcam", "ddr", "speed", "cct", "wellington"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-train-clips", type=int, default=None)
    ap.add_argument("--max-test-clips", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-valid", action="store_true", help="DDR: also the official validation photos (second attempt)")
    args = ap.parse_args()

    caps = {"train": args.max_train_clips, "test": args.max_test_clips}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.dataset in ("speed", "cct", "wellington"):
        build = {"speed": build_speed, "cct": build_cct, "wellington": build_wellington}[args.dataset]
        frames, boxes, stats = build(args.root)
        (out / "boxes.json").write_text(json.dumps(boxes))
    elif args.dataset == "iwildcam":
        frames, stats = build_iwildcam(args.root, max_clips=caps, seed=args.seed)
    else:
        splits = ("train", "valid", "test") if args.with_valid else ("train", "test")
        frames, stats = build_ddr(args.root, max_clips=caps, seed=args.seed, splits=splits)

    frames.to_csv(out / "frames.csv", index=False)
    (out / "build_stats.json").write_text(json.dumps(stats, indent=2, default=int))
    print(json.dumps(stats, indent=2, default=int))


if __name__ == "__main__":
    main()
