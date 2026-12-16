"""Build clips (bursts of 1-10 frames) and the frame table that every later step indexes.

frames.csv has one row per frame, in clip order:
    row, path, clip_id, split, camera, frame_idx, y_frame, y_clip
Features, votes and predictions are all stored by this row number.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _empty_label(root: Path, md: pd.DataFrame) -> int | None:
    """WILDS label of the 'empty' (no animal) class, from categories.csv when present."""
    cat = root / "categories.csv"
    if cat.exists():
        c = pd.read_csv(cat)
        name_col = "name" if "name" in c.columns else c.columns[1]
        hit = c[c[name_col].astype(str).str.lower() == "empty"]
        if len(hit) and "y" in c.columns:
            return int(hit["y"].iloc[0])
    return 0 if (md["y"] == 0).any() else None


def build_iwildcam(root: str | Path, splits=("train", "test"), max_frames: int = 10,
                   max_clips: dict | None = None, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Frame table of clips from WILDS iWildCam v2.0.

    A clip is one WILDS sequence (a motion-triggered burst) within one split, with frames in
    time order and at most `max_frames` of them. Assumption A1 is one species per clip, so
    clips whose frames name two different species are dropped. Clips with no animal at all
    are dropped too. Frames labelled 'empty' inside an animal clip are kept. There the animal
    is out of frame, which is failure mode 3 of the proposal.
    max_clips is an optional {split: n} to subsample clips (seeded) for quick runs.
    """
    root = Path(root)
    md = pd.read_csv(root / "metadata.csv")
    md = md[md["split"].isin(splits)].copy()
    empty = _empty_label(root, md)
    md["dt"] = pd.to_datetime(md["datetime"], format="mixed")
    md = md.sort_values(["split", "sequence_remapped", "dt", "filename"])
    md["frame_idx"] = md.groupby(["split", "sequence_remapped"]).cumcount()
    md = md[md["frame_idx"] < max_frames]

    species = md[md["y"] != empty].groupby(["split", "sequence_remapped"])["y"].agg(lambda s: set(s))
    n_species = species.apply(len)
    stats = dict(empty_label=empty,
                 clips_total=int(md.groupby(["split", "sequence_remapped"]).ngroups),
                 clips_all_empty=int(md.groupby(["split", "sequence_remapped"]).ngroups - len(species)),
                 clips_multi_species=int((n_species > 1).sum()))
    one = species[n_species == 1].apply(lambda s: next(iter(s)))
    one.name = "y_clip"
    md = md.join(one, on=["split", "sequence_remapped"], how="inner")

    if max_clips:
        rng = np.random.default_rng(seed)
        keep = []
        for split, n in max_clips.items():
            seqs = md.loc[md["split"] == split, "sequence_remapped"].unique()
            if n is not None and n < len(seqs):
                seqs = rng.choice(seqs, size=n, replace=False)
            keep.append(md[(md["split"] == split) & md["sequence_remapped"].isin(seqs)])
        md = pd.concat(keep + [md[~md["split"].isin(max_clips)]])

    md = md.sort_values(["split", "sequence_remapped", "frame_idx"]).reset_index(drop=True)
    frames = pd.DataFrame({
        "row": np.arange(len(md)),
        "path": ("train/" + md["filename"]).values,
        "clip_id": (md["split"] + "-" + md["sequence_remapped"].astype(str)).values,
        "split": md["split"].values,
        "camera": md["location_remapped"].values,
        "frame_idx": md["frame_idx"].values,
        "y_frame": md["y"].values,
        "y_clip": md["y_clip"].values,
    })
    stats.update(frames=len(frames), clips=int(frames["clip_id"].nunique()),
                 frames_per_clip=float(len(frames) / max(frames["clip_id"].nunique(), 1)),
                 by_split=frames.groupby("split")["clip_id"].nunique().to_dict())
    return frames, stats


def clip_times(metadata_csv: str | Path, frames: pd.DataFrame) -> pd.DataFrame:
    """First and last frame of every clip in hours, indexed by clip_id, with columns start and end."""
    md = pd.read_csv(metadata_csv, usecols=["filename", "datetime"])
    t = pd.to_datetime(md["datetime"], format="mixed")
    hours = pd.Series(((t - pd.Timestamp("2000-01-01")).dt.total_seconds() / 3600).values, index=md["filename"])
    h = frames["path"].str.split("/").str[-1].map(hours)
    return h.groupby(frames["clip_id"]).agg(start="min", end="max")


def build_ddr(root: str | Path, max_clips: dict | None = None, seed: int = 0, splits=("train", "test")) -> tuple[pd.DataFrame, dict]:
    """Frame table of one-frame clips from the DDR grading set. Grade 5 (ungradable) is dropped.

    Expects root/<folder>/{train,valid,test}.txt with lines '<file> <grade>' and the
    images in root/<folder>/<split>/, where <folder> is DR_grading (the Hugging Face copy)
    or DDR_grading (the original archive). 'valid' is only read when it is in `splits` (docs/ddr_protocol_2.md).
    """
    folder = next(f for f in ("DR_grading", "DDR_grading") if (Path(root) / f).is_dir())
    root = Path(root) / folder
    rows = []
    for split in splits:
        lab = pd.read_csv(root / f"{split}.txt", sep=r"\s+", header=None, names=["file", "grade"])
        lab = lab[lab["grade"] != 5]
        if max_clips and max_clips.get(split):
            lab = lab.sample(n=min(max_clips[split], len(lab)), random_state=seed)
        for f, g in zip(lab["file"], lab["grade"]):
            rows.append((f"{folder}/{split}/{f}", f"{split}-{f}", split, g))
    df = pd.DataFrame(rows, columns=["path", "clip_id", "split", "y"])
    frames = pd.DataFrame({
        "row": np.arange(len(df)), "path": df["path"], "clip_id": df["clip_id"], "split": df["split"],
        "camera": np.arange(len(df)),          # no cameras, so each photo is its own bootstrap unit
        "frame_idx": 0, "y_frame": df["y"], "y_clip": df["y"],
    })
    grades = frames.groupby(["split", "y_clip"]).size().unstack(0).fillna(0).astype(int)
    return frames, dict(frames=len(frames), by_split=frames.groupby("split").size().to_dict(),
                        grades={str(k): v for k, v in grades.to_dict().items()})


SPEED_CLASSES = ["EMPTY", "50_SIGN", "70_SIGN", "80_SIGN"]       # "no sign", then the three limits
_VISIBILITY = ["VISIBLE", "BLURRED", "SIDE_ROAD", "OCCLUDED"]


def read_sts(annotations: str | Path) -> list[tuple[str, list[tuple[str, list[float], str]]]]:
    """[(file, [(visibility, [x0, y0, x1, y1] in pixels, name), ...])] from a Swedish Traffic Signs annotations.txt.

    A line is '<file>:<visibility>, <lower right x>, <lower right y>, <upper left x>, <upper left y>, <type>, <name>;...'.
    MISC_SIGNS entries carry no box and are skipped, as in the script of Katharopoulos and Fleuret.
    """
    def num(x):                       # a few numbers have a stray character at the end
        try:
            return float(x)
        except ValueError:
            return num(x[:-1])

    out = []
    for line in open(annotations):
        name, rest = line.strip().split(":", 1)
        signs = []
        for s in rest.split(";"):
            p = [t.strip() for t in s.split(",")]
            if not s.strip() or p[0] == "MISC_SIGNS":
                continue
            x1, y1, x0, y0 = (num(v) for v in p[1:5])
            signs.append((p[0], [x0, y0, x1, y1], p[6]))
        out.append((name, signs))
    return out


def build_speed(root: str | Path) -> tuple[pd.DataFrame, dict, dict]:
    """Frame table of the speed-limit photos (docs/speed_protocol.md), their sign boxes, and counts.

    The subset is the one of scripts/speed_limits.py in github.com/idiap/attention-sampling (seed 0): Set1 is
    training, Set2 is test. A photo with no sign is class 0. A photo whose most visible, then largest,
    speed-limit sign is VISIBLE gets that sign's class. Every other photo is dropped.
    The boxes are written like MegaDetector output, so eyes/boxes.py can label the crops: a visible sign of the
    photo's class has confidence 1, any other speed-limit sign 0.3 (a crop touching it is left out of training).
    The recording sequence (the number in front of 'Image' in the file name) plays the camera.
    """
    from PIL import Image

    root, rows, images = Path(root), [], []
    for split, folder in (("train", "Set1"), ("test", "Set2")):
        for name, signs in read_sts(root / folder / "annotations.txt"):
            limits = sorted((s for s in signs if s[2] in SPEED_CLASSES[1:]),
                            key=lambda s: (_VISIBILITY.index(s[0]), -(s[1][2] - s[1][0]) * (s[1][3] - s[1][1])))
            if signs and (not limits or limits[0][0] != "VISIBLE"):
                continue
            y = SPEED_CLASSES.index(limits[0][2]) if signs else 0
            with Image.open(root / folder / name) as im:
                W, H = im.size
            dets = []
            for vis, (x0, y0, x1, y1), sign in (limits if y else []):
                conf = 1.0 if (sign == SPEED_CLASSES[y] and vis == "VISIBLE") else 0.3
                dets.append(dict(category="1", conf=conf, bbox=[x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]))
            images.append(dict(file=f"{folder}/{name}", detections=dets))
            sign_px = limits[0][1][2] - limits[0][1][0] if y else np.nan
            rows.append((f"{folder}/{name}", name, split, name.split("Image")[0], y, sign_px, W, H))
    df = pd.DataFrame(rows, columns=["path", "clip_id", "split", "sequence", "y", "sign_px", "W", "H"])
    assert df["clip_id"].is_unique
    frames = pd.DataFrame({
        "row": np.arange(len(df)), "path": df["path"], "clip_id": df["clip_id"], "split": df["split"],
        "camera": pd.factorize(df["sequence"])[0], "frame_idx": 0, "y_frame": df["y"], "y_clip": df["y"],
    })
    counts = frames.groupby(["split", "y_clip"]).size().unstack(0).fillna(0).astype(int)
    stats = dict(frames=len(frames), by_split=frames.groupby("split").size().to_dict(),
                 classes={SPEED_CLASSES[k]: v for k, v in counts.to_dict("index").items()},
                 sequences=frames.groupby("split")["camera"].nunique().to_dict(),
                 sizes={f"{w}x{h}": int(n) for (w, h), n in df.groupby(["W", "H"]).size().items()},
                 median_sign_px=df.dropna(subset=["sign_px"]).groupby("split")["sign_px"].median().round(1).to_dict())
    return frames, dict(images=images), stats


CCT_SPLITS = {"train": "train_annotations.json", "valid": "trans_val_annotations.json", "test": "trans_test_annotations.json"}


def build_cct(ann_dir: str | Path, image_folder: str = "eccv_18_all_images_sm") -> tuple[pd.DataFrame, dict, dict]:
    """Frame table of clips from the CCT-20 benchmark of Caltech Camera Traps (Beery et al., ECCV 2018), its boxes, counts.

    Splits as published: train (10 locations), trans_val as 'valid' and trans_test as 'test' (locations never seen in
    training). A clip is one sequence (a burst of up to 3 frames) in time order. As for iWildCam, clips whose frames
    name two species are dropped, clips with no animal at all are dropped, and frames labelled empty inside an animal
    clip are kept (y_frame 0). Species are numbered 1 to 15 in alphabetical order. The location plays the camera.
    `hours` is the capture time, used by the visit memory. The human boxes are written like MegaDetector output
    (confidence 1), for training crops only (docs/cct_protocol.md).
    """
    import json

    rows, boxes = [], []
    for split, name in CCT_SPLITS.items():
        j = json.load(open(Path(ann_dir) / name))
        cats = {c["id"]: c["name"] for c in j["categories"]}
        species = sorted(n for n in cats.values() if n != "empty")
        by_img = {}
        for a in j["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        for im in j["images"]:
            anns = by_img.get(im["id"], [])
            names = {cats[a["category_id"]] for a in anns} - {"empty"}
            W, H = im["width"], im["height"]
            dets = [dict(category="1", conf=1.0, bbox=[a["bbox"][0] / W, a["bbox"][1] / H, a["bbox"][2] / W, a["bbox"][3] / H])
                    for a in anns if "bbox" in a and cats[a["category_id"]] != "empty"]
            boxes.append(dict(file=f"{image_folder}/{im['file_name']}", detections=dets))
            y = species.index(next(iter(names))) + 1 if len(names) == 1 else (0 if not names else -1)
            rows.append((f"{image_folder}/{im['file_name']}", f"{split}-{im['seq_id']}", split, im["location"], im["frame_num"],
                         y, im["date_captured"]))
    df = pd.DataFrame(rows, columns=["path", "seq", "split", "location", "frame_num", "y", "time"])
    per_clip = df[df["y"] != 0].groupby("seq")["y"].agg(lambda s: set(s))
    one = per_clip[per_clip.apply(len) == 1].apply(lambda s: next(iter(s)))
    one = one[one > 0]
    stats = dict(images=len(df), clips_total=int(df["seq"].nunique()), clips_all_empty=int(df["seq"].nunique() - len(per_clip)),
                 clips_multi_species=int((per_clip.apply(len) > 1).sum() + (per_clip.apply(lambda s: -1 in s)).sum()))
    df = df[df["seq"].isin(one.index)].assign(y_clip=lambda d: d["seq"].map(one)).sort_values(["split", "seq", "frame_num", "path"])
    df["frame_idx"] = df.groupby("seq").cumcount()
    t = pd.to_datetime(df["time"], format="mixed", errors="coerce")
    frames = pd.DataFrame({
        "row": np.arange(len(df)), "path": df["path"].values, "clip_id": df["seq"].values, "split": df["split"].values,
        "camera": df["location"].astype(int).values, "frame_idx": df["frame_idx"].values, "y_frame": df["y"].clip(lower=0).values,
        "y_clip": df["y_clip"].values, "hours": ((t - pd.Timestamp("2000-01-01")).dt.total_seconds() / 3600).values,
    })
    clips = frames.drop_duplicates("clip_id")
    stats.update(frames=len(frames), clips=int(len(clips)), by_split=clips.groupby("split").size().to_dict(),
                 frames_by_split=frames.groupby("split").size().to_dict(), locations=frames.groupby("split")["camera"].nunique().to_dict(),
                 species=species, clips_per_species=clips.groupby(["split", "y_clip"]).size().unstack(0).fillna(0).astype(int).to_dict(),
                 missing_time=int(frames["hours"].isna().sum()))
    return frames, dict(images=boxes), stats


WELLINGTON_DROP = ("empty", "unclassifiable")


def build_wellington(root: str | Path, cap: int = 80, test_frac: float = 0.3, seed: int = 0,
                     image_folder: str = "images") -> tuple[pd.DataFrame, dict, dict]:
    """Frame table of clips from Wellington Camera Traps (LILA), its MegaDetector boxes, counts (docs/wellington_protocol.md).

    A clip is one sequence (a burst of 3 frames), labelled with one species for the whole burst. Bursts labelled empty or
    unclassifiable are dropped, as on iWildCam, and so are bursts with a photo that has no capture time. Each location keeps its first `cap` bursts in time, so a busy camera does
    not fill the set and the visits stay in order. A random `test_frac` of the locations (rng seed `seed`) is the test
    set, the rest is training. Species are numbered 1 to 15 in alphabetical order, the location plays the camera, and
    `hours` is the capture time. The boxes are the MegaDetector v5a results that LILA publishes (with repeat-detection
    elimination), for training crops only.
    """
    import json

    root = Path(root)
    j = json.load(open(root / "wellington_camera_traps.json"))
    md = json.load(open(next(root.glob("wellington-camera-traps_images_mdv5a*_results.filtered_rde*.json"))))
    cats = {c["id"]: c["name"] for c in j["categories"]}
    label = {a["image_id"]: cats[a["category_id"]] for a in j["annotations"]}
    df = pd.DataFrame([(im["file_name"], str(im["seq_id"]), im["location"], im["frame_num"], label[im["id"]], im["datetime"])
                       for im in j["images"]], columns=["file", "seq", "location", "frame_num", "name", "time"])
    df["t"] = pd.to_datetime(df["time"], format="%m/%d/%Y %H:%M", errors="coerce")
    per_seq = df.groupby("seq")["name"].agg(lambda s: set(s))
    one = per_seq[(per_seq.apply(len) == 1)].apply(lambda s: next(iter(s)))
    stats = dict(images=len(df), clips_total=int(len(per_seq)), clips_multi_label=int((per_seq.apply(len) > 1).sum()),
                 clips_empty_or_unclassifiable=int(one.isin(WELLINGTON_DROP).sum()))
    one = one[~one.isin(WELLINGTON_DROP)]
    species = sorted(one.unique())
    no_time = set(df.loc[df["t"].isna(), "seq"])                  # the visit memory needs a time for every burst
    stats["clips_without_time"] = int(one.index.isin(no_time).sum())
    one = one[~one.index.isin(no_time)]
    df = df[df["seq"].isin(one.index)]
    start = df.groupby("seq").agg(location=("location", "first"), start=("t", "min")).reset_index()
    start = start.sort_values(["location", "start", "seq"])
    keep = start.groupby("location").head(cap)
    locs = np.sort(keep["location"].unique())
    test_locs = set(np.random.default_rng(seed).permutation(locs)[: int(round(test_frac * len(locs)))])
    df = df[df["seq"].isin(set(keep["seq"]))].copy()
    df["split"] = np.where(df["location"].isin(test_locs), "test", "train")
    df["y"] = df["seq"].map(one).map({s: i + 1 for i, s in enumerate(species)})
    df = df.sort_values(["split", "location", "t", "seq", "frame_num", "file"])
    df["frame_idx"] = df.groupby("seq").cumcount()
    cam = {l: i for i, l in enumerate(locs)}
    frames = pd.DataFrame({
        "row": np.arange(len(df)), "path": [f"{image_folder}/{f}" for f in df["file"]], "clip_id": df["seq"].values,
        "split": df["split"].values, "camera": df["location"].map(cam).values, "frame_idx": df["frame_idx"].values,
        "y_frame": df["y"].values, "y_clip": df["y"].values,
        "hours": ((df["t"] - pd.Timestamp("2000-01-01")).dt.total_seconds() / 3600).values, "location": df["location"].values,
    })
    wanted = set(df["file"])
    boxes = [dict(file=f"{image_folder}/{im['file']}", detections=im.get("detections") or []) for im in md["images"] if im["file"] in wanted]
    clips = frames.drop_duplicates("clip_id")
    stats.update(frames=len(frames), clips=int(len(clips)), by_split=clips.groupby("split").size().to_dict(),
                 frames_by_split=frames.groupby("split").size().to_dict(), locations=frames.groupby("split")["camera"].nunique().to_dict(),
                 species=species, clips_per_species=clips.groupby(["split", "y_clip"]).size().unstack(0).fillna(0).astype(int).to_dict(),
                 missing_time=int(frames["hours"].isna().sum()), frames_with_md_boxes=len(boxes), cap=cap, test_frac=test_frac, seed=seed)
    return frames, dict(images=boxes), stats
