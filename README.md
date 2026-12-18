# Intelligent Eyes

Teaching frozen ViT models where to look in video.

[![The eyes taking a 2x look at a camera-trap clip](docs/project_page/static/videos/teaser.jpg)](https://da-dawit.github.io/intelligent-eyes/project_page/)

Models like CLIP and DINOv2 shrink every frame to 224 px, so a small animal far away in a camera trap
can be missed. My idea is to glance at every frame once, then zoom (2x) only into the few crops that
are expected to tell the model the most, using Bayes' rule and expected information gain (EIG). The
glance uses a base model and the looks use the larger model of the same family. Nothing is fine-tuned.
The encoders stay frozen, and I only train linear heads and a small ridge regression.

**Videos and all results are on the [project page](https://da-dawit.github.io/intelligent-eyes/project_page/)!**

The final report is [docs/final_report.pdf](docs/final_report.pdf).

## Results

iWildCam test set (3,930 clips from 48 cameras never seen in training, against 12,921 training clips from 231
cameras), clip accuracy (%), mean of 3 seeds.
Every method except the glance and every crop takes two looks. Bold is the final method.

| glance / looks | glance only | random | attention | EIG | every crop | EIG + visit memory |
|---|---|---|---|---|---|---|
| DINOv2-B / DINOv2-L | 81.7 | 83.5 | 85.9 | 87.9 | 87.1 | **92.7** |
| DINOv3-B / DINOv3-L | 77.9 | 81.4 | 87.0 | 87.0 | 87.1 | **92.0** |
| CLIP-B/16 / CLIP-L/14 | 60.2 | 70.9 | 72.0 | 81.1 | 78.5 | **86.0** |
| SigLIP 2-B / SigLIP 2 So400m | 66.8 | 74.3 | | 83.9 | 81.8 | **89.0** |

Two looks chosen by EIG add 6 to 21 points to the glance. They do as well as encoding every crop, which
takes 10 to 15 times as long. On my laptop (M5 Pro), the glance at a clip takes 18 to 24 ms, and the glance
with two looks 49 to 63 ms. Running the large encoder on every frame instead is slower and 3.6 to 6.2 points
less accurate (run after the test). Five of the six success thresholds of my proposal are met. The ranking
metric (5) is not, at 0.24 to 0.28 against 0.3. All iWildCam tables are in
[results/final/iwildcam/final.md](results/final/iwildcam/final.md).

The test on Caltech Camera Traps (CCT-20, 9 new locations) failed as committed. My prediction held for 2 of 4
encoders, and the final method fell 5 to 16 points below a plain glance (the glance head averaged over frames).
Tracing it showed a bug. After temperature scaling, a head assumes pi^(1/T), but each vote divided by pi, which
biased the belief toward rare species once per vote ([docs/vote_fix.md](docs/vote_fix.md)). I checked the fix
only on photos outside the tests, committed it, and ran every test again. CCT-20 then met the prediction for
4 of 4 and beat the plain glance by 5.5 to 11.2 points ([results/final/cct/cct.md](results/final/cct/cct.md),
[results/final/cct/cct_fixed.md](results/final/cct/cct_fixed.md)). On iWildCam, the fix moves the final method
by +0.2 to +0.6 points without memory and +0.2 to +1.1 with it ([results/final/iwildcam/vote_fix.md](results/final/iwildcam/vote_fix.md)), so the main
result does not depend on the bug.

As I had seen the CCT-20 photos, I took Wellington Camera Traps (64 new locations), a data set I had never
opened, and committed two predictions before encoding a photo. With the fix, the final method beats its own
glance by 2.7 to 4.1 points and the plain glance by 2.4 to 3.8, and EIG beats random looks by 1.3 to 1.8. Both
predictions held for 4 of 4 encoders ([results/final/wellington/wellington.md](results/final/wellington/wellington.md)).
There, EIG ties looks chosen by motion, and visit memory does not help. The method is more accurate than the
large encoder on every frame for 3 of 4 encoders, but not cheaper.

The looks did not help on DDR retina photos, in two attempts, and with the vote fix, they lose a little more
([results/final/ddr2/test.md](results/final/ddr2/test.md), [results/final/ddr2/vote_fix.md](results/final/ddr2/vote_fix.md)).
A grade counts lesions over the whole retina, so separate votes cannot add it up. On the validation photos, one
head that reads the crops together does beat the glance. On the speed-limit benchmark of the attention-sampling
papers, the looks find the sign in 92 to 97% of the photos, but at 2x they cannot read it, and with 747 training
photos, the heads overfit. No version beat always answering "no sign" (65.9%) until the vote fix, which brings
CLIP and SigLIP 2 above it ([results/final/speed/speed.md](results/final/speed/speed.md),
[results/final/speed/speed_fixed.md](results/final/speed/speed_fixed.md)). I dropped V* Bench, the stress test of my
proposal, since it has no training data and zero-shot looks found its 7 px targets no better than random. Its
results stay in the git history (commit ba3ad56, `results/final/vstar/`).

## Quick-run (no data, no GPU)

This needs [uv](https://docs.astral.sh/uv/). Without it, `python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"` does the same.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest                     # 63 tests: eqs. (1) to (3) and their guarantees against the code, the controller on synthetic clips
.venv/bin/python scripts/quick_run.py          # the main table and figure of the report from the saved test runs
.venv/bin/python scripts/synthetic_study.py    # the method on synthetic clips
```

`quick_run.py` takes under a minute. It writes `results/quick_run/final.md` (Table I, the ablation and the
success metrics) and `results/quick_run/results.pdf` (Fig. 3), and checks the table line by line against the
saved one, `results/final/iwildcam/final.md`. The repo holds slim copies of the per-clip test outputs (`clips_slim.csv.gz`, made by
`scripts/slim_results.py`). `run_eval.py` writes the full ones. The seeds 0, 1 and 2 (set in `scripts/run_eval.py`)
choose the 10% of training cameras held out for fitting, the training of the heads and the random looks. The
test cameras are the fixed WILDS split.

Dependencies are in `pyproject.toml`: Python 3.11, PyTorch ≥ 2.5, torchvision, Transformers ≥ 4.56,
safetensors, NumPy, SciPy, pandas, scikit-learn, Pillow, Matplotlib, tqdm and pytest. ffmpeg is only
needed to remake the videos, and a GPU (CUDA or Apple MPS) helps for encoding.
`requirements-lock.txt` pins the exact versions I ran with. To use them, run
`uv pip install --python .venv/bin/python -r requirements-lock.txt` before the install line above.

<details>
<summary>Full pipeline on real data</summary>

Data lives outside the repo, in `../data` by default (set `EYES_DATA` to move it). Results go to
`results/` (set `EYES_RESULTS` to move them).

```bash
source .venv/bin/activate
export PYTHONPATH=. EYES_DATA=${EYES_DATA:-../data}
# 0. data: WILDS iWildCam v2.0 (12 GB, frames 448 px tall). The downloader is parallel,
#    resumable across dropped connections, and checks the SHA-256.
python scripts/download.py \
    https://huggingface.co/datasets/pangwei/wilds-iwildcam/resolve/78b5e7d858adb01cb5661c7b5f8666a4e91be2cb/iwildcam_v2.0.tar.gz \
    $EYES_DATA/raw/iwildcam_v2.0.tar.gz --sha256 05c872f46eee44315f79bc90f4098c69ae3799a2b95116db02292ea1b4e370d2
mkdir -p $EYES_DATA/raw/iwildcam_v2.0    # the archive has no top-level folder
tar xzf $EYES_DATA/raw/iwildcam_v2.0.tar.gz -C $EYES_DATA/raw/iwildcam_v2.0

# 1. clips: WILDS sequences -> bursts of 1-10 frames, one species each
python scripts/build_clips.py --dataset iwildcam --root $EYES_DATA/raw/iwildcam_v2.0 \
    --out $EYES_DATA/processed/iwildcam

# 2. animal boxes for the crop labels of the training cameras (82 MB, read out of the 169 GB LILA
#    archive by range requests). They are never used on test clips.
python scripts/fetch_boxes.py --out $EYES_DATA/raw/iwildcam_mdv4

# 3. encode every frame once. The base models give the glance, the 9 crops, the crop previews and the
#    CLS attention (--hires adds the whole frame at 2x for that baseline). The large models give the looks.
A="--frames $EYES_DATA/processed/iwildcam/frames.csv --images $EYES_DATA/raw/iwildcam_v2.0 --out-root $EYES_DATA/features/iwildcam"
python scripts/cache_features.py $A --encoders dinov2 dinov3 clip siglip2 --hires
for e in dinov2l dinov3l clipl siglip2so; do python scripts/cache_features.py $A --encoders $e; done

# 4. the one test run of docs/final_protocol.md: the final method and each change removed, 3 seeds each.
#    Every run fits on 10% held-out training cameras first. One run needs up to 30 GB of RAM.
export EYES_RESULTS=results/final
JOBS=7 bash scripts/final_test.sh
python scripts/benchmark_latency.py results/final/latency_mac.json     # with nothing else running
python scripts/summarize_final.py --midpoint results --latency results/final/latency_mac.json
python scripts/make_figures.py --midpoint results --latency results/final/latency_mac.json
python scripts/failure_analysis.py
# added after the test run: the large encoder on every frame (results/final/iwildcam/large_glance.md)
FINAL="--crop-labels boxes --predictor preview --vote-shape none --calibrate --fusion gated --crop-effect none --balance 1 --memory"
for e in dinov2l dinov3l clipl siglip2so; do python scripts/run_eval.py --dataset iwildcam --encoder $e --look-encoder $e $FINAL; done
python scripts/large_glance.py
# added after the CCT-20 test: the final method with the vote fix (results/final/iwildcam/vote_fix.md)
for p in dinov2:dinov2l dinov3:dinov3l clip:clipl siglip2:siglip2so; do
    python scripts/run_eval.py --dataset iwildcam --encoder ${p%%:*} --look-encoder ${p##*:} $FINAL --vote-prior tempered; done
python scripts/summarize_iwildcam_fix.py
```

For the last two blocks, I encoded CLIP-L/14 and SigLIP 2 So400m again on a rented RTX PRO 6000
([docs/iwildcam_fix_protocol.md](docs/iwildcam_fix_protocol.md)). The committed flags on these new features give the
committed accuracy, with the same species on 99.7 to 99.9% of the clips (`results/final/iwildcam_check`).

The midpoint runs in `results/iwildcam` that the final table compares with came from commit 1be1906 of the GitHub repo.
There, `run_eval.py` without flags is the method exactly as proposed, and `--crop-labels boxes --predictor
preview --vote-shape none --fusion gated --crop-effect fit` is the midpoint method.

The second DDR attempt ([docs/ddr_protocol_2.md](docs/ddr_protocol_2.md)) runs like this:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('YBoWen/DDR-dataset', \
    repo_type='dataset', revision='cc2af821dbde42c545fd854d8e675c3bb74ca265', \
    allow_patterns=['DR_grading/*'], local_dir='$EYES_DATA/raw/ddr')"
python scripts/build_clips.py --dataset ddr --root $EYES_DATA/raw/ddr --out $EYES_DATA/processed/ddr2 --with-valid
B="--frames $EYES_DATA/processed/ddr2/frames.csv --images $EYES_DATA/raw/ddr --out-root $EYES_DATA/features/ddr2"
python scripts/cache_features.py $B --encoders dinov2 dinov3 clip siglip2
for e in dinov2l dinov3l clipl siglip2so; do python scripts/cache_features.py $B --encoders $e; done
for e in dinov2 dinov3 clip siglip2; do for z in 448 896; do python scripts/cache_zoom.py $B --encoder $e --size $z; done; done
for e in dinov2l dinov3l clipl siglip2so; do python scripts/cache_zoom.py $B --encoder $e --size 448; done
export EYES_RESULTS=results/final
bash scripts/ddr2.sh dev && python scripts/summarize_ddr2.py dev      # the choice, on the validation photos
bash scripts/ddr2.sh test && python scripts/summarize_ddr2.py test    # once, on the test photos
for p in dinov2:dinov2l dinov3:dinov3l clip:clipl siglip2:siglip2so; do for s in 0 1 2; do   # the same test again with the vote fix
  python scripts/run_eval.py --dataset ddr2 --held valid --encoder ${p%%:*} --look-encoder ${p##*:}_z448 --seeds $s --vote-prior tempered
done; done && python scripts/summarize_ddr2.py fix
python scripts/ddr_joint.py        # afterwards, validation photos only: one head on the glance and the crops together
```

The speed-limit test ([docs/speed_protocol.md](docs/speed_protocol.md)) ran on my laptop. The photos and the
split come from the script of Katharopoulos and Fleuret (github.com/idiap/attention-sampling):

```bash
B=https://www.cvl.isy.liu.se/research/trafficSigns/swedishSignsSummer
for s in 1 2; do mkdir -p $EYES_DATA/raw/sts/Set$s && cd $EYES_DATA/raw/sts/Set$s && curl -O $B/Set$s/annotations.txt \
    && curl -O $B/Set$s/Set${s}Part0.zip && unzip -q Set${s}Part0.zip && cd -; done
python scripts/build_clips.py --dataset speed --root $EYES_DATA/raw/sts --out $EYES_DATA/processed/speed
B="--frames $EYES_DATA/processed/speed/frames.csv --images $EYES_DATA/raw/sts --out-root $EYES_DATA/features/speed"
python scripts/cache_features.py $B --encoders dinov2 dinov3 clip siglip2 --hires
python scripts/cache_features.py $B --encoders dinov2l dinov3l clipl siglip2so
export EYES_RESULTS=results/final
bash scripts/speed.sh test         # every run of the protocol, then results/final/speed/speed.md
```

The Caltech Camera Traps test ([docs/cct_protocol.md](docs/cct_protocol.md)) encoded on one rented RTX 5090 (45 min)
and ran its evaluations on the same machine's CPUs:

```bash
L=https://storage.googleapis.com/public-datasets-lila/caltechcameratraps
mkdir -p $EYES_DATA/raw/cct20 && cd $EYES_DATA/raw/cct20 && curl -O $L/eccv_18_annotations.tar.gz \
    && curl -O $L/eccv_18_all_images_sm.tar.gz && tar xzf eccv_18_annotations.tar.gz && tar xzf eccv_18_all_images_sm.tar.gz && cd -
python scripts/build_clips.py --dataset cct --root $EYES_DATA/raw/cct20/eccv_18_annotation_files --out $EYES_DATA/processed/cct
B="--frames $EYES_DATA/processed/cct/frames.csv --images $EYES_DATA/raw/cct20 --out-root $EYES_DATA/features/cct"
python scripts/cache_features.py $B --encoders dinov2 dinov3 clip siglip2 --hires
python scripts/cache_features.py $B --encoders dinov2l dinov3l clipl siglip2so
export EYES_RESULTS=results/final
bash scripts/cct.sh dev            # the final flags on the validation location only, to check the code
bash scripts/cct.sh test           # every run of the protocol, 3 seeds, once
for p in dinov2:dinov2l dinov3:dinov3l clip:clipl siglip2:siglip2so; do      # the plain glance, added after the dev check
    python scripts/plain_glance.py --encoder ${p%%:*} --look-encoder ${p##*:}; done
python scripts/summarize_cct.py    # results/final/cct/cct.md
EXTRA="--vote-prior tempered" bash scripts/cct.sh test && python scripts/summarize_cct.py --fixed      # with the vote fix
```

The Wellington Camera Traps test ([docs/wellington_protocol.md](docs/wellington_protocol.md)) encoded on one rented
RTX 4090 (73 min, the small and large encoders at the same time) and ran its evaluations on the same machine's CPUs:

```bash
mkdir -p $EYES_DATA/raw/wellington && cd $EYES_DATA/raw/wellington
curl -O https://storage.googleapis.com/public-datasets-lila/wellingtoncameratraps/wellington_camera_traps.json.zip
curl -O https://lila.science/public/lila-md-results/wellington-camera-traps_images_mdv5a.0.0_results.filtered_rde_0.150_0.850_10_0.200.json.zip
unzip wellington_camera_traps.json.zip && unzip wellington-camera-traps_images_mdv5a.0.0_results.filtered_rde_0.150_0.850_10_0.200.json.zip && cd -
python scripts/build_clips.py --dataset wellington --root $EYES_DATA/raw/wellington --out $EYES_DATA/processed/wellington
python scripts/fetch_images.py --frames $EYES_DATA/processed/wellington/frames.csv --out $EYES_DATA/raw/wellington \
    --base-url https://storage.googleapis.com/public-datasets-lila/wellington-unzipped
B="--frames $EYES_DATA/processed/wellington/frames.csv --images $EYES_DATA/raw/wellington --out-root $EYES_DATA/features/wellington"
python scripts/cache_features.py $B --encoders dinov2 dinov3 clip siglip2 --hires
python scripts/cache_features.py $B --encoders dinov2l dinov3l clipl siglip2so
export EYES_RESULTS=results/final
bash scripts/wellington.sh dev     # the final flags on another 10% of the training locations, to check the code
bash scripts/wellington.sh test    # every run of the protocol, the plain glance, then results/final/wellington/wellington.md
```

DINOv3 is gated on Hugging Face, so accept its licence and run `hf auth login` first. I did the midpoint
runs on one rented RTX PRO 6000 and the final test on two rented RTX 5090s. The latency and the end of
the second DDR attempt ran on my laptop.

</details>

## What I built and what I reused

I built the method, the evaluation and the tests, which is everything in `eyes/` (eq. (1) with the
correlation R, fitting R, the look predictor of eq. (2), the closed-form EIG of eq. (3), the controller,
the empty class with gated fusion, the visit memory and the pair metric), `scripts/` and `tests/`. I designed
them and derived the equations, and Claude helped me write the code, as the AI disclosure of the report says.
I reused the frozen encoders through Hugging Face Transformers (`facebook/dinov2-base`, `facebook/dinov2-large`,
`facebook/dinov3-vitb16-pretrain-lvd1689m`, `facebook/dinov3-vitl16-pretrain-lvd1689m`, `openai/clip-vit-base-patch16`,
`openai/clip-vit-large-patch14`, `google/siglip2-base-patch16-224`, `google/siglip2-so400m-patch14-224`),
the MegaDetector v4 boxes published for iWildCam on LILA, the camera split of WILDS, and PyTorch, NumPy,
SciPy, pandas, scikit-learn and Matplotlib.

## Where things are

- `eyes/` is the method. `belief.py` combines the votes (eq. 1), `correlation.py` fits R,
  `predictor.py` predicts a look before taking it (eq. 2), `eig.py` scores it (eq. 3),
  `controller.py` runs the glance, look, stop loop, `boxes.py` makes the crop labels and the empty class,
  `memory.py` carries the belief from one clip of a camera to the next, and `pairs.py` scores pairs of looks (metric 4).
- `scripts/` builds the clips, encodes the frames, runs the evaluation and makes the tables, figures and videos.
- `tests/` checks the math against the code.
- `results/final/` has the test runs of the final method, the second DDR attempt, speed limits, CCT-20 and Wellington, `results/iwildcam/`
  and `results/ddr/` the midpoint runs.
- `docs/` has the protocols written before each test run, the proposal, the midpoint memo, the figures and
  the project page.

DA411 Computational Mathematics, final project (Option A), Dawit Chun.
Data: iWildCam via WILDS and the MegaDetector boxes (CDLA-Permissive), DDR (CC BY-NC-SA 4.0), Caltech Camera Traps and Wellington Camera Traps via LILA (CDLA-Permissive).
The encoders are used frozen under their own licences.
