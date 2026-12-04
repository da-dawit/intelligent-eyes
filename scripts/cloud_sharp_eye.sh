#!/usr/bin/env bash
# Small eye for the glance, sharp eye for the looks, on one rented GPU. Run from the repo root.
#   bash scripts/cloud_sharp_eye.sh encode    data, then every encoder
#   bash scripts/cloud_sharp_eye.sh dev       every pair on held-out training cameras, 5 camera splits
#   bash scripts/cloud_sharp_eye.sh test "dinov2:dinov2g clip:clipl"    the chosen pairs, once, on the test cameras
# The DINOv3 weights are gated, so they are copied in and the machine needs no access token.
# One evaluation needs up to 30 GB of RAM, so the number of parallel runs follows from the RAM.
set -uo pipefail
export EYES_DATA=${EYES_DATA:-/workspace/data} PYTHONPATH=$(pwd)
PY=${PY:-python}; D=$EYES_DATA; mkdir -p "$D/logs" "$D/raw"
SMALL="dinov2 clip siglip2 dinov3"
SHARP=${SHARP:-"dinov2l dinov2g siglip2so clipl dinov3l dinov3h"}
PAIRS_DEV=${PAIRS:-"dinov2:dinov2 dinov3:dinov3 clip:clip siglip2:siglip2
           dinov2:dinov2l dinov2:dinov2g dinov3:dinov3l dinov3:dinov3h siglip2:siglip2so clip:clipl
           dinov2:dinov3h dinov3:dinov2g clip:dinov2g siglip2:dinov2g
           dinov2l:dinov2l dinov2g:dinov2g dinov3l:dinov3l dinov3h:dinov3h siglip2so:siglip2so clipl:clipl"}
FLAGS="--crop-labels boxes --predictor preview --vote-shape none --fusion gated --crop-effect fit"
step() { echo "[$(date +%H:%M:%S)] $*"; }
ram=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
JOBS=${JOBS:-$(( ram / 30 < 1 ? 1 : ram / 30 ))}
[ "$JOBS" -gt $(( $(nproc) / 4 )) ] && JOBS=$(( $(nproc) / 4 ))
[ "$JOBS" -lt 1 ] && JOBS=1

run_pairs() {        # run_pairs "PAIRS" "SEEDS" "EXTRA FLAGS" LOGPREFIX
    for p in $1; do for s in $2; do echo "${p%%:*} ${p##*:} $s"; done; done |
        xargs -P "$JOBS" -n 3 bash -c 'OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '"$PY"' scripts/run_eval.py --dataset iwildcam \
            --encoder $0 --look-encoder $1 --seeds $2 '"$FLAGS $3"' > '"$D/logs/$4"'_$0_$1_s$2.log 2>&1 \
            && echo "ok   $0 -> $1 seed $2" || echo "FAIL $0 -> $1 seed $2"'
}

case "${1:-}" in
encode)
    if [ ! -d "$D/raw/iwildcam_v2.0/train" ]; then
        step "download iWildCam (12 GB)"
        $PY scripts/download.py https://huggingface.co/datasets/pangwei/wilds-iwildcam/resolve/78b5e7d858adb01cb5661c7b5f8666a4e91be2cb/iwildcam_v2.0.tar.gz \
            "$D/raw/iwildcam_v2.0.tar.gz" --sha256 05c872f46eee44315f79bc90f4098c69ae3799a2b95116db02292ea1b4e370d2 || exit 1
        mkdir -p "$D/raw/iwildcam_v2.0" && tar xzf "$D/raw/iwildcam_v2.0.tar.gz" -C "$D/raw/iwildcam_v2.0" && rm "$D/raw/iwildcam_v2.0.tar.gz"
    fi
    [ -f "$D/raw/iwildcam_mdv4/iwildcam2022_mdv4_detections.json" ] || $PY scripts/fetch_boxes.py --out "$D/raw/iwildcam_mdv4" || exit 1
    A="--frames $D/processed/iwildcam/frames.csv --images $D/raw/iwildcam_v2.0 --out-root $D/features/iwildcam --workers ${WORKERS:-24}"
    step "encode the small eyes: $SMALL"
    $PY scripts/cache_features.py $A --encoders $SMALL --hires --batch "${BATCH:-64}" > "$D/logs/cache_small.log" 2>&1 || { tail -20 "$D/logs/cache_small.log"; exit 1; }
    for e in $SMALL; do touch "$D/features/iwildcam/$e/DONE"; done
    for e in $SHARP; do          # one at a time, so a smaller GPU is enough and a failure costs one encoder
        step "encode the sharp eye $e"
        $PY scripts/cache_features.py $A --encoders "$e" --batch "${BATCH_SHARP:-32}" > "$D/logs/cache_$e.log" 2>&1 \
            && touch "$D/features/iwildcam/$e/DONE" || { step "FAILED $e"; tail -5 "$D/logs/cache_$e.log"; }
    done
    step "ENCODE DONE"; du -sh "$D"/features/iwildcam/* ;;
dev)
    step "dev cameras, $JOBS runs at a time ($ram GB RAM)"; run_pairs "$PAIRS_DEV" "0 1 2 3 4" "--dev --quick" dev; step "DEV DONE" ;;
test)
    step "test cameras, $JOBS runs at a time"; run_pairs "$2" "0 1 2" "" test; step "TEST DONE" ;;
*)  echo "usage: $0 encode | dev | test \"GLANCE:LOOK ...\""; exit 1 ;;
esac
