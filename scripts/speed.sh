#!/usr/bin/env bash
# The speed-limit test (docs/speed_protocol.md), from the repo root once the features are cached.
#   bash scripts/speed.sh dev     the final flags on training sequences only, to check that the code runs
#   bash scripts/speed.sh test    every run of the protocol on the test photos, 3 seeds, once
set -uo pipefail
export PYTHONPATH=$(pwd); PY=${PY:-python}; JOBS=${JOBS:-4}; D=${EYES_DATA:-../data}; L=$D/logs; mkdir -p "$L"
FAMILIES="dinov2:dinov2l dinov3:dinov3l clip:clipl siglip2:siglip2so"
BOXES="--crop-labels boxes --md $D/processed/speed/boxes.json --predictor preview --vote-shape none"
FINAL="$BOXES --calibrate --fusion gated --crop-effect none --balance 1"
MIDPOINT="$BOXES --fusion gated --crop-effect fit"
run() {   # run NAME GLANCE LOOK SEED FLAGS
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" scripts/run_eval.py --dataset speed --encoder "$2" --look-encoder "$3" --seeds "$4" $5 ${EXTRA:-} \
        > "$L/speed_$1_$2_$3_s$4${EXTRA:+_fix}.log" 2>&1 && echo "ok   $1 $2 $3 $4" || echo "FAIL $1 $2 $3 $4"
}
export -f run; export PY L EXTRA
for p in $FAMILIES; do g=${p%%:*}; l=${p##*:}; for s in 0 1 2; do
    if [ "$1" = dev ]; then
        echo "dev|$g|$l|$s|$FINAL --dev"
    else
        echo "proposed|$g|$g|$s|"
        echo "midpoint|$g|$g|$s|$MIDPOINT"
        echo "final|$g|$l|$s|$FINAL"
        echo "large|$l|$l|$s|$FINAL"
    fi
done; done | xargs -P "$JOBS" -I{} bash -c 'IFS="|" read -r n g l s f <<< "{}"; run "$n" "$g" "$l" "$s" "$f"'
"$PY" scripts/summarize_speed.py $([ "$1" = dev ] && echo --dev)
echo "SPEED $(echo "$1" | tr a-z A-Z) DONE"
