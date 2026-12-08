#!/usr/bin/env bash
# The Wellington Camera Traps test (docs/wellington_protocol.md), from the repo root once the features are cached.
#   bash scripts/wellington.sh dev     the final flags on another 10% of the training locations, to check the code
#   bash scripts/wellington.sh test    every run of the protocol on the test locations, 3 seeds, once
# Every run has the vote fix (docs/vote_fix.md). The final method also runs once without it, for comparison.
set -uo pipefail
export PYTHONPATH=$(pwd); PY=${PY:-python}; JOBS=${JOBS:-6}; THREADS=${THREADS:-8}; D=${EYES_DATA:-../data}; L=$D/logs; mkdir -p "$L"
FAMILIES=${FAMILIES:-"dinov2:dinov2l dinov3:dinov3l clip:clipl siglip2:siglip2so"}
FIX="--vote-prior tempered"
BOXES="--crop-labels boxes --md $D/processed/wellington/boxes.json --predictor preview --vote-shape none"
FINAL="$BOXES --calibrate --fusion gated --crop-effect none --balance 1 --memory"
MIDPOINT="$BOXES --fusion gated --crop-effect fit"
run() {   # run NAME GLANCE LOOK SEED FLAGS
    OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS "$PY" scripts/run_eval.py --dataset wellington --encoder "$2" --look-encoder "$3" --seeds "$4" $5 \
        > "$L/wellington_$1_$2_$3_s$4.log" 2>&1 && echo "ok   $1 $2 $3 $4" || echo "FAIL $1 $2 $3 $4"
}
export -f run; export PY L THREADS
for p in $FAMILIES; do g=${p%%:*}; l=${p##*:}; for s in 0 1 2; do
    if [ "$1" = dev ]; then
        echo "dev|$g|$l|$s|$FINAL $FIX --dev"
    else
        echo "final|$g|$l|$s|$FINAL $FIX"
        echo "unfixed|$g|$l|$s|$FINAL"
        echo "large|$l|$l|$s|$FINAL $FIX"
        echo "midpoint|$g|$g|$s|$MIDPOINT $FIX"
        echo "proposed|$g|$g|$s|$FIX"
    fi
done; done | tr '\n' '\0' | xargs -0 -n 1 -P "$JOBS" bash -c 'IFS="|" read -r n g l s f <<< "$1"; run "$n" "$g" "$l" "$s" "$f"' _
if [ "$1" = test ]; then                     # the plain glance, the same glance heads with the frames averaged
    for p in $FAMILIES; do "$PY" scripts/plain_glance.py --dataset wellington --held train --encoder ${p%%:*} --look-encoder ${p##*:} \
        >> "$L/wellington_plain.log" 2>&1 && echo "ok   plain ${p%%:*}" || echo "FAIL plain ${p%%:*}"; done
fi
"$PY" scripts/summarize_cct.py --dataset wellington --fixed $([ "$1" = dev ] && echo --dev) > /dev/null
echo "WELLINGTON $(echo "$1" | tr a-z A-Z) DONE"
