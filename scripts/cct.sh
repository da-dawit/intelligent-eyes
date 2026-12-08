#!/usr/bin/env bash
# The CCT-20 test (docs/cct_protocol.md), from the repo root once the features are cached.
#   bash scripts/cct.sh dev     the final flags on the scalar location only (half fits, half is scored), to check the code
#   bash scripts/cct.sh test    every run of the protocol on the test locations, 3 seeds, once
set -uo pipefail
export PYTHONPATH=$(pwd); PY=${PY:-python}; JOBS=${JOBS:-6}; THREADS=${THREADS:-8}; D=${EYES_DATA:-../data}; L=$D/logs; mkdir -p "$L"
FAMILIES=${FAMILIES:-"dinov2:dinov2l dinov3:dinov3l clip:clipl siglip2:siglip2so"}
BOXES="--held valid --crop-labels boxes --md $D/processed/cct/boxes.json --predictor preview --vote-shape none"
FINAL="$BOXES --calibrate --fusion gated --crop-effect none --balance 1 --memory"
MIDPOINT="$BOXES --fusion gated --crop-effect fit"
run() {   # run NAME GLANCE LOOK SEED FLAGS
    OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS "$PY" scripts/run_eval.py --dataset cct --encoder "$2" --look-encoder "$3" --seeds "$4" $5 ${EXTRA:-} \
        > "$L/cct_$1_$2_$3_s$4${EXTRA:+_fix}.log" 2>&1 && echo "ok   $1 $2 $3 $4" || echo "FAIL $1 $2 $3 $4"
}
export -f run; export PY L THREADS EXTRA
for p in $FAMILIES; do g=${p%%:*}; l=${p##*:}; for s in 0 1 2; do
    if [ "$1" = dev ]; then
        echo "dev|$g|$l|$s|$FINAL --dev"
    else
        echo "final|$g|$l|$s|$FINAL"
        echo "large|$l|$l|$s|$FINAL"
        echo "midpoint|$g|$g|$s|$MIDPOINT"
        echo "proposed|$g|$g|$s|--held valid"
    fi
done; done | tr '\n' '\0' | xargs -0 -n 1 -P "$JOBS" bash -c 'IFS="|" read -r n g l s f <<< "$1"; run "$n" "$g" "$l" "$s" "$f"' _      # -I is 255 bytes on macOS
echo "CCT $(echo "$1" | tr a-z A-Z) DONE"
