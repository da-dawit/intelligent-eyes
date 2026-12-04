#!/usr/bin/env bash
# The one test run of docs/final_protocol.md. Run from the repo root once every encoder is cached.
#   bash scripts/final_test.sh            final method, then the ablations (3 seeds each)
# One full evaluation needs up to 30 GB of RAM. JOBS is the number run at the same time.
set -uo pipefail
export PYTHONPATH=$(pwd); PY=${PY:-python}; JOBS=${JOBS:-7}; L=${EYES_DATA:-../data}/logs; mkdir -p "$L"
PAIRS=${PAIRS:-"dinov2:dinov2l dinov3:dinov3l clip:clipl siglip2:siglip2so"}
BASE="--crop-labels boxes --predictor preview --vote-shape none --calibrate"
FINAL="$BASE --fusion gated --crop-effect none --balance 1 --memory"
run() {   # run NAME GLANCE LOOK SEED FLAGS
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY scripts/run_eval.py --dataset iwildcam --encoder "$2" --look-encoder "$3" --seeds "$4" $5 \
        > "$L/test_$1_$2_$3_s$4.log" 2>&1 && echo "ok   $1 $2 $3 $4" || echo "FAIL $1 $2 $3 $4"
}
export -f run; export PY L
jobs() {
    for p in $PAIRS; do for s in 0 1 2; do g=${p%%:*}; l=${p##*:}
        echo "final|$g|$l|$s|$FINAL"
    done; done
    for p in $PAIRS; do for s in 0 1 2; do g=${p%%:*}; l=${p##*:}
        echo "no_sharp_eye|$g|$g|$s|$FINAL --quick"
        echo "no_balance|$g|$l|$s|$BASE --fusion gated --crop-effect none --memory --quick"
        echo "with_shared_error|$g|$l|$s|$BASE --fusion gated --crop-effect fit --balance 1 --memory --quick"
        echo "no_gate|$g|$l|$s|$BASE --fusion all --crop-effect none --balance 1 --memory --quick"
        echo "no_guess|$g|$l|$s|--crop-labels boxes --predictor ridge --vote-shape none --calibrate --fusion gated --crop-effect none --balance 1 --memory --quick"
        echo "no_empty_class|$g|$l|$s|--crop-labels clip --predictor ridge --calibrate --fusion all --crop-effect none --balance 1 --memory --quick"
    done; done
}
jobs | xargs -P "$JOBS" -d '\n' -I{} bash -c 'IFS="|" read -r n g l s f <<< "{}"; run "$n" "$g" "$l" "$s" "$f"'
echo "TEST DONE"
