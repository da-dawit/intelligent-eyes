#!/usr/bin/env bash
# The second DDR attempt (docs/ddr_protocol_2.md), from the repo root once its features are cached.
#   bash scripts/ddr2.sh dev     five halves of the validation photos, every variant, then the choice
#   bash scripts/ddr2.sh test    the chosen variant on the test photos, 3 seeds, once
set -uo pipefail
export PYTHONPATH=$(pwd); PY=${PY:-python}; JOBS=${JOBS:-16}; L=${EYES_DATA:-../data}/logs; mkdir -p "$L"
FAMILIES="dinov2:dinov2l dinov3:dinov3l clip:clipl siglip2:siglip2so"
run() {   # run GLANCE LOOK SEED FLAGS   (a finished run is not repeated)
    local tag="$1"; [ "$1" = "$2" ] || tag="$1_$2"; tag="$tag-val"; [ -n "$4" ] && tag="$tag-dev"
    [ -s "${EYES_RESULTS:-results}/ddr2/$tag/seed$3/clips.csv.gz" ] && { echo "had  $1 $2 $3 $4"; return; }
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" scripts/run_eval.py --dataset ddr2 --held valid --encoder "$1" --look-encoder "$2" --seeds "$3" $4 \
        > "$L/ddr2_run_$1_$2_s$3$([ -n "$4" ] && echo _dev).log" 2>&1 && echo "ok   $1 $2 $3 $4" || echo "FAIL $1 $2 $3 $4"
}
export -f run; export PY L
look() { [ "$2" = 224 ] && echo "$1" || echo "$1_z$2"; }          # name of the look features: encoder and input size
if [ "$1" = dev ]; then
    for p in $FAMILIES; do for e in ${p%%:*} ${p##*:}; do for z in 224 448 896; do for s in 0 1 2 3 4; do
        [ $e = ${p##*:} ] && [ $z = 896 ] && continue        # never encoded (docs/ddr_protocol_2.md, last section)
        [ -n "${PARTIAL:-}" ] && [ ! -e "$EYES_DATA/features/ddr2/$(look $e $z)/DONE" ] && continue      # only what is encoded so far
        echo "${p%%:*}|$(look $e $z)|$s|--dev --quick"
    done; done; done; done
else
    read -r eye z < <("$PY" -c "import json; from eyes import paths; c = json.load(open(paths.RESULTS / 'ddr2' / 'chosen.json')); print(c['eye'], c['size'])")
    for p in $FAMILIES; do [ "$eye" = small ] && e=${p%%:*} || e=${p##*:}; for s in 0 1 2; do
        echo "${p%%:*}|$(look $e $z)|$s|"
    done; done
fi | xargs -P "$JOBS" -d '\n' -I{} bash -c 'IFS="|" read -r g l s f <<< "{}"; run "$g" "$l" "$s" "$f"'
[ -n "${PARTIAL:-}" ] && { echo "partial runs finished"; exit 0; }
"$PY" scripts/summarize_ddr2.py "$1"
echo "DDR2 $(echo "$1" | tr a-z A-Z) DONE"
