#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# < 2 )); then
 echo "Usage: bash scripts/run_shard96.sh DATA_DIR OUTPUT_ROOT [bench|pilot|main] [seed] [runner options]" >&2
 exit 2
fi
data=$1
root=$2
stage=${3:-bench}
seed=${4:-1701}
precision=${PRECISION:-bf16}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
case $stage in
 bench) defaults='token_soft full' ;;
 pilot|main) defaults='original token_soft mass_matched soft token direct_max random_subset full' ;;
 *) exit 2 ;;
esac
read -r -a arms <<< "${ARMS:-$defaults}"
for arm in "${arms[@]}"; do
 python scripts/run_shard96.py --data-dir "$data" --root "$root" --stage "$stage" --seed "$seed" --arm "$arm" --precision "$precision" "${@:5}"
done
if [[ "$stage" != bench && " $* " != *" --dry-run "* ]]; then
 python scripts/summarize_shard96.py "$root/$stage/$precision/$seed" "${arms[@]}"
fi
