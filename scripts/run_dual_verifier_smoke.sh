#!/usr/bin/env bash
# Conservative one-round end-to-end acceptance. No GPU work unless explicitly enabled.
set -euo pipefail
: "${DATA_DIR:?Set DATA_DIR to an immutable RunBugRun cohort}"
: "${INIT_ADAPTER:?Set INIT_ADAPTER to the pinned shared initial LoRA}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to a dedicated output directory}"
SEED=${SEED:-1701}
RUN_GPU_SMOKE=${RUN_GPU_SMOKE:-0}
if [[ "$RUN_GPU_SMOKE" != 0 && "$RUN_GPU_SMOKE" != 1 ]]; then
  echo 'RUN_GPU_SMOKE must be 0 or 1' >&2; exit 2
fi
args=(--data-dir "$DATA_DIR" --init-adapter "$INIT_ADAPTER" \
      --train-limit 4 --eval-limit 4 \
      --verifier-train-tests 8 --verifier-gate-tests 8 \
      --solver-feedback-tests 8 --min-per-class 4)
if [[ "$RUN_GPU_SMOKE" == 1 ]]; then
  args+=(--sandbox-smoke)
fi
python scripts/preflight_dual_verifier.py "${args[@]}"
if [[ "$RUN_GPU_SMOKE" != 1 ]]; then
  echo 'Cohort preflight complete; no GPU job launched (set RUN_GPU_SMOKE=1 explicitly).'
  exit 0
fi
mkdir -p "$OUTPUT_ROOT"
out="$OUTPUT_ROOT/dual-smoke-seed${SEED}-N4-R1"
if [[ -e "$out" ]]; then
  echo "Output already exists: $out" >&2; exit 3
fi
python scripts/run_dual_verifier_opsd.py \
  --data-dir "$DATA_DIR" --init-adapter "$INIT_ADAPTER" --output "$out" \
  --arm dual --seed "$SEED" --rounds 1 --train-limit 4 --eval-limit 4 \
  --rollouts 2 --verifier-proposals 2 --generate-batch 1 \
  --max-verifier-tokens 512 --missing-verifier skip
python scripts/summarize_dual_verifier_opsd.py \
  --runs "$out" --output "$OUTPUT_ROOT/dual-smoke-summary-seed${SEED}.json"
echo "Real one-round smoke completed: $out"
