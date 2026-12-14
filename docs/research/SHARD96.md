# SHARD on one RTX PRO 6000

This study keeps the four Rich64 feedback groups and 16 exact group coalitions. It has an independent output format. No GPU throughput, native RunBugRun scorer equivalence or improvement in repair accuracy has been established.

## Setup and launch

Use the repo root on Linux with working bubblewrap user namespaces, CUDA PyTorch with Blackwell support, the project's ML extras, and the pinned Qwen/Qwen2.5-Coder-7B-Instruct revision c03e6d358207e414f1eca0bb1891e29f1db0e242 already in the HF cache. The runner loads local weights only. CPU tests used Transformers 4.54.1 and PEFT 0.18.1. Use those versions for the Qwen cache API. Keep an existing compatible CUDA PyTorch installation.

```bash
python -m pip install -e '.[ml,test]' 'transformers==4.54.1' 'peft==0.18.1'
export CUDA_VISIBLE_DEVICES=0
export DATA=/path/to/frozen-rich64
export OUT=$PWD/outputs/shard96-v1
PYTHONPATH=src python -m pytest -q tests/test_shard96.py
bash scripts/run_shard96.sh "$DATA" "$OUT" bench 1701
bash scripts/run_shard96.sh "$DATA" "$OUT" pilot 1701
ARMS="original token_soft mass_matched" bash scripts/run_shard96.sh "$DATA" "$OUT" main 1701
```

DATA is the existing directory containing manifest.json, train_public_master64.jsonl, train_calibration.jsonl and eval_private.jsonl plus the other manifest files. Preserve the original frozen cohort. For a new cohort only, use the repo's prepare_t64_runbugrun_cohort.py with --db, --output and --eval-problems 199 and record its new hash. Do not pool different cohorts. For full replication run the following sequentially. The completed arms resume automatically.

```bash
for seed in 1701 1702 1703; do
  bash scripts/run_shard96.sh "$DATA" "$OUT" main "$seed" || exit 1
done
```

For a plan without GPU execution append --dry-run after the seed. To compare prefix reuse on the same hardware run the bench with a new output root and --no-prefix. To constrain memory try --budget 16384 --rows 16 --chunk 64. The default after model load is 32768 padded scoring tokens above 55 GiB free, 16384 above 28 GiB, else 4096. Scoring halves the row cap on multi-row CUDA OOM. A single oversize row, generation or training OOM still surfaces. Reduce --generate-batch to 4 for generation OOM and use a fresh root for changed settings. Generation uses HF generate with eight candidates by default. The code uses shared prefix caching in teacher scoring, not a vLLM backend.

## Protocol

- Bench uses 16 training instances for one round with token_soft and full. It omits evaluation. The full arm exercises KL when the selective arm abstains. Review round_0/summary.json for peak memory, rollout seconds, exposed CPU wait, scoring, backward/update times and actual steps. The training time projection excludes evaluation and is noisy. Inspect training.jsonl for per-source weight mass, gradient norm, active fraction, prefix length and retries.
- Pilot uses 64 training instances and 64 evaluation problems for five rounds. Main uses 512 training **instances** and 199 evaluation problems for five rounds. The plan separately reports distinct training problem IDs. Pilot and main overlap. Freeze hyperparameters before viewing held-out results. Do not select configurations on pilot test scores.
- The default is a shared BF16 base and a rank-16 LoRA with alpha 32, dropout zero. PRECISION=nf4 uses the repository's quantized loader. All arms within a comparison must use the same precision, seed and initialization. An optional --init-adapter PATH loads a common prior LoRA. Otherwise the seed initializes a fresh adapter. Each round snapshots the current student into an independent teacher adapter. Only student parameters enter fused AdamW with LR 1e-5, no weight decay, clip norm 1, optimizer reset each round. No teacher graph spans adapter switches.
- G=8, temperature 0.7, top-p 0.95, max response 256. Public 64 tests form four groups. C8 alone drives selection. A8 remains reserved and unused. Final evaluation uses greedy decoding at initialization and after round five. Public and calibration execution uses the existing isolated sandbox. Score calls with zero group advantage are omitted except for full. Only valid normalized candidates enter the objective.
- The original procedure selects the coalition. Each selected group's positive mean behavioral Shapley value is normalized over selected groups. These coefficients multiply token Shapley marginals computed on the **full** four-player game. Unselected groups can influence marginal contexts. No extra teacher queries. Hard weights multiply absolute candidate advantage by clip(sign(advantage) times shift / 0.15, 0, 1). Soft weights replace the clip by 1 + 0.75 tanh(sign(advantage) times shift / 0.15). The selected joint teacher still supplies the target. Full vocabulary reverse KL with an empty-feedback anchor of 0.02 is evaluated in token chunks using cached response hidden states. The original response-length denominator is preserved.
- original, soft, token and token_soft form the two-by-two ablation. mass_matched rescales token_soft to the original mean per-candidate token weight on its own batch. direct_max removes the Shapley eligibility restriction. random_subset reads the completed original run's per-round update masks, matches selected counts and source opportunities, and can still abstain on its own zero-credit candidates. full gives uniform weight to all tokens with all four groups. This is an internal full-feedback control, separate from official SDPO.
- Compare token_soft against original first. Look for a gain surviving mass matching. Report all seeds, fixes, regressions, paired intervals, exact McNemar and mean test pass. The launcher prints within-seed summaries, with percentage-point intervals by problem. These intervals do not measure between-seed variance. Do not treat repeated seeds as independent test problems.

## Recovery

Use a single writer per arm. Reissue the same command. The runner checks the saved plan, dataset and completed adapter hashes, and restarts any unfinished round from its preceding boundary. Each incomplete attempt remains under a separate .partial directory. Only the student LoRA is saved per round. No backbone, KV cache or vocabulary logits are written. Results are in OUT/STAGE/PRECISION/SEED/ARM. The final file is complete.json. To print a paired summary again use python scripts/summarize_shard96.py "$OUT/main/bf16/1701" original token_soft mass_matched.
