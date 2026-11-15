# Dual Recursive OPSD — execution readiness and acceptance gate (15 November 2026)

Research branch: `research/dual-recursive-verifier-opsd-20261114`.

**Status:** Additional CPU-only cohort preflight and opt-in one-round GPU smoke launcher prepared and locally tested as code. **No real RunBugRun cohort, bubblewrap, CUDA/BF16 or actual model was available in this session; no end-to-end performance result exists.** Do not interpret a sealed data manifest as official code-judge equivalence.

## Design being tested

Verifier generates a Python `verify(input_text, candidate_output) -> bool` from the task description and current Verifier LoRA. Its misclassifications on training-side anchored true/false examples are observed by its frozen privileged self-teacher; the unprivileged Verifier student matches its full token distribution using reverse KL. An independent input-disjoint gate admits a **sampled** verifier program for the Solver. The current Solver generates code from its own LoRA, obtains feedback from that admitted program, and reverse-KL distils a frozen feedback-conditioned Solver teacher into a student without feedback. Updated Verifier LoRA affects newly generated verifier code **from the next round**. No verifier→solver gradient passes through the generated checker itself.

## Stage 0 — local lock check (CPU, no generated code executed)

```bash
DATA_DIR=/ABS/locked-rich64-cohort \
INIT_ADAPTER=/ABS/seed1701-shared-initial-lora \
OUTPUT_ROOT=/ABS/dual-runs \
bash scripts/run_dual_verifier_smoke.sh
```

The new `scripts/preflight_dual_verifier.py` verifies the locked cohort's five file digests, record counts, exact train/calibration/audit source identifiers, distinct train/meta/test problem sets, test identity/input disjointness, and the requested Verifier training/gate/Solver-feedback partition sizes. `--init-adapter` checks only adapter config existence. It never downloads model weights, runs training or uses held-out labels to choose verifiers. The report explicitly says `runtime_unverified`.

## Stage 1 — real sandbox and GPU smoke, explicitly opted in

On a host with the **pinned Qwen2.5-Coder-7B-Instruct weights**, an **actual seeded LoRA initialization**, **Linux mandatory bubblewrap**, and **BF16 CUDA GPU**:

```bash
DATA_DIR=/ABS/locked-rich64-cohort \
INIT_ADAPTER=/ABS/seed1701-shared-initial-lora \
OUTPUT_ROOT=/ABS/dual-runs \
RUN_GPU_SMOKE=1 \
bash scripts/run_dual_verifier_smoke.sh
```

This first runs a real bubblewrap smoke for a harmless known program and a two-case generated-checker interface. Then it trains `dual` for **one round on four distinct problems**, two Solver rollouts and two Verifier proposals per task; the generated Verifier length budget is 512 tokens to allow nontrivial checkers. No six-arm matrix or long training is implicitly triggered. Output directories are never overwritten. A single-arm summary is saved on successful completion.

**Required acceptance evidence:** full model load, Verifier sampling, AST + bwrap enforcement, trusted-anchor mistakes, independent gate, verifier and Solver actual nonzero gradient/checkpoint saves, reload/eval, per-proposal source validity, gate admission, independently audited FPR/FNR, number of Solver updates using generated verifier vs skip/fallback, expected-vs-actual scorer comparison. Merely executing the script is not evidence of scientific improvement.

**Stop criteria:** zero generated verifier admission for most tasks, all Solver rollouts skipped, high verifier false-accept rate, suspicious rejection of valid alternate outputs, unstable GPU memory, or mismatch with the **official** RunBugRun output judge. For heterogeneous RunBugRun problems a general-purpose semantic verifier may be as hard as solving the task. If it fails, first evaluate a narrower task family; do not silently switch the main arm to the reference oracle.

## Stage 2 — predeclared experimental arms (only after Stage 1 succeeds)

Use the existing six-arm `scripts/run_dual_verifier_matrix.sh` with `DRY_RUN=1` by default; optionally use `RUN_ARMS='dual solver_regenerated_verifier solver_oracle_verdict'` to select arms, or set `DRY_RUN=0` explicitly after resource qualification. Preserve identical seeds, data identities, initial LoRA and evaluation units across arms. Final-test metrics must not be used to choose an evolved verifier or tune acceptance thresholds.

- `dual` vs `solver_regenerated_verifier`: isolates parameter-updated Verifier versus fresh proposals from frozen Verifier, but the on-policy Solver distributions may diverge later.
- `dual` vs `solver_oracle_verdict`: matches Solver feedback schema with local oracle verdicts, not answer strings.
- `verifier_only`: tests all proposed Verifier accuracy/coverage as the generator evolves, not just the selected survivors.
- `solver_fixed`: reference expected-output feedback; **information-different** and reported separately.
- `solver_static_verifier`: fixed generated code from the initial round.

**Mathematical caveat:** finite-sample checker accuracy ≠ formally verified reward. Both roles learn by token-distribution reverse KL; this is **not** the same as teacher correction SFT or GRPO. Whether actual feedback-conditioned teacher scores improve after a mistake is an empirical question, not a guarantee from the objective.

## Checks in current code change

The new standalone preflight module's seven synthetic-data unit tests passed with CPU-only Python. Shell scripts pass `bash -n`; the new Python module passes `py_compile`. The existing branch previously reported 26 targeted CPU tests and an unverified GPU status. Current work does not claim to have rerun those 26 tests against a locally cloned repo.
