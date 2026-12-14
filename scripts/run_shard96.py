"""Single-GPU SHARD, independent of archived runs. Run with PYTHONPATH=src."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter as clock
from uuid import uuid4

import numpy as np
import run_t64_grouped_five_round as rich
import torch

from eesd.shard96 import activate, backward_kl, credit, hidden, score, snapshot

previous = rich.previous
legacy = previous.legacy
ARMS = (
    "original",
    "soft",
    "token",
    "token_soft",
    "mass_matched",
    "direct_max",
    "random_subset",
    "full",
)
# training instances, held-out problems, recursive rounds
STAGES = {"bench": (16, 0, 1), "pilot": (64, 64, 5), "main": (512, 199, 5)}


def execute(code, public, probes):
    return rich._safe_feedback(code, public), rich.audit_vector(code, probes)


def pipeline(model, tok, rows, cal, a, r, pool, reference):
    # One-source lookahead. Spawn avoids forking a CUDA process for sandbox work.
    pending = None
    for row in rows:
        sid = row["source_id"]
        if reference is not None and not reference[sid]:
            continue
        activate(model, False)
        start = clock()
        samples = legacy._sample_rollouts(model, tok, row, a, r)
        clean = []
        for _, code in samples:
            ids = previous._normalized_ids(tok, code, a.max_new_tokens)
            if ids and len(code) <= 16000:
                clean.append((ids, code))
        elapsed = clock() - start
        jobs = [
            pool.submit(
                execute, code, row["public_tests"], cal[sid]["calibration_tests"]
            )
            for _, code in clean
        ]
        if pending is not None:
            yield pending
        pending = (row, clean, jobs, elapsed)
    if pending is not None:
        yield pending


def update(model, tok, opt, item, a, r, ref):
    row, clean, futures, gen_time = item
    sid = row["source_id"]
    log = {
        "source_id": sid,
        "round": r,
        "step": False,
        "selected_mask": 0,
        "rollout_s": gen_time,
        "candidates": len(clean),
        "response_tokens": sum(len(t) for t, _ in clean),
        "candidate_sha": [hashlib.sha256(c.encode()).hexdigest() for _, c in clean],
    }
    start = clock()
    results = [f.result() for f in futures]
    log["cpu_wait_s"] = clock() - start
    if len(clean) < 2:
        return dict(log, skip="too_few_candidates")
    public, cal = zip(*results)
    cal = np.asarray(cal, dtype=np.float64)
    log["cal_pass"] = cal.mean(1).tolist()
    full = a.arm == "full"
    if not full and np.ptp(cal.sum(1)) == 0:
        return dict(log, skip="zero_advantage")
    group = rich.form_groups(
        row["public_tests"], list(public), groups=4, seed=a.seed, source_id=sid
    )
    prompts = [
        rich.compact_candidate_groups(group, p, per_group_chars=440) for p in public
    ]
    masks = (0, 15) if full else range(16)
    jobs = []
    for i, ((ids, _), fb) in enumerate(zip(clean, prompts)):
        for mask in masks:
            ctx = legacy.prompt_ids(
                tok, row, [v for j, v in enumerate(fb) if mask & (1 << j)] or None
            )
            if len(ctx) > a.max_prompt_tokens:
                raise ValueError("oversize feedback prompt")
            jobs.append((i, mask, ctx, ids))
    activate(model, False)
    start = clock()
    lp, states, stats = score(
        model, jobs, a.budget, a.rows, a.chunk, not a.no_prefix, not full
    )
    log.update(stats, teacher_rows=len(jobs), score_s=clock() - start)
    if full:
        mask = 15
        weights = [np.ones(len(t), dtype=np.float32) for t, _ in clean]
    else:
        scores = [
            np.stack([lp[i, m] for m in masks]).astype(np.float64)
            for i in range(len(clean))
        ]
        method = a.arm if a.arm in ("direct_max", "random_subset") else "shapley"
        choice = rich.selection_from_arm(
            method,
            scores,
            cal,
            round_index=r,
            source_id=sid,
            seed=a.seed,
            reference_mask=None if ref is None else ref[sid],
        )
        mask = choice.mask
        log.update(phi=choice.phi, reason=choice.rule, criterion=choice.j_calibration)
        if not mask:
            return dict(log, skip="abstain")
        weights = credit(
            scores,
            cal,
            mask,
            choice.phi,
            token=a.arm in ("token", "token_soft", "mass_matched"),
            soft=a.arm in ("soft", "token_soft", "mass_matched"),
            match=a.arm == "mass_matched",
        )
    log.update(
        weight_mean=float(np.mean([x.mean() for x in weights])),
        active_fraction=float((np.concatenate(weights) > 0).mean()),
        selected_mask=mask,
    )
    if sum(float(x.sum()) for x in weights) <= 1e-9:
        return dict(log, skip="no_token_credit")
    activate(model, True)
    start = clock()
    opt.zero_grad(set_to_none=True)
    loss = torch.zeros((), device=model.device)
    context = legacy.prompt_ids(tok, row)
    for i, ((ids, _), w) in enumerate(zip(clean, weights)):
        if not w.any():
            continue
        inputs = torch.tensor([context + ids], device=model.device)
        h = hidden(model, inputs, use_cache=False).last_hidden_state[
            0, len(context) - 1 : -1
        ]
        loss += backward_kl(
            model.get_output_embeddings(),
            h,
            states[i, mask],
            states[i, 0],
            w,
            0.02,
            len(clean),
            a.chunk,
        )
    norm = torch.nn.utils.clip_grad_norm_(
        opt.param_groups[0]["params"], 1.0, error_if_nonfinite=True
    )
    log.update(loss=float(loss), grad_norm=float(norm))
    if norm <= 1e-10:
        return dict(log, skip="zero_gradient")
    opt.step()
    torch.cuda.synchronize()
    return dict(log, step=True, train_s=clock() - start)


def load_model(a, adapter):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if a.precision == "nf4":
        _, tok, attach = legacy._models(a)
        model = attach(adapter, trainable=True)
        model.gradient_checkpointing_disable()
    else:
        kw = {"revision": legacy.MODEL_REVISION, "local_files_only": True}
        tok = AutoTokenizer.from_pretrained(legacy.MODEL_ID, **kw)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            legacy.MODEL_ID,
            **kw,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
        )
        if adapter is None:
            model = get_peft_model(
                base,
                LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.0,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=[
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                ),
            )
        else:
            model = PeftModel.from_pretrained(
                base, str(adapter), is_trainable=True, local_files_only=True
            )
    if any(p.requires_grad for p in model.get_output_embeddings().parameters()):
        raise ValueError("requires a frozen output projection")
    return model, tok


def train_round(model, tok, rows, cal, a, r, folder, pool):
    ref = None
    if a.arm == "random_subset":
        path = a.output.parent / "original" / f"round_{r}" / "training.jsonl"
        ref = {
            x["source_id"]: x["selected_mask"] if x["step"] else 0
            for x in map(json.loads, path.read_text().splitlines())
        }
        if set(ref) != {x["source_id"] for x in rows}:
            raise ValueError("reference source mismatch")
    activate(model, True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0, fused=True)
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    records = {}
    with (folder / "training.jsonl").open("x") as f:
        for item in pipeline(model, tok, rows, cal, a, r, pool, ref):
            rec = update(model, tok, opt, item, a, r, ref)
            records[rec["source_id"]] = rec
            print(json.dumps(rec), file=f, flush=True)
            if len(records) % 8 == 0:
                print(
                    a.arm,
                    r,
                    len(records),
                    round(clock() - start, 2),
                    "seconds",
                    flush=True,
                )
        for row in rows:
            sid = row["source_id"]
            if sid not in records:
                print(
                    json.dumps(
                        {
                            "source_id": sid,
                            "step": False,
                            "selected_mask": 0,
                            "skip": "reference_abstained",
                        }
                    ),
                    file=f,
                )
    activate(model, True)
    model.save_pretrained(
        folder / "adapter", selected_adapters=["default"], save_embedding_layers=False
    )
    seconds = clock() - start
    stats = {
        k: sum(rec.get(k, 0) for rec in records.values())
        for k in (
            "rollout_s",
            "cpu_wait_s",
            "score_s",
            "train_s",
            "teacher_rows",
            "response_tokens",
            "oom_retries",
            "step",
        )
    }
    stats.update(
        wall_s=seconds,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        zero_advantage=sum(
            rec.get("skip") == "zero_advantage" for rec in records.values()
        ),
        adapter_digest=previous._digest_adapter(folder / "adapter"),
    )
    if a.stage == "bench":
        stats["rough_512x5_training_hours_excluding_eval"] = (
            seconds * 512 * 5 / len(rows) / 3600
        )
    rich._save(folder / "summary.json", stats)
    print(json.dumps(stats), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--init-adapter", type=Path)
    p.add_argument("--stage", choices=STAGES, default="bench")
    p.add_argument("--arm", choices=ARMS, default="token_soft")
    p.add_argument("--precision", choices=["bf16", "nf4"], default="bf16")
    p.add_argument("--seed", type=int, default=1701)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--rows", type=int, default=32)
    p.add_argument("--budget", type=int, default=0, help="padded token budget, 0 auto")
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--no-prefix", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--generate-batch", type=int, choices=[1, 2, 4, 8], default=8)
    p.set_defaults(
        rollouts=8,
        max_new_tokens=256,
        max_prompt_tokens=8192,
        temperature=0.7,
        model_config=rich.ROOT / "configs/models/qwen25_7b.yaml",
    )
    a = p.parse_args()
    if min(a.rows, a.workers, a.chunk) < 1 or a.budget < 0:
        p.error("invalid compute limits")
    legacy._require_model_config(a.model_config)
    n, e, rounds = STAGES[a.stage]
    rows, ev, cal, manifest = rich._load_data(a.data_dir, n, max(1, e))
    if manifest["calibration_tests"] != 8 or manifest["reserved_audit_tests"] != 8:
        raise ValueError("expected C8/A8")
    if len({x["problem_id"] for x in ev}) != len(ev):
        raise ValueError("duplicate evaluation problems")
    a.output = a.root / a.stage / a.precision / str(a.seed) / a.arm
    plan = {
        "schema": "shard96-v1",
        "model": legacy.MODEL_ID,
        "revision": legacy.MODEL_REVISION,
        "stage": a.stage,
        "precision": a.precision,
        "seed": a.seed,
        "train_instances": n,
        "train_problems": len({x["problem_id"] for x in rows}),
        "evaluation": e,
        "rounds": rounds,
        "rollouts": 8,
        "generate_batch": a.generate_batch,
        "chunk": a.chunk,
        "rows": a.rows,
        "budget": a.budget,
        "workers": a.workers,
        "prefix": not a.no_prefix,
        "manifest_sha": rich._sha(a.data_dir / "manifest.json"),
        "init": previous._digest_adapter(a.init_adapter)
        if a.init_adapter
        else "seeded",
        "code": [
            rich._sha(Path(__file__)),
            rich._sha(rich.ROOT / "src/eesd/shard96.py"),
        ],
    }
    if a.dry_run:
        print(json.dumps(dict(plan, arm=a.arm)))
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required")
    if rich.run_test("print(47)", {"input": "", "expected": "47"}).status != "PASS":
        raise RuntimeError("strict sandbox unavailable")
    out = a.output
    if a.arm == "random_subset":
        original = out.parent / "original"
        if (
            json.loads((original / "plan.json").read_text())
            != dict(plan, arm="original")
            or not (original / "complete.json").exists()
        ):
            raise ValueError("need matching complete original")
    plan["arm"] = a.arm
    out.mkdir(parents=True, exist_ok=True)
    if (out / "plan.json").exists():
        if json.loads((out / "plan.json").read_text()) != plan:
            raise ValueError("different run identity, choose another root")
    else:
        rich._save(out / "plan.json", plan)
    adapter = a.init_adapter
    first = 0
    while (out / f"round_{first}").is_dir():
        folder = out / f"round_{first}"
        adapter = folder / "adapter"
        if (
            previous._digest_adapter(adapter)
            != json.loads((folder / "summary.json").read_text())["adapter_digest"]
        ):
            raise ValueError("adapter checksum mismatch")
        first += 1
    if (out / "complete.json").exists():
        print("already complete", out)
        return
    torch.manual_seed(a.seed)
    model, tok = load_model(a, adapter)
    snapshot(model)
    free, total = torch.cuda.mem_get_info()
    if not a.budget:
        a.budget = (
            32768 if free >= 55 * 2**30 else 16384 if free >= 28 * 2**30 else 4096
        )
    gpu = {
        "name": torch.cuda.get_device_name(),
        "free_gib": free / 2**30,
        "total_gib": total / 2**30,
        "budget": a.budget,
    }
    print(gpu, flush=True)
    if e and not (out / "frozen.json").exists():
        rich._save(out / "frozen.json", previous._evaluate(model, tok, ev, a, 0))
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
        for r in range(first, rounds):
            folder = out / f".partial_{r}_{uuid4().hex}"
            folder.mkdir()
            rich._save(folder / "device.json", gpu)
            train_round(model, tok, rows, cal, a, r, folder, pool)
            folder.rename(out / f"round_{r}")
            snapshot(model)
    final = (
        previous._evaluate(model, tok, ev, a, rounds) if e else {"benchmark_only": True}
    )
    temp = out / f".final_{uuid4().hex}"
    rich._save(temp, final)
    temp.rename(out / "complete.json")
    print(out, final.get("pass_at_1"), final.get("mean_test_pass_fraction"))


if __name__ == "__main__":
    main()
