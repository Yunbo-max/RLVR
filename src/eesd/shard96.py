"""Rich64 token credit and response-only scoring. Frozen lm_head required."""

from copy import deepcopy
from math import comb

import numpy as np
import torch
import torch.nn.functional as F


def matrix():
    m = np.zeros((4, 16))
    for j in range(4):
        for s in range(16):
            if not s & (1 << j):
                w = 1 / (4 * comb(3, s.bit_count()))
                m[j, s] = -w
                m[j, s | (1 << j)] = w
    return m


M = matrix()


def credit(scores, cal, mask, phi, *, token, soft, match=False, tau=0.15, lam=0.75):
    """Full four-player marginals. Selected players get positive behavioral weights."""
    a = cal.mean(1) - cal.mean()
    if not mask:
        return [np.zeros(x.shape[1], np.float32) for x in scores]
    if token:
        alpha = np.array(
            [max(0.0, v) if mask & (1 << j) else 0.0 for j, v in enumerate(phi)]
        )
        if not alpha.sum() > 0:
            raise ValueError("No positive selected Shapley player")
        coeff = (alpha / alpha.sum()) @ M
    out = []
    for adv, x in zip(a, scores):
        d = coeff @ x if token else x[mask] - x[0]
        z = np.sign(adv) * d / tau
        w = abs(adv) * (1 + lam * np.tanh(z) if soft else np.clip(z, 0, 1))
        out.append(w)
    if match:
        # Match mean_i mean_t w_it on this same group, with the same selected mask.
        original = credit(scores, cal, mask, phi, token=False, soft=False, tau=tau)
        mass = lambda ws: sum(float(w.mean()) for w in ws)
        scale = mass(original) / max(mass(out), 1e-30)
        out = [w * scale for w in out]
    return [w.astype(np.float32) for w in out]


def activate(model, student):
    model.set_adapter("default" if student else "snapshot")
    model.train(student)


def snapshot(model):
    """Refresh only at round boundaries. No adapter swap during a live autograd graph."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    if "snapshot" not in model.peft_config:
        model.add_adapter("snapshot", deepcopy(model.peft_config["default"]))
    state = get_peft_model_state_dict(
        model, adapter_name="default", save_embedding_layers=False
    )
    set_peft_model_state_dict(model, state, adapter_name="snapshot")
    activate(model, False)


def hidden(model, ids, attention=None, **kwargs):
    return model.get_base_model().model(
        input_ids=ids, attention_mask=attention, **kwargs
    )


@torch.no_grad()
def score(model, jobs, length_budget, rows, chunk, prefix=True, need_logp=True):
    """Jobs are (candidate,mask,context IDs,response IDs). Cache tiny response states for KL."""
    head = model.get_output_embeddings()
    device = model.device
    jobs = sorted(jobs, key=lambda x: len(x[2]) + len(x[3]))
    common = 0
    cache = None
    if prefix and len(jobs) > 1:
        for col in zip(*(j[2][:-1] for j in jobs)):
            if len(set(col)) > 1:
                break
            common += 1
        if common >= 32:
            cache = hidden(
                model,
                torch.tensor([jobs[0][2][:common]], device=device),
                use_cache=True,
            ).past_key_values
        else:
            common = 0
    results = {}
    states = {}
    start = 0
    batches = 0
    retries = 0

    def forward(batch):
        seq = [ctx[common:] + ids for _, _, ctx, ids in batch]
        width = max(map(len, seq))
        ids = torch.tensor([s + [0] * (width - len(s)) for s in seq], device=device)
        lens = torch.tensor([len(s) + common for s in seq], device=device)
        attn = (
            torch.arange(width + common, device=device)[None, :] < lens[:, None]
        ).long()
        kv = None
        if cache is not None:
            kv = deepcopy(cache)
            kv.batch_repeat_interleave(len(batch))
        h = hidden(
            model, ids, attn, past_key_values=kv, use_cache=kv is not None
        ).last_hidden_state
        parts = []
        for k, (_, _, ctx, t) in enumerate(batch):
            offset = len(ctx) - common - 1
            parts.append(h[k, offset : offset + len(t)].clone())
        if not need_logp:
            return parts, [None] * len(batch)
        targets = torch.tensor([v for *_, t in batch for v in t], device=device)
        lp = torch.cat(
            [
                -F.cross_entropy(head(x).float(), y, reduction="none")
                for x, y in zip(torch.cat(parts).split(chunk), targets.split(chunk))
            ]
        )
        return parts, np.split(
            lp.cpu().numpy(), np.cumsum([len(t) for *_, t in batch])[:-1]
        )

    while start < len(jobs):
        n = 1
        while n < rows and start + n < len(jobs):
            _, _, ctx, t = jobs[start + n]
            if (n + 1) * (len(ctx) + len(t)) > length_budget:
                break
            n += 1
        batch = jobs[start : start + n]
        try:
            hs, values = forward(batch)
        except torch.cuda.OutOfMemoryError:
            if n == 1:
                raise
            rows = n // 2
            retries += 1
        else:
            for (i, m, _, _), h, v in zip(batch, hs, values):
                states[i, m] = h
                results[i, m] = v
            start += n
            batches += 1
            continue
        torch.cuda.empty_cache()
    return (
        results,
        states,
        {"prefix_tokens": common, "score_batches": batches, "oom_retries": retries},
    )


def backward_kl(head, h, teacher, anchor, w, beta, group_size, chunk):
    """Exact vocabulary KL. Stream dL/dH, then backprop through the decoder once."""
    if any(p.requires_grad for p in head.parameters()):
        raise ValueError("lm_head must be frozen")
    if not (len(h) == len(teacher) == len(anchor) == len(w)):
        raise ValueError("misaligned responses")
    leaf = h.detach().requires_grad_()
    weights = torch.as_tensor(w, device=h.device, dtype=torch.float32)
    loss = torch.zeros((), device=h.device)
    for x, t, o, wt in zip(
        leaf.split(chunk),
        teacher.split(chunk),
        anchor.split(chunk),
        weights.split(chunk),
    ):
        with torch.no_grad():
            q = F.log_softmax(head(t).float(), -1)
            old = F.log_softmax(head(o).float(), -1)
        lp = F.log_softmax(head(x).float(), -1)
        kl = (lp.exp() * ((lp - q) + beta * (lp - old))).sum(-1)
        term = (wt * kl).sum() / (len(h) * group_size)
        term.backward()
        loss += term.detach()
    if not torch.isfinite(loss):
        raise FloatingPointError("invalid KL")
    h.backward(leaf.grad)
    return loss
