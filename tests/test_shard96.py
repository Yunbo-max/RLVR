import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eesd.behavioral_shapley import _attribution, directional_token_weights
from eesd.shard96 import M, activate, backward_kl, credit, score, snapshot


def test_credit():
    x = np.random.default_rng(11).normal(size=(16, 13))
    np.testing.assert_allclose(M @ x, _attribution(x, method="shapley"), atol=1e-10)
    np.testing.assert_allclose((M @ x).sum(0), x[15] - x[0], atol=1e-10)
    scores = [x, -x[:, :7]]
    c = np.array([[1.0, 1.0], [1.0, 0.0]])
    old = directional_token_weights(scores, c, 3)
    for a, b in zip(old, credit(scores, c, 3, None, token=False, soft=False)):
        np.testing.assert_allclose(a, b)
    new = credit(scores, c, 3, [0.7, 0.3, 0, 0], token=True, soft=True, match=True)
    assert sum(map(np.mean, new)) == pytest.approx(sum(map(np.mean, old)))
    assert not np.allclose(old[0], new[0])
    assert not any(
        w.any() for w in credit(scores, c * 0, 3, [1, 1, 0, 0], token=True, soft=True)
    )


def test_kl():
    torch.manual_seed(5)
    head = torch.nn.Linear(7, 23, bias=False).requires_grad_(False)
    h, t, a = torch.randn(3, 11, 7)
    w = torch.rand(11)
    h = h.clone().requires_grad_()
    l = head(h).log_softmax(-1)
    expect = (
        w
        * (
            l.exp()
            * ((l - head(t).log_softmax(-1)) + 0.02 * (l - head(a).log_softmax(-1)))
        ).sum(-1)
    ).mean() / 8
    grad = torch.autograd.grad(expect, h)[0]
    loss = backward_kl(head, h, t, a, w, 0.02, 8, 3)
    torch.testing.assert_close(expect, loss)
    torch.testing.assert_close(grad, h.grad)


def test_qwen():
    peft = pytest.importorskip("peft")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(12)
    base = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=53,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
        )
    )
    model = peft.get_peft_model(
        base,
        peft.LoraConfig(
            task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"], r=2
        ),
    )
    snapshot(model)
    jobs = [
        (0, 0, [3] * 40 + [5, 8], [1, 2]),
        (1, 1, [3] * 40 + [7], [4, 7, 2, 5]),
        (0, 1, [3] * 40 + [8, 6, 3], [1, 2]),
    ]
    for prefix in [False, True]:
        result, _states, stats = score(model, jobs, 128, 3, 2, prefix)
        assert stats["prefix_tokens"] == (40 if prefix else 0)
        for i, m, ctx, y in jobs:
            with torch.no_grad():
                lp = (
                    model(torch.tensor([ctx + y]))
                    .logits[0, len(ctx) - 1 : -1]
                    .log_softmax(-1)
                )
                torch.testing.assert_close(
                    torch.tensor(result[i, m]), lp[torch.arange(len(y)), y]
                )
    activate(model, True)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.1)
    changed = score(model, jobs, 128, 3, 2)[0]
    assert not np.allclose(changed[0, 0], result[0, 0])
    activate(model, False)
    np.testing.assert_allclose(score(model, jobs, 128, 3, 2)[0][0, 0], result[0, 0])
    snapshot(model)
    np.testing.assert_allclose(score(model, jobs, 128, 3, 2)[0][0, 0], changed[0, 0])


def test_update(tmp_path, monkeypatch):
    from concurrent.futures import Future
    from pathlib import Path
    from types import SimpleNamespace

    peft = pytest.importorskip("peft")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_shard96 as runner

    torch.set_num_threads(1)
    torch.manual_seed(2)
    base = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=53,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
        )
    )
    model = peft.get_peft_model(
        base,
        peft.LoraConfig(
            task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"], r=2
        ),
    )
    snapshot(model)
    activate(model, True)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.001
    )
    a = SimpleNamespace(
        arm="full",
        budget=256,
        rows=4,
        chunk=5,
        no_prefix=False,
        seed=1,
        max_prompt_tokens=8192,
    )

    def prompt(tok, row, feedback=None):
        return [1] * 40 + [2 if not feedback else 3]

    monkeypatch.setattr(runner.legacy, "prompt_ids", prompt)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    public = [
        {
            "id": str(i),
            "expected": "0",
            "input": str(i),
            "actual": "0",
            "stderr": "",
            "outcome": "PASS",
        }
        for i in range(64)
    ]
    row = {"source_id": "test", "public_tests": public}

    def item(q):
        futures = [Future(), Future()]
        for f, v in zip(futures, [0, q]):
            f.set_result((public, [v] * 8))
        return row, [([4, 3], "a"), ([5, 1, 2], "b")], futures, 0.0

    assert runner.update(model, None, opt, item(0), a, 0, None)["step"]
    a.arm = "token_soft"
    assert (
        runner.update(model, None, opt, item(0), a, 0, None)["skip"] == "zero_advantage"
    )
    assert runner.update(model, None, opt, item(1), a, 0, None)["teacher_rows"] == 32
    activate(model, True)
    model.save_pretrained(
        tmp_path, selected_adapters=["default"], save_embedding_layers=False
    )
    assert (tmp_path / "adapter_model.safetensors").exists()
    assert not (tmp_path / "snapshot").exists()


def test_summary(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from summarize_shard96 import paired

    def data(y):
        return {
            "rows": [
                {
                    "problem_id": i,
                    "source_id": str(i),
                    "total_tests": 1,
                    "passes": v,
                    "all_pass": bool(v),
                }
                for i, v in enumerate(y)
            ]
        }

    out = paired(data([0, 0, 0, 1]), data([1, 1, 1, 1]))
    assert out["new"] == 3 and out["regressed"] == 0 and out["mcnemar_exact_p"] == 0.25
    assert out["delta_pp"] == [75.0, 75.0]
    with pytest.raises(ValueError):
        paired(data([1]), data([0, 1]))
