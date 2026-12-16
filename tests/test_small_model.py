"""Tiny random Qwen3: exercises rollout, training forward, backward, alignment."""

from __future__ import annotations

import pytest
import torch

from forge_rl.engine import Engine
from forge_rl.grpo import cispo_loss
from forge_rl.model import Qwen3Config, Qwen3Model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _model():
    cfg = Qwen3Config(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=1024,
        tie_word_embeddings=True,
    )
    return Qwen3Model(cfg, rope_max_pos=64).cuda().eval()


def _run(mode):
    torch.manual_seed(0)
    model = _model()
    eng = Engine(model, mode, 64, [1023], 0, torch.device("cuda"))
    prompts = [
        torch.randint(1, 1023, (8,), device="cuda"),
        torch.randint(1, 1023, (12,), device="cuda"),
    ]
    out = eng.rollout(prompts, group_size=2, max_new=4, temperature=1.0)
    logp = eng.training_forward(out)
    mask = out.response_mask
    mismatch = ((logp != out.rollout_logp) & mask).sum().item()
    dmax = ((logp - out.rollout_logp).abs() * mask).max().item()
    return model, out, logp, mismatch, dmax, int(mask.sum())


def test_small_aligned():
    model, out, logp, mismatch, dmax, n = _run("det")
    print(f"aligned mismatch={mismatch}/{n} diff_max={dmax:.3e}")
    assert mismatch == 0, (mismatch, dmax)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5], device="cuda")
    loss, _ = cispo_loss(logp, out.rollout_logp, adv, out.response_mask)
    loss.backward()
    g = model.embed_tokens.weight.grad
    assert g is not None and torch.isfinite(g).all()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name


def test_small_normal():
    model, out, logp, mismatch, dmax, n = _run("fast")
    print(f"normal mismatch={mismatch}/{n} diff_max={dmax:.3e}")
    assert logp.shape == out.rollout_logp.shape


def test_early_stop_only_drops_masked_tokens():
    torch.manual_seed(0)
    prompts = [
        torch.randint(1, 1023, (8,), device="cuda"),
        torch.randint(1, 1023, (12,), device="cuda"),
    ]
    outs = []
    for early in (True, False):
        torch.manual_seed(0)
        model = _model()
        eng = Engine(model, "det", 64, set(range(1024)), 0, torch.device("cuda"), seed=1)
        eng.early_stop = early
        outs.append(eng.rollout(prompts, group_size=2, max_new=8, temperature=1.0))
    a, b = outs
    assert torch.equal(a.response_ids, b.response_ids)
    assert torch.equal(a.rollout_logp, b.rollout_logp)
    assert torch.equal(a.response_lens, b.response_lens)
    assert torch.equal(a.response_mask, b.response_mask)
