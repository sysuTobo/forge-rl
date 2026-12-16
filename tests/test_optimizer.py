"""Flat fp32-master AdamW must match torch.optim.AdamW on the fp32 master."""

from __future__ import annotations

import pytest
import torch

from forge_rl.train import FP32AdamW

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_flat_adam_matches_torch():
    torch.manual_seed(0)
    shapes = [(7, 5), (3,), (128, 64), (2048,)]
    params = [
        torch.nn.Parameter(torch.randn(s, device="cuda", dtype=torch.bfloat16)) for s in shapes
    ]
    refs = [torch.nn.Parameter(p.detach().float().clone()) for p in params]
    opt = FP32AdamW(params, lr=1e-3)
    ropt = torch.optim.AdamW(refs, lr=1e-3, betas=(0.9, 0.95), eps=1e-7)
    for step in range(3):
        grads = [torch.randn_like(p) for p in params]
        for p, g in zip(params, grads):
            p.grad = g
        for r, g in zip(refs, grads):
            r.grad = g.float()
        opt.step(max_grad_norm=1e9)
        ropt.step()
        for m, r in zip(opt.master, refs):
            d = (m.detach() - r.detach()).abs().max().item()
            print(f"step={step} max|master-torch|={d:.3e}")
            assert d < 2e-5 * max(1.0, r.abs().max().item())
    # bf16 serving weights stay within stochastic-rounding distance of the master
    for p, m in zip(params, opt.master):
        ulp = torch.pow(2.0, torch.floor(torch.log2(m.abs().clamp_min(1e-30))) - 7.0)
        assert ((p.float() - m.detach()).abs() <= 2 * ulp).all()
