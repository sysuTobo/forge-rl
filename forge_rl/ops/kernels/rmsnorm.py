"""Row-wise RMSNorm with a fixed reduction order (batch invariant)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_fwd_kernel(
    X,
    W,
    Y,
    RSTD,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    x = tl.load(X + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    ss = tl.sum(x * x, 0)
    rstd = tl.rsqrt(ss / H + EPS)
    y = x * rstd * w
    tl.store(Y + row * H + offs, y.to(tl.bfloat16), mask=mask)
    tl.store(RSTD + row, rstd)


def rmsnorm_fwd(x: torch.Tensor, w: torch.Tensor, eps: float):
    """x [N, H] bf16, w [H] -> (y bf16, rstd fp32 [N])."""
    assert x.dtype == torch.bfloat16
    x = x.contiguous()
    N, H = x.shape
    block = triton.next_power_of_2(H)
    y = torch.empty_like(x)
    rstd = torch.empty(N, device=x.device, dtype=torch.float32)
    _rmsnorm_fwd_kernel[(N,)](
        x,
        w,
        y,
        rstd,
        H=H,
        BLOCK=block,
        EPS=float(eps),
        num_warps=4,
    )
    return y, rstd


def rmsnorm_bwd(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor):
    """Analytic RMSNorm backward; numerics only need to be reasonable."""
    x32 = x.float()
    w32 = w.float()
    dy32 = dy.float()
    gw = dy32 * w32
    dot = (gw * x32).sum(dim=-1, keepdim=True)
    h = x32.shape[-1]
    dx = rstd[:, None] * gw - x32 * (rstd[:, None] ** 3) * dot / h
    dw = (dy32 * x32 * rstd[:, None]).sum(dim=0)
    return dx.to(x.dtype), dw.to(w.dtype)
