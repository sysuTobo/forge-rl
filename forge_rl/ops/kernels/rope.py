"""Per-token RoPE for the aligned backend (one kernel per q/k tensor).

The arithmetic matches the shared PyTorch ``apply_rope`` (rotate-half in fp32,
round to bf16 at the end); both rollout and training call this kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_kernel(
    X,
    COS,
    SIN,
    POS,
    OUT,
    H,
    sxt,
    sxh,
    s_pos,
    D: tl.constexpr,
    HALF: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    p = tl.load(POS + t * s_pos).to(tl.int64)
    off = tl.arange(0, HALF)
    base = t * sxt + h * sxh
    x1 = tl.load(X + base + off).to(tl.float32)
    x2 = tl.load(X + base + HALF + off).to(tl.float32)
    c = tl.load(COS + p * D + off)
    s = tl.load(SIN + p * D + off)
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    ob = (t * H + h) * D
    tl.store(OUT + ob + off, o1.to(tl.bfloat16))
    tl.store(OUT + ob + HALF + off, o2.to(tl.bfloat16))


def rope_launch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos: torch.Tensor):
    n, h, d = x.shape
    out = torch.empty(n, h, d, device=x.device, dtype=x.dtype)
    _rope_kernel[(n, h)](
        x,
        cos,
        sin,
        pos,
        out,
        h,
        x.stride(0),
        x.stride(1),
        pos.stride(0),
        D=d,
        HALF=d // 2,
        num_warps=2,
    )
    return out
