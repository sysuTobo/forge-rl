"""Aligned-mode operator backend.

Every forward below is the batch/step-invariant Triton kernel.  Backward uses a
standard PyTorch shadow graph: the returned value is the exact kernel output,
while gradients flow through the shadow computation.  Only the forward has to
be bit-aligned between rollout and training.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .kernels.attention import CacheAttention
from .kernels.det_gemm import det_mm
from .kernels.rmsnorm import rmsnorm_bwd, rmsnorm_fwd
from .kernels.rope import rope_launch
from .rope import apply_rope


# --------------------------------------------------------------------------- linear
class _DetLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return det_mm(x, w)

    @staticmethod
    def backward(ctx, grad_out):
        x, w = ctx.saved_tensors
        g = grad_out.to(w.dtype).contiguous()
        dx = torch.matmul(g, w).to(x.dtype)
        dw = torch.matmul(g.t(), x.to(w.dtype)).to(w.dtype)
        return dx, dw


def det_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return _DetLinearFn.apply(x, w)


# --------------------------------------------------------------------------- rmsnorm
class _DetRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        y, rstd = rmsnorm_fwd(x, w, eps)
        ctx.save_for_backward(x, w, rstd)
        ctx.eps = float(eps)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, w, rstd = ctx.saved_tensors
        dx, dw = rmsnorm_bwd(grad_out, x, w, rstd)
        return dx.to(x.dtype), dw.to(w.dtype), None


def det_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return _DetRMSNormFn.apply(x, w, eps)


# --------------------------------------------------------------------------- rope
class _DetRopeQKFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, pos):
        ctx.save_for_backward(q, k, pos)
        ctx.cos = cos
        ctx.sin = sin
        with torch.no_grad():
            qo = rope_launch(q, cos, sin, pos)
            ko = rope_launch(k, cos, sin, pos)
        return qo, ko

    @staticmethod
    def backward(ctx, dq, dk):
        q, k, pos = ctx.saved_tensors
        with torch.enable_grad():
            q_ = q.detach().requires_grad_(True)
            k_ = k.detach().requires_grad_(True)
            qo = apply_rope(q_, ctx.cos, ctx.sin, pos)
            ko = apply_rope(k_, ctx.cos, ctx.sin, pos)
            gq, gk = torch.autograd.grad((qo, ko), (q_, k_), (dq, dk))
        return gq.to(q.dtype), gk.to(k.dtype), None, None, None


def det_rope_qk(q, k, cos, sin, pos):
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
        return _DetRopeQKFn.apply(q, k, cos, sin, pos)
    with torch.no_grad():
        return rope_launch(q, cos, sin, pos), rope_launch(k, cos, sin, pos)


# --------------------------------------------------------------------------- attention
class Shadow:
    """Packed<->padded indices and causal mask, shared by all layers.

    Building these once per training forward removes the per-layer Python
    scatter/gather loop; only the per-layer copies and SDPA remain.
    """

    def __init__(self, qs, qc, N, H, KVH, D, dtype, device):
        self.N, self.H, self.KVH, self.D = N, H, KVH, D
        self.B = int(qc.numel())
        self.S = int(qc.max().item())
        B, S = self.B, self.S
        rows = torch.repeat_interleave(torch.arange(B, device=device), qc)
        pos = torch.arange(N, device=device) - qs[rows]
        self.qidx = (
            (rows[:, None] * H + torch.arange(H, device=device)[None, :]) * S + pos[:, None]
        ).reshape(-1)
        self.kidx = (
            (rows[:, None] * KVH + torch.arange(KVH, device=device)[None, :]) * S + pos[:, None]
        ).reshape(-1)
        idx = torch.arange(S, device=device)
        valid = idx[None, :] < qc[:, None]
        causal = idx[None, :] <= idx[:, None]
        mask = causal[None] & valid[:, None, :] & valid[:, :, None]
        mask = mask | ((~valid)[:, :, None] & (idx[None, None, :] == idx[None, :, None]))
        self.mask = mask[:, None]
        self.dtype = dtype

    def pad(self, x, idx, heads):
        p = torch.zeros(self.B, heads, self.S, self.D, device=x.device, dtype=x.dtype)
        p.view(-1, self.D).index_copy_(0, idx, x.reshape(-1, self.D))
        return p

    def __call__(self, q, k, v):
        qp = self.pad(q, self.qidx, self.H)
        kp = self.pad(k, self.kidx, self.KVH)
        vp = self.pad(v, self.kidx, self.KVH)
        out = F.scaled_dot_product_attention(
            qp, kp, vp, attn_mask=self.mask, is_causal=False, enable_gqa=True
        )
        op = out.reshape(-1, self.D).index_select(0, self.qidx)
        return op.view(self.N, self.H, self.D)


def det_attention(
    q, k, v, kc, vc, lens, qs, qc, attn: CacheAttention, n_tiles: int = 1, shadow=None
):
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        # Exact kernel value; gradients flow through a standard SDPA shadow,
        # so backward needs no per-layer graph rebuild.
        with torch.no_grad():
            out = attn(q, kc, vc, lens, qs, qc, n_tiles)
        if shadow is None:
            shadow = Shadow(
                qs, qc, q.shape[0], q.shape[1], k.shape[1], q.shape[2], q.dtype, q.device
            )
        sh = shadow(q, k, v)
        return out + (sh - sh.detach())
    with torch.no_grad():
        return attn(q, kc, vc, lens, qs, qc, n_tiles)


# --------------------------------------------------------------------------- logprob
def lm_logits(hidden: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return det_linear(hidden, w)


@triton.jit
def _selected_logp_kernel(LOGITS, TARGETS, OUT, V, STRIDE, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    base = LOGITS + row.to(tl.int64) * STRIDE
    m = -float("inf")
    s = 0.0
    for start in range(0, V, BLOCK_V):
        cols = start + tl.arange(0, BLOCK_V)
        x = tl.load(base + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
        tmax = tl.max(x, 0)
        nmax = tl.maximum(m, tmax)
        s = s * tl.exp(m - nmax) + tl.sum(tl.exp(x - nmax), 0)
        m = nmax
    lse = m + tl.log(s)
    t = tl.load(TARGETS + row).to(tl.int64)
    z = tl.load(base + t).to(tl.float32)
    tl.store(OUT + row, z - lse)


def _selected_logp_fwd(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = logits.contiguous()
    targets = targets.contiguous()
    m, v = logits.shape
    out = torch.empty(m, device=logits.device, dtype=torch.float32)
    _selected_logp_kernel[(m,)](
        logits,
        targets,
        out,
        v,
        logits.stride(0),
        BLOCK_V=2048,
        num_warps=8,
    )
    return out


class _SelectedLogpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        out = _selected_logp_fwd(logits, targets)
        ctx.save_for_backward(logits, targets)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        logits, targets = ctx.saved_tensors
        p = torch.softmax(logits.float(), dim=-1)
        p[torch.arange(p.shape[0], device=p.device), targets] -= 1.0
        # p is softmax - onehot; d logp / d logits = onehot - softmax
        return (-p * grad_out[:, None]).to(logits.dtype), None


def selected_logp(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Batch-invariant selected-token logprob (fixed block order over vocab)."""
    if torch.is_grad_enabled() and logits.requires_grad:
        return _SelectedLogpFn.apply(logits, targets)
    return _selected_logp_fwd(logits, targets)


def row_log_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Per-row log-softmax in fp32; row reduction is independent of batch size."""
    x = logits.float()
    m = x.max(dim=-1, keepdim=True).values
    lse = m + (x - m).exp().sum(dim=-1, keepdim=True).log()
    return x - lse


# aliases used by the model
linear = det_linear
rmsnorm = det_rmsnorm
