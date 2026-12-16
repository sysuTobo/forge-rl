"""M-invariant deterministic GEMM.

Adapted from ``floodgates/floodgates/engines/det_kernels.py`` (Apache-2.0).
The K reduction order is fixed by ``BK`` for a given ``(N, K)`` and never
depends on ``M``; there is no split-K and no autotuning.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _det_gemm_kernel(
    H,
    W,
    Y,
    M,
    N,
    K,
    swn,
    syt,
    TM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    I64: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * TM + tl.arange(0, TM)
    if I64:
        rm = rm.to(tl.int64)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros([TM, BN], tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        h = tl.load(
            H + rm[:, None] * K + rk[None, :],
            mask=(rm[:, None] < M) & (rk[None, :] < K),
            other=0.0,
        )
        w = tl.load(
            W + rn[:, None] * swn + rk[None, :],
            mask=(rn[:, None] < N) & (rk[None, :] < K),
            other=0.0,
        )
        acc += tl.dot(h, tl.trans(w))
    out = acc.to(tl.bfloat16)
    tl.store(
        Y + rm[:, None] * syt + rn[None, :],
        out,
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


# (N, K) -> (BN, BK, num_warps, num_stages).  Fixed per shape for every M, so
# the K reduction order (BK) and warp partitioning are identical in rollout
# and training; TM alone is chosen by the row count.
DET_CFG = {
    (1024, 2048): (64, 128, 4, 4),     # k_proj / v_proj (if not fused)
    (2048, 2048): (64, 64, 4, 3),      # q_proj / o_proj
    (4096, 2048): (64, 128, 4, 4),     # fused qkv
    (12288, 2048): (128, 128, 8, 3),   # fused gate/up
    (2048, 6144): (32, 128, 4, 4),     # down_proj
    (151936, 2048): (128, 128, 4, 3),  # tied lm_head
}


def _launch(h: torch.Tensor, w: torch.Tensor, tm: int, bn: int, bk: int, nw: int, ns: int):
    M, K = h.shape
    N = w.shape[0]
    y = torch.empty(M, N, device=h.device, dtype=torch.bfloat16)
    i64 = M * max(K, y.stride(0)) >= 2**31
    _det_gemm_kernel[(triton.cdiv(N, bn), triton.cdiv(M, tm))](
        h,
        w,
        y,
        M,
        N,
        K,
        w.stride(0),
        y.stride(0),
        TM=tm,
        BN=bn,
        BK=bk,
        I64=i64,
        num_warps=nw,
        num_stages=ns,
    )
    return y


def det_mm(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``h [M, K] @ w [N, K].T`` with a batch-invariant K reduction."""
    assert h.dtype == torch.bfloat16 and w.dtype == torch.bfloat16, "det_mm is bf16-only"
    assert h.is_cuda and w.is_cuda and h.device == w.device
    h = h.contiguous()
    w = w.contiguous()
    M, K = h.shape
    N, Kw = w.shape
    assert K == Kw, (K, Kw)
    BN, BK, nw, ns = DET_CFG.get((N, K), (64, 64, 4, 3))
    TM = 16 if M <= 16 else (32 if M <= 32 else 64)
    return _launch(h, w, TM, BN, BK, nw, ns)
