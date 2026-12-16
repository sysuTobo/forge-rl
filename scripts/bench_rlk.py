"""A/B: RL-Kernel Triton ops vs forge-rl det ops on the same sm120 GPU."""

from __future__ import annotations

import torch

from forge_rl.ops.det import selected_logp
from forge_rl.ops.kernels.det_gemm import det_mm
from rl_engine.backends.shared.triton.gemm import deterministic_gemm_triton as rlk_mm
from rl_engine.backends.shared.triton.logprob.batch_invariant_logp import (
    TritonBatchInvariantLogpOp,
)

torch.backends.cuda.matmul.allow_tf32 = False


def bench(fn, iters=40, warmup=8):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def invariance(fn, a):
    full = fn(a)
    ok = True
    for m, i in [(1, 0), (7, 7), (8, 8), (16, 16)]:
        ok &= torch.equal(fn(a[i : i + m]), full[i : i + m])
    return ok


def invariance2(fn, logits, targets):
    full = fn(logits, targets)
    ok = True
    for m, i in [(1, 0), (7, 7), (8, 8), (16, 16)]:
        ok &= torch.equal(fn(logits[i : i + m], targets[i : i + m]), full[i : i + m])
    return ok


def main():
    print("=== det GEMM (M row splits must be bitwise invariant) ===")
    shapes = [(4096, 2048), (2048, 2048), (12288, 2048), (2048, 6144), (151936, 2048)]
    for N, K in shapes:
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        b = w.t().contiguous()  # [K, N] for RL-Kernel
        for M in (16, 64, 700):
            a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            t_ours = bench(lambda: det_mm(a, w))
            t_rlk = bench(lambda: rlk_mm(a, b))
            inv_ours = invariance(lambda x: det_mm(x, w), a) if M == 64 else True
            inv_rlk = invariance(lambda x: rlk_mm(x, b), a) if M == 64 else True
            print(
                f"N={N:6d} K={K} M={M:4d}  ours {t_ours:8.1f} us  rlk {t_rlk:8.1f} us"
                f"  inv ours={inv_ours} rlk={inv_rlk}"
            )

    print("=== selected-token logp (V=151936) ===")
    op = TritonBatchInvariantLogpOp()
    V = 151936
    for M in (16, 700):
        logits = torch.randn(M, V, device="cuda", dtype=torch.bfloat16) * 2
        targets = torch.randint(0, V, (M,), device="cuda")
        a, b = selected_logp(logits, targets), op(logits, targets)
        d = (a - b).abs()
        t_ours = bench(lambda: selected_logp(logits, targets))
        t_rlk = bench(lambda: op(logits, targets))
        inv_o = invariance2(selected_logp, logits, targets) if M == 64 else True
        inv_r = invariance2(lambda x, t: op(x, t), logits, targets) if M == 64 else True
        print(
            f"M={M:4d} ours {t_ours:7.1f} us rlk {t_rlk:7.1f} us "
            f"max|diff|={d.max().item():.3e} mean={d.mean().item():.3e} inv ours/rlk={inv_o}/{inv_r}"
        )


if __name__ == "__main__":
    main()
