"""Sweep det-GEMM configs with HBM-resident weights (real decode behaviour).

Each slice of ``W[s]`` is a different layer weight, so the L2 cannot serve the
next slice; measured GB/s is the streaming rate seen by a decode step.
"""

from __future__ import annotations

import itertools
import sys

import torch

from forge_rl.ops.kernels.det_gemm import _launch


def bench(fn, iters=3, warmup=1):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    torch.manual_seed(0)
    shapes = [(2048, 2048), (4096, 2048), (12288, 2048), (2048, 6144), (151936, 2048)]
    cfgs = [(16, bn, bk, nw, ns) for bn, bk, nw, ns in itertools.product(
        [32, 64, 128], [64, 128], [4, 8], [3, 4])]
    for N, K in shapes:
        # >= 3 GB of distinct weights
        S = max(2, int(3.2e9 / (N * K * 2)))
        W = torch.randn(S, N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        h = torch.randn(16, K, device="cuda", dtype=torch.bfloat16)
        rows = []
        for (tm, bn, bk, nw, ns) in cfgs:
            try:
                _launch(h, W[0], tm, bn, bk, nw, ns)
                torch.cuda.synchronize()
                t = bench(lambda: [_launch(h, W[s], tm, bn, bk, nw, ns) for s in range(S)])
            except Exception as exc:  # noqa: BLE001
                print(f"  skip {bn},{bk},{nw},{ns}: {type(exc).__name__}")
                continue
            gb = S * (N * K + 16 * K + 16 * N) * 2 / 1e9
            rows.append((gb / (t / 1e3), t, bn, bk, nw, ns))
        rows.sort(reverse=True)
        print(f"\n=== N={N} K={K} M=16 streaming ({S} slices, {S*N*K*2/1e9:.1f} GB) ===")
        for bw, t, bn, bk, nw, ns in rows[:5]:
            print(f"  bn={bn:3d} bk={bk:3d} nw={nw} ns={ns} {t*1e3:8.1f} us/step {bw/1e3:6.2f} TB/s")
        del W
        torch.cuda.empty_cache()
        if "--quick" in sys.argv:
            break


if __name__ == "__main__":
    main()
