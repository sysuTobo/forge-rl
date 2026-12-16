"""Bitwise invariance tests for the aligned kernels (run on GPU)."""

from __future__ import annotations

import pytest
import torch

from forge_rl.ops.kernels.attention import CacheAttention
from forge_rl.ops.kernels.det_gemm import det_mm
from forge_rl.ops.kernels.rmsnorm import rmsnorm_fwd
from forge_rl.ops.rope import apply_rope, build_rope_cache

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_det_mm_invariance():
    torch.manual_seed(0)
    for n, k in [
        (4096, 2048),
        (2048, 2048),
        (12288, 2048),
        (2048, 6144),
        (151936, 2048),
    ]:
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
        x = torch.randn(64, k, device="cuda", dtype=torch.bfloat16)
        ref = det_mm(x, w)
        for m, i in [(1, 0), (1, 7), (8, 8), (32, 16), (64, 0)]:
            got = det_mm(x[i : i + m], w)
            assert torch.equal(got, ref[i : i + m]), (n, k, m, i)


@pytest.mark.parametrize("h", [128, 2048])
def test_rmsnorm_invariance(h):
    torch.manual_seed(0)
    x = torch.randn(64, h, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(h, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    y, _ = rmsnorm_fwd(x, w, 1e-6)
    for m, i in [(1, 0), (1, 7), (8, 8), (32, 16), (64, 0)]:
        yy, _ = rmsnorm_fwd(x[i : i + m], w, 1e-6)
        assert torch.equal(yy, y[i : i + m]), (h, m, i)


def test_rope_invariance():
    torch.manual_seed(0)
    cos, sin = build_rope_cache(128, 256, 1e6, "cuda")
    x = torch.randn(64, 16, 128, device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(64, device="cuda")
    y = apply_rope(x, cos, sin, pos)
    for m, i in [(1, 0), (1, 7), (8, 8), (32, 16)]:
        yy = apply_rope(x[i : i + m], cos, sin, pos[i : i + m])
        assert torch.equal(yy, y[i : i + m]), (m, i)


def test_rope_kernel_matches_eager():
    from forge_rl.ops.kernels.rope import rope_launch

    torch.manual_seed(0)
    cos, sin = build_rope_cache(128, 256, 1e6, "cuda")
    x = torch.randn(64, 16, 128, device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(64, device="cuda")
    ref = apply_rope(x, cos, sin, pos)
    got = rope_launch(x, cos, sin, pos)
    d = (got.float() - ref.float()).abs()
    print(f"rope kernel vs eager: mismatch={(got != ref).sum().item()} max={d.max().item():.3e}")
    assert (d <= 0.008 + 0.01 * ref.float().abs()).all()


def _attn_setup(tmax=256, t=33):
    torch.manual_seed(0)
    h, kvh, d = 16, 8, 128
    kc = torch.randn(1, kvh, tmax, d, device="cuda", dtype=torch.bfloat16)
    vc = torch.randn(1, kvh, tmax, d, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16)
    zeros = torch.zeros(1, dtype=torch.int32, device="cuda")
    qs = torch.zeros(1, dtype=torch.int32, device="cuda")
    qc = torch.tensor([t], dtype=torch.int32, device="cuda")
    return h, kvh, d, kc, vc, q, zeros, qs, qc


def test_attention_nqp_and_step_invariance():
    h, kvh, d, kc, vc, q, zeros, qs, qc = _attn_setup(t=33)
    a64 = CacheAttention(h, kvh, d, 256, "cuda", nqp=64)
    a256 = CacheAttention(h, kvh, d, 256, "cuda", nqp=256)
    a16 = CacheAttention(h, kvh, d, 256, "cuda", nqp=16)
    out64 = a64(q, kc, vc, zeros, qs, qc)
    out256 = a256(q, kc, vc, zeros, qs, qc)
    print("nqp 64 vs 256 bitwise:", torch.equal(out64, out256))
    assert torch.equal(out64, out256)
    for t in [0, 1, 7, 16, 32]:
        one = a16(
            q[t : t + 1],
            kc,
            vc,
            torch.tensor([t], dtype=torch.int32, device="cuda"),
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            torch.ones(1, dtype=torch.int32, device="cuda"),
        )
        eq = torch.equal(one, out64[t : t + 1])
        print(f"single nqp16 t={t} == prefill nqp64: {eq}")
        assert eq, t


def test_attention_multi_tile_matches_single_tiles():
    h, kvh, d, kc, vc, q, zeros, qs, qc = _attn_setup(t=48)
    a = CacheAttention(h, kvh, d, 256, "cuda", nqp=16)
    full = a(q, kc, vc, zeros, qs, qc, n_tiles=3)
    for j in range(3):
        one = a(
            q,
            kc,
            vc,
            torch.full((1,), j * 16, dtype=torch.int32, device="cuda"),
            torch.full((1,), j * 16, dtype=torch.int32, device="cuda"),
            torch.full((1,), 16, dtype=torch.int32, device="cuda"),
            n_tiles=1,
        )
        eq = torch.equal(one[j * 16 : (j + 1) * 16], full[j * 16 : (j + 1) * 16])
        print(f"multi-tile n_tiles=3 == single tile j={j}: {eq}")
        assert eq, j


def test_attention_long_prefill_vs_decode():
    h, kvh, d, kc, vc, q, zeros, qs, qc = _attn_setup(t=192)
    apre = CacheAttention(h, kvh, d, 256, "cuda", nqp=256)
    adec = CacheAttention(h, kvh, d, 256, "cuda", nqp=16)
    out = apre(q, kc, vc, zeros, qs, qc)
    for t in [0, 1, 17, 64, 127, 191]:
        one = adec(
            q[t : t + 1],
            kc,
            vc,
            torch.tensor([t], dtype=torch.int32, device="cuda"),
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            torch.ones(1, dtype=torch.int32, device="cuda"),
        )
        eq = torch.equal(one, out[t : t + 1])
        print(f"long single t={t} == prefill: {eq}")
        assert eq, t


def test_selected_logp_invariance():
    from forge_rl.ops.det import selected_logp

    torch.manual_seed(0)
    v, m = 151936, 64
    logits = torch.randn(m, v, device="cuda", dtype=torch.bfloat16) * 2
    targets = torch.randint(0, v, (m,), device="cuda")
    ref = selected_logp(logits, targets)
    for mm, i in [(1, 0), (4, 0), (4, 9), (8, 8), (24, 3), (32, 16), (64, 0)]:
        got = selected_logp(logits[i : i + mm], targets[i : i + mm])
        assert torch.equal(got, ref[i : i + mm]), (mm, i)


def test_selected_logp_grad_direction():
    import torch.nn.functional as F

    from forge_rl.ops.det import selected_logp

    torch.manual_seed(0)
    v, m = 4096, 8
    base = torch.randn(m, v, device="cuda", dtype=torch.bfloat16) * 2
    targets = torch.randint(0, v, (m,), device="cuda")
    x = base.clone().requires_grad_(True)
    selected_logp(x, targets).sum().backward()
    g1 = x.grad.float()
    y = base.clone().requires_grad_(True)
    F.log_softmax(y.float(), dim=-1).gather(-1, targets[:, None]).squeeze(-1).sum().backward()
    g2 = y.grad.float()
    diff = (g1 - g2).abs().max().item()
    print(f"selected_logp grad max diff={diff:.3e} dot={float((g1 * g2).sum()):.3e}")
    assert diff < 0.05
    assert float((g1 * g2).sum()) > 0
