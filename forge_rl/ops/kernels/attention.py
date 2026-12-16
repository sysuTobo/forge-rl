"""Absolute-position-tiled split-KV attention (batch/step invariant), GQA-aware.

Adapted from ``floodgates/floodgates/engines/det_kernels.py`` + ``decode_attn.py``
(Apache-2.0).  A query at absolute position ``p`` reads keys ``[0, p]`` in tiles
aligned to absolute positions and merges the partials in a fixed order, so its
result does not depend on which other tokens share the step.

All query tiles of a call are handled by a single kernel launch: tile ``j`` of
sequence ``b`` starts at absolute position ``lens[b] + j*NQP`` and reads the same
key tiles as if it had been launched on its own, so the result is identical.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _combine_kernel(
    OP,
    MP,
    LP,
    O,
    soph,
    sops,
    sopt,
    smh,
    sms,
    soh,
    sot,
    NS: tl.constexpr,
    NSP: tl.constexpr,
    D: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1)
    rs = tl.arange(0, NSP)
    sm = rs < NS
    m = tl.load(MP + h * smh + rs * sms + t, mask=sm, other=float("-inf"))
    l = tl.load(LP + h * smh + rs * sms + t, mask=sm, other=0.0)
    mx = tl.max(m, 0)
    w = tl.exp(m - mx)
    den = tl.sum(w * l, 0)
    rd = tl.arange(0, D)
    o = tl.load(
        OP + h * soph + rs[:, None] * sops + t * sopt + rd[None, :],
        mask=sm[:, None],
        other=0.0,
    )
    out = tl.sum(o * w[:, None], 0) / den
    tl.store(O + h * soh + t * sot + rd, out.to(tl.bfloat16))


@triton.jit
def _cattn_kernel(
    Q,
    KC,
    VC,
    LEN,
    QS,
    QC,
    OP,
    MP,
    LP,
    O,
    sqh,
    sqt,
    scb,
    sch,
    sct,
    soph,
    sops,
    sopt,
    smh,
    sms,
    soh,
    sot,
    sm_scale,
    NT: tl.constexpr,
    NQP: tl.constexpr,
    D: tl.constexpr,
    CH: tl.constexpr,
    BT: tl.constexpr,
    GROUP: tl.constexpr,
    SPLIT: tl.constexpr,
):
    h = tl.program_id(0)
    g = tl.program_id(1)
    s = tl.program_id(2)
    b = g // NT
    j = g % NT
    hk = h // GROUP
    L = tl.load(LEN + b).to(tl.int32) + j * NQP
    q0 = tl.load(QS + b).to(tl.int32) + j * NQP
    nq = tl.load(QC + b).to(tl.int32) - j * NQP
    nq = tl.minimum(tl.maximum(nq, 0), NQP)
    if nq > 0:
        rq = tl.arange(0, NQP)
        rd = tl.arange(0, D)
        qm = rq < nq
        qpos = L + rq
        q = tl.load(
            Q + h * sqh + (q0 + rq)[:, None] * sqt + rd[None, :],
            mask=qm[:, None],
            other=0.0,
        )
        m_i = tl.full([NQP], float("-inf"), tl.float32)
        l_i = tl.zeros([NQP], tl.float32)
        acc = tl.zeros([NQP, D], tl.float32)
        kb = KC + b * scb + hk * sch
        vb = VC + b * scb + hk * sch
        start = s * CH
        end = tl.minimum(start + CH, L + nq)
        for n0 in range(start, end, BT):
            rn = n0 + tl.arange(0, BT)
            km = rn < end
            k = tl.load(kb + rn[:, None] * sct + rd[None, :], mask=km[:, None], other=0.0)
            v = tl.load(vb + rn[:, None] * sct + rd[None, :], mask=km[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            ok = km[None, :] & (rn[None, :] <= qpos[:, None])
            qk = tl.where(ok, qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(qk - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
        if SPLIT:
            tl.store(
                OP + h * soph + s * sops + (q0 + rq)[:, None] * sopt + rd[None, :],
                acc,
                mask=qm[:, None],
            )
            tl.store(MP + h * smh + s * sms + q0 + rq, m_i, mask=qm)
            tl.store(LP + h * smh + s * sms + q0 + rq, l_i, mask=qm)
        else:
            out = acc / tl.where(l_i == 0.0, 1.0, l_i)[:, None]
            tl.store(
                O + h * soh + (q0 + rq)[:, None] * sot + rd[None, :],
                out.to(tl.bfloat16),
                mask=qm[:, None],
            )


class CacheAttention:
    """Fixed (CH, BT) for every batch size and step kind (batch invariance)."""

    def __init__(self, H: int, KVH: int, D: int, tmax: int, device, nqp: int = 16, ch: int = 256, bt: int = 64):
        self.H, self.KVH, self.D, self.tmax, self.dev = H, KVH, D, tmax, device
        self.NQP, self.CH, self.BT = nqp, ch, bt
        self.NS = math.ceil(tmax / ch)
        self.group = H // KVH
        self.scale = 1.0 / math.sqrt(D)
        self.ws = {}

    def __call__(self, q, kc, vc, lens, qs, qc, n_tiles: int = 1):
        """q [N, H, D] packed; kc/vc [B, KVH, tmax, D]; -> [N, H, D] bf16.

        ``n_tiles`` is the number of NQP-sized query tiles needed at most;
        every tile computes exactly the same arithmetic it would on its own.
        """
        N, H, D = q.shape
        B = kc.shape[0]
        assert H == self.H and D == self.D and kc.shape[1] == self.KVH
        ns = self.NS
        out = torch.empty(N, H, D, device=q.device, dtype=q.dtype)
        if ns == 1:
            op = mp = lp = out
            soph = sops = sopt = smh = sms = 0
        else:
            w = self.ws.get(N)
            if w is None:
                w = (
                    torch.empty(H, ns, N, D, device=self.dev, dtype=torch.float32),
                    torch.empty(H, ns, N, device=self.dev, dtype=torch.float32),
                    torch.empty(H, ns, N, device=self.dev, dtype=torch.float32),
                )
                self.ws[N] = w
            op, mp, lp = w
            soph, sops, sopt = op.stride(0), op.stride(1), op.stride(2)
            smh, sms = mp.stride(0), mp.stride(1)
        _cattn_kernel[(H, B * n_tiles, ns)](
            q,
            kc,
            vc,
            lens,
            qs,
            qc,
            op,
            mp,
            lp,
            out,
            q.stride(1),
            q.stride(0),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            soph,
            sops,
            sopt,
            smh,
            sms,
            out.stride(1),
            out.stride(0),
            self.scale,
            NT=n_tiles,
            NQP=self.NQP,
            D=D,
            CH=self.CH,
            BT=self.BT,
            GROUP=self.group,
            SPLIT=ns > 1,
            num_warps=4,
            num_stages=2,
        )
        if ns > 1:
            _combine_kernel[(H, N)](
                op,
                mp,
                lp,
                out,
                soph,
                sops,
                sopt,
                smh,
                sms,
                out.stride(1),
                out.stride(0),
                NS=ns,
                NSP=triton.next_power_of_2(ns),
                D=D,
                num_warps=4,
            )
        return out
