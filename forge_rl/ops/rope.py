"""Shared RoPE (GPT-NeoX rotate-half), identical for both backends.

RoPE is a per-token elementwise rotation, so using the same PyTorch code in
rollout and training is already batch/step invariant.
"""

from __future__ import annotations

import torch


def build_rope_cache(head_dim: int, max_pos: int, theta: float, device, dtype=torch.float32):
    half = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
    )
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).to(dtype)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).to(dtype)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor):
    """x [..., H, D]; positions [N] or [B, S]; cos/sin [max_pos, D]."""
    if positions.dim() == 1:
        c = cos[positions].unsqueeze(1)
        s = sin[positions].unsqueeze(1)
    else:
        c = cos[positions].unsqueeze(2)
        s = sin[positions].unsqueeze(2)
    d = x.shape[-1]
    x32 = x.float()
    x1, x2 = x32[..., : d // 2], x32[..., d // 2 :]
    rot = torch.cat([-x2, x1], dim=-1)
    return (x32 * c + rot * s).to(x.dtype)


def apply_rope_qk(q: torch.Tensor, k: torch.Tensor, cos, sin, positions):
    return apply_rope(q, cos, sin, positions), apply_rope(k, cos, sin, positions)
