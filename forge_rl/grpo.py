"""Group relative policy optimization losses (CISPO by default)."""

from __future__ import annotations

import torch


def group_advantages(rewards: torch.Tensor, group_size: int, eps: float = 1e-6) -> torch.Tensor:
    g = rewards.view(-1, group_size)
    mean = g.mean(dim=1, keepdim=True)
    std = g.std(dim=1, unbiased=False, keepdim=True).clamp_min(eps)
    return ((g - mean) / std).reshape(-1)


def cispo_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_c: float = 2.0,
) -> tuple[torch.Tensor, dict]:
    ratio = (logp - old_logp.detach()).exp()
    weight = torch.clamp(ratio, max=clip_c).detach()
    per_token = -(weight * advantages[:, None] * logp)
    loss = (per_token * mask).sum() / mask.sum().clamp_min(1)
    with torch.no_grad():
        r = ratio[mask]
        stats = {
            "ratio_mean": float(r.mean()) if r.numel() else 0.0,
            "ratio_std": float(r.std(unbiased=False)) if r.numel() else 0.0,
            "ratio_absdev_mean": float((r - 1.0).abs().mean()) if r.numel() else 0.0,
            "clip_frac": float((r > clip_c).float().mean()) if r.numel() else 0.0,
        }
    return loss, stats


def grpo_clip_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float = 0.2,
) -> tuple[torch.Tensor, dict]:
    ratio = (logp - old_logp.detach()).exp()
    unclipped = ratio * advantages[:, None]
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages[:, None]
    per_token = -torch.minimum(unclipped, clipped)
    loss = (per_token * mask).sum() / mask.sum().clamp_min(1)
    with torch.no_grad():
        r = ratio[mask]
        stats = {
            "ratio_mean": float(r.mean()) if r.numel() else 0.0,
            "ratio_std": float(r.std(unbiased=False)) if r.numel() else 0.0,
            "ratio_absdev_mean": float((r - 1.0).abs().mean()) if r.numel() else 0.0,
            "clip_frac": float(
                ((r < 1.0 - clip_eps) | (r > 1.0 + clip_eps)).float().mean()
            )
            if r.numel()
            else 0.0,
        }
    return loss, stats
