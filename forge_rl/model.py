"""Minimal Qwen3-1.7B (dense) with a fast and an aligned forward path."""

from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import det, fast
from .ops.rope import apply_rope_qk, build_rope_cache


@dataclass
class Qwen3Config:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    tie_word_embeddings: bool = True

    @classmethod
    def from_pretrained(cls, model_dir: str) -> "Qwen3Config":
        with open(os.path.join(model_dir, "config.json")) as f:
            c = json.load(f)
        return cls(
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_hidden_layers=c["num_hidden_layers"],
            num_attention_heads=c["num_attention_heads"],
            num_key_value_heads=c["num_key_value_heads"],
            head_dim=c.get("head_dim", c["hidden_size"] // c["num_attention_heads"]),
            vocab_size=c["vocab_size"],
            rms_norm_eps=c.get("rms_norm_eps", 1e-6),
            rope_theta=c.get("rope_theta", 1e6),
            tie_word_embeddings=c.get("tie_word_embeddings", False),
        )


class Qwen3Layer(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        d, i = cfg.hidden_size, cfg.intermediate_size
        qd = cfg.num_attention_heads * cfg.head_dim
        kvd = cfg.num_key_value_heads * cfg.head_dim
        self.input_layernorm = nn.Parameter(torch.ones(d, dtype=torch.bfloat16))
        self.qkv_proj = nn.Parameter(torch.empty(qd + 2 * kvd, d, dtype=torch.bfloat16))
        self.q_norm = nn.Parameter(torch.ones(cfg.head_dim, dtype=torch.bfloat16))
        self.k_norm = nn.Parameter(torch.ones(cfg.head_dim, dtype=torch.bfloat16))
        self.o_proj = nn.Parameter(torch.empty(d, qd, dtype=torch.bfloat16))
        self.post_attention_layernorm = nn.Parameter(torch.ones(d, dtype=torch.bfloat16))
        self.gate_up_proj = nn.Parameter(torch.empty(2 * i, d, dtype=torch.bfloat16))
        self.down_proj = nn.Parameter(torch.empty(d, i, dtype=torch.bfloat16))
        for p in (self.qkv_proj, self.o_proj, self.gate_up_proj, self.down_proj):
            nn.init.normal_(p, std=0.02)


class KVCache:
    """Per-layer [B, KVH, tmax, head_dim] K/V buffers."""

    def __init__(self, num_layers, batch, kv_heads, tmax, head_dim, device, dtype=torch.bfloat16):
        self.k = [
            torch.zeros(batch, kv_heads, tmax, head_dim, device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.v = [
            torch.zeros(batch, kv_heads, tmax, head_dim, device=device, dtype=dtype)
            for _ in range(num_layers)
        ]


class Qwen3Model(nn.Module):
    def __init__(self, cfg: Qwen3Config, rope_max_pos: int = 512):
        super().__init__()
        self.cfg = cfg
        self.H = cfg.num_attention_heads
        self.KVH = cfg.num_key_value_heads
        self.D = cfg.head_dim
        self.q_dim = self.H * self.D
        self.kv_dim = self.KVH * self.D
        self.I = cfg.intermediate_size
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16)
        nn.init.normal_(self.embed_tokens.weight, std=0.02)
        self.layers = nn.ModuleList([Qwen3Layer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.bfloat16))
        cos, sin = build_rope_cache(
            self.D, rope_max_pos, cfg.rope_theta, torch.device("cpu"), torch.float32
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._attn = None
        self._tmax = None

    # ------------------------------------------------------------------ helpers
    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight

    def _setup_det(self, tmax: int, device: torch.device):
        if self._attn is not None and self._tmax == tmax:
            return
        from .ops.kernels.attention import CacheAttention

        # One fixed query tile for decode, prefill and training. All query
        # tiles of a call are launched together, each with its own absolute
        # start, so every path runs the same kernel arithmetic.
        self._attn = CacheAttention(self.H, self.KVH, self.D, tmax, device, nqp=16)
        self._tmax = tmax

    def make_cache(self, batch: int, tmax: int, device: torch.device) -> KVCache:
        return KVCache(
            len(self.layers), batch, self.KVH, tmax, self.D, device, torch.bfloat16
        )

    @staticmethod
    def _causal_mask(seq: int, lens: torch.Tensor) -> torch.Tensor:
        idx = torch.arange(seq, device=lens.device)
        valid = idx[None, :] < lens[:, None]
        causal = idx[None, :] <= idx[:, None]
        mask = causal[None] & valid[:, None, :] & valid[:, :, None]
        # padded query rows attend to themselves so SDPA stays finite; they are
        # never read by the loss.
        mask = mask | ((~valid)[:, :, None] & (idx[None, None, :] == idx[None, :, None]))
        return mask[:, None]

    @staticmethod
    def _write_prefill_list(kc, vc, k, v, lens_list):
        for b, n in enumerate(lens_list):
            if n > 0:
                kc[b, :, :n] = k[b, :n].transpose(0, 1)
                vc[b, :, :n] = v[b, :n].transpose(0, 1)

    # ------------------------------------------------------------------ fast path
    def forward_fast(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        write_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq = input_ids.shape
        x = F.embedding(input_ids, self.embed_tokens.weight)
        eps = self.cfg.rms_norm_eps
        prefill = kv_cache is not None and write_pos is None
        decode = kv_cache is not None and write_pos is not None
        lens_list = None
        mask = None
        tcur = seq
        if prefill:
            lens_list = seq_lens.tolist() if seq_lens is not None else [seq] * bsz
            mask = self._causal_mask(
                seq,
                seq_lens
                if seq_lens is not None
                else torch.full((bsz,), seq, dtype=torch.long, device=input_ids.device),
            )
        elif decode:
            tcur = int(write_pos.max().item()) + 1
        else:
            mask = self._causal_mask(
                seq,
                seq_lens
                if seq_lens is not None
                else torch.full((bsz,), seq, dtype=torch.long, device=input_ids.device),
            )
        for li, layer in enumerate(self.layers):
            h = fast.rmsnorm(x, layer.input_layernorm, eps)
            qkv = fast.linear(h.reshape(bsz * seq, -1), layer.qkv_proj)
            q, k, v = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
            q = q.view(bsz, seq, self.H, self.D)
            k = k.view(bsz, seq, self.KVH, self.D)
            v = v.view(bsz, seq, self.KVH, self.D)
            q = fast.rmsnorm(q.reshape(-1, self.D), layer.q_norm, eps).view_as(q)
            k = fast.rmsnorm(k.reshape(-1, self.D), layer.k_norm, eps).view_as(k)
            q, k = apply_rope_qk(q, k, self.rope_cos, self.rope_sin, positions)

            if kv_cache is not None:
                kc, vc = kv_cache.k[li], kv_cache.v[li]
                if prefill:
                    self._write_prefill_list(kc, vc, k, v, lens_list)
                elif decode:
                    rows = torch.arange(bsz, device=input_ids.device)
                    kc[rows, :, write_pos] = k[:, 0]
                    vc[rows, :, write_pos] = v[:, 0]
                k_all = kc[:, :, :tcur]
                v_all = vc[:, :, :tcur]
            else:
                k_all = k.transpose(1, 2)
                v_all = v.transpose(1, 2)

            q_ = q.transpose(1, 2)
            attn = fast.sdpa(q_, k_all, v_all, mask=mask)
            attn = attn.transpose(1, 2).reshape(bsz * seq, self.q_dim)
            x = x + fast.linear(attn, layer.o_proj).view(bsz, seq, -1)

            h2 = fast.rmsnorm(x, layer.post_attention_layernorm, eps)
            gu = fast.linear(h2.reshape(bsz * seq, -1), layer.gate_up_proj)
            gate, up = gu.split([self.I, self.I], dim=-1)
            act = F.silu(gate) * up
            x = x + fast.linear(act, layer.down_proj).view(bsz, seq, -1)

        return fast.rmsnorm(x, self.norm, eps)

    # ------------------------------------------------------------------ det path
    def forward_det(
        self,
        input_ids: torch.Tensor,
        row_ids: torch.Tensor,
        positions: torch.Tensor,
        qs: torch.Tensor,
        qc: torch.Tensor,
        lens: torch.Tensor,
        kv_cache: KVCache,
        write: bool = True,
        n_tiles: int = 1,
    ) -> torch.Tensor:
        n = input_ids.shape[0]
        self._setup_det(int(kv_cache.k[0].shape[2]), input_ids.device)
        attn_obj = self._attn
        shadow = None
        if torch.is_grad_enabled() and self.embed_tokens.weight.requires_grad:
            shadow = det.Shadow(
                qs, qc, n, self.H, self.KVH, self.D, self.embed_tokens.weight.dtype, input_ids.device
            )
        x = F.embedding(input_ids, self.embed_tokens.weight)
        eps = self.cfg.rms_norm_eps
        for li, layer in enumerate(self.layers):
            h = det.rmsnorm(x, layer.input_layernorm, eps)
            qkv = det.linear(h, layer.qkv_proj)
            q, k, v = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
            q = q.view(n, self.H, self.D)
            k = k.view(n, self.KVH, self.D)
            v = v.view(n, self.KVH, self.D)
            q = det.rmsnorm(q.reshape(-1, self.D), layer.q_norm, eps).view_as(q)
            k = det.rmsnorm(k.reshape(-1, self.D), layer.k_norm, eps).view_as(k)
            q, k = det.det_rope_qk(q, k, self.rope_cos, self.rope_sin, positions)

            kc, vc = kv_cache.k[li], kv_cache.v[li]
            if write:
                # The cache is read by the no-grad attention kernel; it is not
                # part of the autograd graph (gradients use the packed q/k/v).
                with torch.no_grad():
                    kc[row_ids, :, positions] = k
                    vc[row_ids, :, positions] = v

            a = det.det_attention(q, k, v, kc, vc, lens, qs, qc, attn_obj, n_tiles, shadow)
            x = x + det.det_linear(a.reshape(n, self.q_dim), layer.o_proj)

            h2 = det.rmsnorm(x, layer.post_attention_layernorm, eps)
            gu = det.det_linear(h2, layer.gate_up_proj)
            gate, up = gu.split([self.I, self.I], dim=-1)
            act = F.silu(gate) * up
            x = x + det.det_linear(act, layer.down_proj)

        return det.rmsnorm(x, self.norm, eps)


def load_qwen3_weights(model: Qwen3Model, model_dir: str) -> None:
    from safetensors.torch import load_file

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    sd = {}
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        for fname in sorted(set(weight_map.values())):
            sd.update(load_file(os.path.join(model_dir, fname)))
    else:
        for fname in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            sd.update(load_file(fname))

    def g(key: str) -> torch.Tensor:
        return sd[key].to(torch.bfloat16)

    with torch.no_grad():
        model.embed_tokens.weight.copy_(g("model.embed_tokens.weight"))
        for i, layer in enumerate(model.layers):
            p = f"model.layers.{i}."
            q = g(p + "self_attn.q_proj.weight")
            k = g(p + "self_attn.k_proj.weight")
            v = g(p + "self_attn.v_proj.weight")
            layer.qkv_proj.copy_(torch.cat([q, k, v], dim=0))
            layer.q_norm.copy_(g(p + "self_attn.q_norm.weight"))
            layer.k_norm.copy_(g(p + "self_attn.k_norm.weight"))
            layer.o_proj.copy_(g(p + "self_attn.o_proj.weight"))
            layer.input_layernorm.copy_(g(p + "input_layernorm.weight"))
            layer.post_attention_layernorm.copy_(g(p + "post_attention_layernorm.weight"))
            gate = g(p + "mlp.gate_proj.weight")
            up = g(p + "mlp.up_proj.weight")
            layer.gate_up_proj.copy_(torch.cat([gate, up], dim=0))
            layer.down_proj.copy_(g(p + "mlp.down_proj.weight"))
        model.norm.copy_(g("model.norm.weight"))
    del sd
