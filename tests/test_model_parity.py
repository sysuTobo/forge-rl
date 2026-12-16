"""FastOps model vs HF Qwen3 logits (run on GPU with MODEL_DIR set)."""

from __future__ import annotations

import os

import pytest
import torch

from forge_rl.model import Qwen3Config, Qwen3Model, load_qwen3_weights

MODEL_DIR = os.environ.get("MODEL_DIR", "assets/models/Qwen3-1.7B")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not os.path.isdir(MODEL_DIR), reason="needs CUDA + model"
)


@torch.no_grad()
def test_fastops_vs_hf():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    ids = tok("The quick brown fox jumps over the lazy dog.", return_tensors="pt")["input_ids"].cuda()

    hf = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, device_map=None
    ).cuda().eval()
    ours = Qwen3Model(Qwen3Config.from_pretrained(MODEL_DIR), rope_max_pos=64).cuda().eval()
    load_qwen3_weights(ours, MODEL_DIR)

    hf_logits = hf(ids).logits.float()
    pos = torch.arange(ids.shape[1], device="cuda")[None, :]
    hidden = ours.forward_fast(ids, pos, seq_lens=torch.tensor([ids.shape[1]], device="cuda"))
    ours_logits = torch.nn.functional.linear(hidden, ours.lm_head_weight).float()

    diff = (hf_logits - ours_logits).abs()
    print("max|diff|", diff.max().item(), "mean|diff|", diff.mean().item())
    top_hf = hf_logits.argmax(-1)
    top_ours = ours_logits.argmax(-1)
    print("top1 hf", top_hf.tolist(), "ours", top_ours.tolist())
    # Different attention backends in bf16 can move rare logits; require the
    # greedy path and the mean error to agree.
    assert torch.equal(top_hf, top_ours)
    assert diff.mean().item() < 0.2
