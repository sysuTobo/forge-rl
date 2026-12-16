"""End-to-end rollout-vs-training logprob alignment (run on GPU)."""

from __future__ import annotations

import os

import pytest
import torch

from forge_rl.data import build_prompt, eos_ids, pad_id
from forge_rl.engine import Engine
from forge_rl.model import Qwen3Config, Qwen3Model, load_qwen3_weights

MODEL_DIR = os.environ.get("MODEL_DIR", "assets/models/Qwen3-1.7B")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not os.path.isdir(MODEL_DIR), reason="needs CUDA + model"
)


def _run(mode):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = Qwen3Model(Qwen3Config.from_pretrained(MODEL_DIR), rope_max_pos=256).cuda().eval()
    load_qwen3_weights(model, MODEL_DIR)
    eng = Engine(model, mode, 256, eos_ids(tok), pad_id(tok), torch.device("cuda"))
    prompts = [
        build_prompt(tok, "The weather is nice today."),
        build_prompt(tok, "Machine learning is changing the world."),
    ]
    out = eng.rollout(prompts, group_size=2, max_new=8, temperature=1.0, record_hidden=True)
    train_logp, h_train, rows, cols = eng.training_forward(out, return_hidden=True)
    h_roll = out.response_hidden[rows, cols]
    hd = (h_train.float() - h_roll.float()).abs()
    print(
        f"hidden mismatch={int((h_train != h_roll).sum())}/{h_train.shape[0]} "
        f"max={hd.max().item():.3e} mean={hd.mean().item():.3e}"
    )
    if mode == "det":
        from forge_rl.ops import det

        lt = det.lm_logits(h_train, eng.model.lm_head_weight)
        lr = det.lm_logits(h_roll, eng.model.lm_head_weight)
        ld = (lt.float() - lr.float()).abs()
        print(
            f"logits mismatch={int((lt != lr).sum())} max={ld.max().item():.3e} "
            f"mean={ld.mean().item():.3e}"
        )
    mask = out.response_mask
    mismatch = ((train_logp != out.rollout_logp) & mask).sum().item()
    diff = ((train_logp - out.rollout_logp).abs() * mask)
    return mismatch, diff.max().item(), (diff.sum() / mask.sum()).item(), int(mask.sum())


def test_aligned_is_bitwise():
    mismatch, dmax, dmean, n = _run("det")
    print(f"aligned mismatch={mismatch}/{n} diff_max={dmax:.3e} diff_mean={dmean:.3e}")
    assert mismatch == 0


def test_normal_has_mismatch():
    mismatch, dmax, dmean, n = _run("fast")
    print(f"normal mismatch={mismatch}/{n} diff_max={dmax:.3e} diff_mean={dmean:.3e}")
    assert mismatch > 0
