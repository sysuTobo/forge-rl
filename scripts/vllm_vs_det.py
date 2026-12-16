"""Native vLLM rollout vs the aligned det trainer on the same tokens/weights."""

from __future__ import annotations

import os
import time

import torch

from forge_rl.data import build_prompt, eos_ids, pad_id
from forge_rl.engine import Engine, RolloutOutput
from forge_rl.model import Qwen3Config, Qwen3Model, load_qwen3_weights

MODEL = os.environ.get("MODEL_DIR", "assets/models/Qwen3-1.7B")
SENT = [
    "The weather is nice today.",
    "Machine learning is changing the world.",
    "I would like a cup of tea.",
    "The cat is sleeping on the sofa.",
]


def main() -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(MODEL)
    prompts = [build_prompt(tok, s, 128) for s in SENT]

    t0 = time.time()
    llm = LLM(
        model=MODEL,
        enforce_eager=True,
        gpu_memory_utilization=0.45,
        max_model_len=512,
        dtype="bfloat16",
        logprobs_mode="raw_logprobs",
    )
    sp = SamplingParams(max_tokens=8, temperature=1.0, top_p=1.0, logprobs=1)
    outs = llm.generate([{"prompt_token_ids": p.tolist()} for p in prompts], sp)
    t_gen = time.time() - t0
    del llm
    torch.cuda.empty_cache()

    b, r = len(outs), 8
    p_max = max(len(p) for p in prompts)
    prompt_ids = torch.full((b, p_max), 0, dtype=torch.long, device="cuda")
    for i, p in enumerate(prompts):
        prompt_ids[i, : len(p)] = p.to("cuda")
    prompt_lens = torch.tensor([len(p) for p in prompts], dtype=torch.long, device="cuda")
    response_ids = torch.zeros((b, r), dtype=torch.long, device="cuda")
    vllm_logp = torch.zeros((b, r), dtype=torch.float32, device="cuda")
    lens = []
    for i, o in enumerate(outs):
        ids = o.outputs[0].token_ids
        lens.append(len(ids))
        response_ids[i, : len(ids)] = torch.tensor(ids, device="cuda")
        for j, lp in enumerate(o.outputs[0].logprobs):
            vllm_logp[i, j] = lp[ids[j]].logprob
    response_lens = torch.tensor(lens, dtype=torch.long, device="cuda")
    mask = torch.arange(r, device="cuda")[None, :] < response_lens[:, None]
    out = RolloutOutput(
        prompt_ids=prompt_ids,
        prompt_lens=prompt_lens,
        response_ids=response_ids,
        response_lens=response_lens,
        response_mask=mask,
        rollout_logp=vllm_logp,
    )

    model = Qwen3Model(Qwen3Config.from_pretrained(MODEL), rope_max_pos=256).cuda().eval()
    load_qwen3_weights(model, MODEL)
    eng = Engine(model, "det", 256, eos_ids(tok), pad_id(tok), torch.device("cuda"),
                 cuda_graph=False)
    train_logp = eng.training_forward(out)
    diff = (train_logp - vllm_logp).abs() * mask
    mismatch = ((train_logp != vllm_logp) & mask).sum().item()
    n = int(mask.sum())
    ratio = torch.exp(train_logp - vllm_logp)[mask]
    print(f"vLLM rollout wall (load+gen)={t_gen:.1f}s tokens={n}")
    print(f"vLLM vs det-trainer: mismatch={mismatch}/{n} "
          f"diff_max={diff.max().item():.3e} diff_mean={diff.sum().item()/max(n,1):.3e}")
    print(f"ratio |r-1| max={float((ratio-1).abs().max()):.4f} "
          f"mean={float((ratio-1).abs().mean()):.4f}")
    print("vllm logp row0:", [round(float(x), 4) for x in vllm_logp[0, :lens[0]]])
    print("det  logp row0:", [round(float(x), 4) for x in train_logp[0, :lens[0]]])
    print("text row0:", repr(outs[0].outputs[0].text[:120]))


if __name__ == "__main__":
    main()
