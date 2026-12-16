"""Standalone vLLM rollout timing with the shared comparison config."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from forge_rl.data import SYSTEM_PROMPT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    rows = []
    with open(f"{args.data_dir}/train.jsonl") as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= args.prompts:
                break
    texts = []
    for r in rows:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": r["src"]},
        ]
        try:
            text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        texts.extend([text] * args.group)

    llm = LLM(
        model=args.model_dir,
        enforce_eager=True,
        attention_backend="TRITON_ATTN",
        gpu_memory_utilization=0.45,
        max_model_len=512,
        dtype="bfloat16",
        logprobs_mode="raw_logprobs",
    )
    sp = SamplingParams(max_tokens=args.max_new, temperature=1.0, top_p=1.0, logprobs=1)

    llm.generate(texts, sp)  # warmup
    times = []
    for _ in range(args.iters):
        t0 = time.time()
        outs = llm.generate(texts, sp)
        times.append(time.time() - t0)
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    print(
        f"RESULT backend=vllm_rollout seqs={len(texts)} tokens={ntok} "
        f"median={statistics.median(times):.3f}s times={[round(t, 3) for t in times]}"
    )


if __name__ == "__main__":
    main()
