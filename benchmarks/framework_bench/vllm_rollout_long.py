"""Standalone vLLM long-rollout benchmark (GSM8K, max 4096, 64 concurrent)."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from long_common import format_prompt_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--tmax", type=int, default=4608)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--eager", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    rows = []
    with open(args.data) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= args.prompts:
                break
    texts = []
    for r in rows:
        texts.extend([format_prompt_text(tok, r["src"])] * args.group)

    llm = LLM(
        model=args.model_dir,
        attention_backend="TRITON_ATTN",
        enforce_eager=args.eager,
        gpu_memory_utilization=0.45,
        max_model_len=args.tmax,
        dtype="bfloat16",
        logprobs_mode="raw_logprobs",
    )
    sp = SamplingParams(max_tokens=args.max_new, temperature=1.0, top_p=1.0)

    llm.generate(texts, sp)  # warmup / graph capture
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times, lens, tok_total = [], [], 0
    for _ in range(args.iters):
        t0 = time.time()
        outs = llm.generate(texts, sp)
        times.append(time.time() - t0)
        for o in outs:
            lens.append(len(o.outputs[0].token_ids))
            tok_total += len(o.outputs[0].token_ids)

    lens_sorted = sorted(lens)
    p95 = lens_sorted[int(0.95 * (len(lens_sorted) - 1))]
    print(
        f"RESULT backend=vllm_long seqs={len(texts)} iters={args.iters} "
        f"median={statistics.median(times):.3f}s tok_s={tok_total/sum(times):.1f} "
        f"len_mean={statistics.mean(lens):.1f} len_p50={statistics.median(lens):.0f} "
        f"len_p95={p95} len_max={max(lens)} trunc={sum(x >= args.max_new for x in lens)}/{len(lens)} "
        f"peak_gib={torch.cuda.max_memory_allocated()/2**30:.1f} "
        f"times={[round(t, 2) for t in times]}"
    )


if __name__ == "__main__":
    main()
