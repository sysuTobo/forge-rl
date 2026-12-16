"""Step-time benchmark for the forge-rl loop under the shared comparison config.

Same workload as the TRL/verl scripts: Qwen3-1.7B, 2 prompts x 8 samples,
64 new tokens, temperature 1.0.  A cheap length-based reward keeps reward cost
out of the measurement (all frameworks use a negligible reward here).
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch
from transformers import AutoTokenizer

from forge_rl.data import build_prompt, eos_ids, load_jsonl, pad_id
from forge_rl.engine import Engine
from forge_rl.grpo import cispo_loss, group_advantages
from forge_rl.model import Qwen3Config, Qwen3Model, load_qwen3_weights
from forge_rl.train import FP32AdamW


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("aligned", "normal"), required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-prompt", type=int, default=128)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--tmax", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--steps", type=int, default=3)
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = Qwen3Model(Qwen3Config.from_pretrained(args.model_dir), rope_max_pos=args.tmax)
    load_qwen3_weights(model, args.model_dir)
    model.to(dev).eval()
    backend = "det" if args.mode == "aligned" else "fast"
    eng = Engine(
        model, backend, args.tmax, eos_ids(tok), pad_id(tok), dev, seed=0, cuda_graph=True
    )
    opt = FP32AdamW(model.parameters(), lr=args.lr)

    rows = load_jsonl(f"{args.data_dir}/train.jsonl")[: args.prompts]
    prompts = [build_prompt(tok, r["src"], args.max_prompt) for r in rows]

    recs = []
    for step in range(args.steps + 1):
        t0 = time.time()
        out = eng.rollout(
            prompts, args.group, args.max_new, temperature=1.0
        )
        torch.cuda.synchronize()
        t_roll = time.time() - t0

        # Cheap but non-degenerate reward: shorter completions score higher.
        rewards = -out.response_lens.float()
        adv = group_advantages(rewards, args.group)

        t1 = time.time()
        logp = eng.training_forward(out)
        loss, _ = cispo_loss(logp, out.rollout_logp, adv, out.response_mask, 2.0)
        t_fwd = time.time() - t1

        t2 = time.time()
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        t_bwd = time.time() - t2

        if step > 0:
            recs.append((t_roll, t_fwd, t_bwd, t_roll + t_fwd + t_bwd))
        print(
            f"step={step} roll={t_roll:.3f}s fwd={t_fwd:.3f}s bwd+opt={t_bwd:.3f}s "
            f"total={t_roll + t_fwd + t_bwd:.3f}s "
            f"resp_tokens={int(out.response_mask.sum())} "
            f"mean_len={float(out.response_lens.float().mean()):.1f}",
            flush=True,
        )

    def med(i):
        return statistics.median(r[i] for r in recs)

    print(
        f"RESULT mode={args.mode} steps={len(recs)} "
        f"roll={med(0):.3f} fwd={med(1):.3f} bwd_opt={med(2):.3f} total={med(3):.3f} "
        f"peak_gib={torch.cuda.max_memory_allocated() / 2**30:.1f}"
    )


if __name__ == "__main__":
    main()
