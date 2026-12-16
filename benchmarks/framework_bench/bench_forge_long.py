"""Long, variable-length, concurrent rollout benchmark for forge-rl (GSM8K)."""

from __future__ import annotations

import argparse
import random
import statistics
import time

import torch
from transformers import AutoTokenizer

from forge_rl.data import eos_ids, pad_id
from forge_rl.engine import Engine
from forge_rl.grpo import cispo_loss, group_advantages
from forge_rl.model import Qwen3Config, Qwen3Model, load_qwen3_weights
from forge_rl.train import FP32AdamW
from long_common import format_prompt, gsm8k_reward, load_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("aligned", "normal"), required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data", required=True, help="gsm8k train.jsonl")
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-prompt", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--tmax", type=int, default=4608)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-6)
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = Qwen3Model(Qwen3Config.from_pretrained(args.model_dir), rope_max_pos=args.tmax)
    load_qwen3_weights(model, args.model_dir)
    model.to(dev).eval()
    backend = "det" if args.mode == "aligned" else "fast"
    eng = Engine(model, backend, args.tmax, eos_ids(tok), pad_id(tok), dev, seed=0, cuda_graph=True)
    opt = FP32AdamW(model.parameters(), lr=args.lr)

    rows = load_jsonl(args.data)
    rng = random.Random(0)
    timed = []
    all_lens = []
    all_tokens = 0
    all_roll = 0.0

    for step in range(args.steps + 1):
        batch = rng.sample(rows, args.prompts)
        prompts = [torch.tensor(format_prompt(tok, r["src"], args.max_prompt)) for r in batch]

        t0 = time.time()
        out = eng.rollout(prompts, args.group, args.max_new, temperature=1.0)
        torch.cuda.synchronize()
        t_roll = time.time() - t0

        lens = out.response_lens
        ntok = int(out.response_mask.sum())
        truncated = int((lens >= args.max_new).sum())
        hyp = [
            tok.decode(out.response_ids[i, : int(lens[i])], skip_special_tokens=True)
            for i in range(out.response_ids.shape[0])
        ]
        rewards = torch.tensor(
            [gsm8k_reward(hyp[i], batch[i // args.group]["ref"]) for i in range(len(hyp))],
            dtype=torch.float32,
            device=dev,
        )
        adv = group_advantages(rewards, args.group)

        t1 = time.time()
        logp = eng.training_forward(out)
        with torch.no_grad():
            mask = out.response_mask
            diff = (logp - out.rollout_logp).abs() * mask
            mismatch = int(((logp != out.rollout_logp) & mask).sum())
            diff_max = float(diff.max()) if int(mask.sum()) else 0.0
        loss, _ = cispo_loss(logp, out.rollout_logp, adv, out.response_mask, 2.0)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        t_train = time.time() - t1

        if step == 0:
            torch.cuda.reset_peak_memory_stats()
            print(
                f"warmup roll={t_roll:.2f}s train={t_train:.2f}s "
                f"tokens={ntok} peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB",
                flush=True,
            )
            continue

        e2e = t_roll + t_train
        timed.append((t_roll, t_train, e2e, ntok, truncated, mismatch, diff_max))
        all_lens.extend(int(x) for x in lens.tolist())
        all_tokens += ntok
        all_roll += t_roll
        print(
            f"step={step} roll={t_roll:.2f}s train={t_train:.2f}s e2e={e2e:.2f}s "
            f"tok={ntok} tok/s={ntok/t_roll:.1f} len_mean={float(lens.float().mean()):.0f} "
            f"len_p50={statistics.median(lens.tolist()):.0f} "
            f"len_max={int(lens.max())} trunc={truncated}/{len(lens)} "
            f"reward={float(rewards.mean()):.3f} mismatch={mismatch} diff_max={diff_max:.2e}",
            flush=True,
        )

    def med(i):
        return statistics.median(r[i] for r in timed)

    lens_sorted = sorted(all_lens)
    p95 = lens_sorted[int(0.95 * (len(lens_sorted) - 1))]
    print(
        f"RESULT mode={args.mode} steps={len(timed)} "
        f"roll_med={med(0):.3f} train_med={med(1):.3f} e2e_med={med(2):.3f} "
        f"tok_s={all_tokens/all_roll:.1f} len_mean={statistics.mean(all_lens):.1f} "
        f"len_p50={statistics.median(all_lens):.0f} len_p95={p95} "
        f"len_max={max(all_lens)} trunc={sum(r[4] for r in timed)}/{len(all_lens)} "
        f"mismatch={sum(r[5] for r in timed)} diff_max={max(r[6] for r in timed):.2e} "
        f"peak_gib={torch.cuda.max_memory_allocated()/2**30:.1f}"
    )


if __name__ == "__main__":
    main()
