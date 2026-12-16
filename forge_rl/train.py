"""Single-GPU GRPO/CISPO loop with normal and aligned modes."""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import triton
import triton.language as tl

from .data import build_prompt, decode_response, ensure_opus100, eos_ids, load_jsonl, pad_id
from .engine import Engine
from .grpo import cispo_loss, group_advantages, grpo_clip_loss
from .model import Qwen3Config, Qwen3Model, load_qwen3_weights
from .reward import corpus_chrf, translation_reward


@triton.jit
def _adam_sr_kernel(
    G, M, V, W, OUT, N, SEED, LR, WD, B1, B2, EPS, BC1, BC2S,
    BLOCK: tl.constexpr,
):
    """Decoupled-weight-decay AdamW + stochastic rounding in one pass."""
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    g = tl.load(G + off, mask=mask, other=0.0)
    m = tl.load(M + off, mask=mask, other=0.0)
    v = tl.load(V + off, mask=mask, other=0.0)
    w = tl.load(W + off, mask=mask, other=0.0)
    m = m + (1.0 - B1) * (g - m)
    v = B2 * v + (1.0 - B2) * g * g
    denom = tl.sqrt(v) / BC2S + EPS
    w = w * (1.0 - LR * WD) - (LR / BC1) * m / denom
    tl.store(M + off, m, mask=mask)
    tl.store(V + off, v, mask=mask)
    tl.store(W + off, w, mask=mask)
    e = tl.floor(tl.log2(tl.maximum(tl.abs(w), 1e-30)))
    ulp = tl.exp2(e - 7.0)
    out = w + (tl.rand(SEED, off) - 0.5) * ulp
    tl.store(OUT + off, out.to(tl.bfloat16), mask=mask)


class FP32AdamW:
    """AdamW on one flat fp32 master, synced back to bf16 with stochastic rounding.

    A single flat master turns AdamW into one large update (instead of 226
    small foreach kernels) and the update, fp32->bf16 sync and stochastic
    rounding run in one fused kernel.  RL updates at lr~1e-5 are below one
    bf16 ulp, so round-to-nearest would freeze the serving weights.
    """

    def __init__(self, params, lr: float, betas=(0.9, 0.95), eps=1e-7, weight_decay=0.01):
        self.params = list(params)
        self.sizes = [p.numel() for p in self.params]
        self.offsets = [sum(self.sizes[:i]) for i in range(len(self.sizes))]
        total = sum(self.sizes)
        dev = self.params[0].device
        self.flat = torch.zeros(total, device=dev, dtype=torch.float32)
        with torch.no_grad():
            for p, o, n in zip(self.params, self.offsets, self.sizes):
                self.flat[o : o + n].copy_(p.detach().reshape(-1))
        self.master = [
            self.flat[o : o + n].view(p.shape)
            for p, o, n in zip(self.params, self.offsets, self.sizes)
        ]
        self.flat.requires_grad_(True)
        self.grad_flat = torch.empty_like(self.flat)
        self.m = torch.zeros(total, device=dev, dtype=torch.float32)
        self.v = torch.zeros(total, device=dev, dtype=torch.float32)
        self.bf16_flat = torch.empty(total, device=dev, dtype=torch.bfloat16)
        self.lr, self.betas, self.eps, self.wd = lr, betas, eps, weight_decay
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self, max_grad_norm: float = 1.0):
        with torch.no_grad():
            grads, srcs = [], []
            for p, o, n in zip(self.params, self.offsets, self.sizes):
                if p.grad is not None:
                    grads.append(self.grad_flat[o : o + n])
                    srcs.append(p.grad.reshape(-1))
                else:
                    self.grad_flat[o : o + n].zero_()
            torch._foreach_copy_(grads, srcs)
        self.flat.grad = self.grad_flat
        torch.nn.utils.clip_grad_norm_([self.flat], max_grad_norm)
        self.t += 1
        b1, b2 = self.betas
        bc1 = 1.0 - b1**self.t
        bc2s = (1.0 - b2**self.t) ** 0.5
        with torch.no_grad():
            seed = int(torch.randint(0, 2**31 - 1, (1,)))
            _adam_sr_kernel[(triton.cdiv(self.flat.numel(), 1024),)](
                self.grad_flat,
                self.m,
                self.v,
                self.flat,
                self.bf16_flat,
                self.flat.numel(),
                seed,
                self.lr,
                self.wd,
                b1,
                b2,
                self.eps,
                bc1,
                bc2s,
                BLOCK=1024,
            )
            srcs = [
                self.bf16_flat[o : o + n].view(p.shape)
                for p, o, n in zip(self.params, self.offsets, self.sizes)
            ]
            torch._foreach_copy_(self.params, srcs)
        self.zero_grad()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("normal", "aligned"), required=True)
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "assets/models/Qwen3-1.7B"))
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "assets/data"))
    ap.add_argument("--out", default="")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-prompt", type=int, default=128)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--tmax", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--loss", choices=("cispo", "grpo"), default="cispo")
    ap.add_argument("--clip-c", type=float, default=2.0)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-n", type=int, default=300)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--no-cuda-graph", action="store_true")
    return ap.parse_args()


def log(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


@torch.no_grad()
def evaluate(engine, tokenizer, test, args):
    hyps, refs = [], []
    for i in range(0, min(len(test), args.eval_n), args.eval_batch):
        batch = test[i : i + args.eval_batch]
        prompts = [build_prompt(tokenizer, r["src"], args.max_prompt) for r in batch]
        out = engine.rollout(
            prompts, group_size=1, max_new=args.max_new, greedy=True
        )
        for b, row in enumerate(batch):
            n = int(out.response_lens[b])
            hyps.append(decode_response(tokenizer, out.response_ids[b, :n]))
            refs.append(row["ref"])
    return corpus_chrf(hyps, refs)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    mode = "fast" if args.mode == "normal" else "det"
    runs_dir = os.environ.get("FORGE_RL_RUNS", "runs")
    out_dir = args.out or os.path.join(runs_dir, f"{args.mode}_{int(time.time())}")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "metrics.jsonl")
    print(f"mode={args.mode} backend={mode} out={out_dir}", flush=True)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    cfg = Qwen3Config.from_pretrained(args.model_dir)
    model = Qwen3Model(cfg, rope_max_pos=args.tmax).to(device)
    load_qwen3_weights(model, args.model_dir)
    model.eval()
    engine = Engine(
        model, mode, args.tmax, eos_ids(tokenizer), pad_id(tokenizer), device, args.seed,
        cuda_graph=not args.no_cuda_graph,
    )
    opt = FP32AdamW(model.parameters(), lr=args.lr)

    train_path, test_path = ensure_opus100(args.data_dir, seed=args.seed)
    train = load_jsonl(train_path)
    test = load_jsonl(test_path)
    print(f"data train={len(train)} test={len(test)}", flush=True)

    step0_chrf = evaluate(engine, tokenizer, test, args)
    print(f"step=0 eval_chrf={step0_chrf:.4f}", flush=True)
    log(log_path, {"step": 0, "eval_chrf": step0_chrf})

    rng = torch.Generator().manual_seed(args.seed)
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(train), (args.prompts,), generator=rng).tolist()
        batch = [train[i] for i in idx]
        prompts = [build_prompt(tokenizer, r["src"], args.max_prompt) for r in batch]

        t0 = time.time()
        out = engine.rollout(
            prompts,
            group_size=args.group,
            max_new=args.max_new,
            temperature=args.temperature,
        )
        torch.cuda.synchronize()
        t_roll = time.time() - t0

        rewards = []
        for r in range(out.response_ids.shape[0]):
            n = int(out.response_lens[r])
            hyp = decode_response(tokenizer, out.response_ids[r, :n])
            row = batch[r // args.group]
            rewards.append(translation_reward(hyp, row["ref"], row["src"]))
        rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
        adv = group_advantages(rewards, args.group)

        t1 = time.time()
        train_logp = engine.training_forward(out)
        mask = out.response_mask
        with torch.no_grad():
            diff = (train_logp - out.rollout_logp).abs() * mask
            mismatch = ((train_logp != out.rollout_logp) & mask).sum().item()
            valid = mask.sum().item()
            diff_max = diff.max().item() if valid else 0.0
            diff_mean = (diff.sum() / mask.sum().clamp_min(1)).item() if valid else 0.0

        if args.loss == "cispo":
            loss, rstats = cispo_loss(train_logp, out.rollout_logp, adv, mask, args.clip_c)
        else:
            loss, rstats = grpo_clip_loss(
                train_logp, out.rollout_logp, adv, mask, args.clip_eps
            )
        zero_adv = float(adv.abs().max()) < 1e-8
        if zero_adv:
            t_train = time.time() - t1
        else:
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            t_train = time.time() - t1

        rec = {
            "step": step,
            "mode": args.mode,
            "reward_mean": float(rewards.mean()),
            "reward_std": float(rewards.std(unbiased=False)),
            "reward_min": float(rewards.min()),
            "reward_max": float(rewards.max()),
            "loss": float(loss.detach()),
            "zero_adv": zero_adv,
            "response_len": float(out.response_lens.float().mean()),
            "valid_tokens": int(valid),
            "mismatch_count": int(mismatch),
            "diff_max": diff_max,
            "diff_mean": diff_mean,
            "t_rollout_s": t_roll,
            "t_train_s": t_train,
            **rstats,
        }
        print(
            f"step={step} reward={rec['reward_mean']:.4f} loss={rec['loss']:.5f} "
            f"zero_adv={int(zero_adv)} mismatch={rec['mismatch_count']} "
            f"diff_max={diff_max:.3e} ratio={rstats['ratio_mean']:.6f} "
            f"roll={t_roll:.1f}s train={t_train:.1f}s",
            flush=True,
        )

        if args.eval_every > 0 and step % args.eval_every == 0:
            chrf = evaluate(engine, tokenizer, test, args)
            rec["eval_chrf"] = chrf
            print(f"step={step} eval_chrf={chrf:.4f}", flush=True)
        log(log_path, rec)

        if args.save_every > 0 and step % args.save_every == 0:
            ckpt = os.path.join(out_dir, f"ckpt_{step}.pt")
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "master": [m.detach().cpu() for m in opt.master],
                },
                ckpt,
            )
            print(f"saved {ckpt}", flush=True)

    final_chrf = evaluate(engine, tokenizer, test, args)
    print(f"final eval_chrf={final_chrf:.4f}", flush=True)
    log(log_path, {"step": args.steps, "final_eval_chrf": final_chrf})


if __name__ == "__main__":
    main()
