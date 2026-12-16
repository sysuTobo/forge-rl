"""Per-operator timing via CUPTI / CUDA events.

nsys cannot trace CUDA kernels in this container (even a trivial kernel yields
"no kernel data") and ncu lacks performance-counter permission, so this uses
torch.profiler for kernel totals and CUDA events for per-module attribution.
"""

from __future__ import annotations

import argparse
import os

import torch

from forge_rl.data import build_prompt, decode_response, eos_ids, load_jsonl, pad_id
from forge_rl.engine import Engine
from forge_rl.grpo import cispo_loss, group_advantages
from forge_rl.model import Qwen3Config, Qwen3Model, load_qwen3_weights
from forge_rl.ops import det
from forge_rl.reward import translation_reward
from forge_rl.train import FP32AdamW

MODEL_DIR = os.environ.get("MODEL_DIR", "assets/models/Qwen3-1.7B")
DATA = os.environ.get("DATA", "assets/data/train.jsonl")


class Rec:
    def __init__(self):
        self.ev = []
        self.suppress = False

    def wrap(self, mod, attr, label):
        orig = getattr(mod, attr)

        def w(*a, _orig=orig, _label=label, **kw):
            if self.suppress and _label == "linear":
                return _orig(*a, **kw)
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            self.suppress = _label == "lm_head"
            try:
                out = _orig(*a, **kw)
            finally:
                self.suppress = False
            e.record()
            self.ev.append((_label, s, e))
            return out

        setattr(mod, attr, w)

    def take(self):
        ev, self.ev = self.ev, []
        return ev


def totals(evs):
    torch.cuda.synchronize()
    out = {}
    for name, s, e in evs:
        out[name] = out.get(name, 0.0) + s.elapsed_time(e)
    return out


def build(cuda_graph: bool):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = Qwen3Model(Qwen3Config.from_pretrained(MODEL_DIR), rope_max_pos=256).cuda().eval()
    load_qwen3_weights(model, MODEL_DIR)
    eng = Engine(model, "det", 256, eos_ids(tok), pad_id(tok), torch.device("cuda"),
                 cuda_graph=cuda_graph)
    return tok, model, eng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("rollout", "decode", "train"), required=True)
    args = ap.parse_args()
    tok, model, eng = build(cuda_graph=args.mode == "rollout")
    batch = load_jsonl(DATA)[:2]
    prompts = [build_prompt(tok, r["src"], 128) for r in batch]

    if args.mode == "rollout":
        eng.rollout(prompts, 8, 64, temperature=1.0)  # warmup + graph capture
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]) as prof:
            out = eng.rollout(prompts, 8, 64, temperature=1.0)
            torch.cuda.synchronize()
        print(f"rollout steps={int(out.response_lens.max())}")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=22))
        return

    # per-module CUDA events (graph off so each call is visible)
    rec = Rec()
    for attr, label in (
        ("det_linear", "linear"),
        ("det_rmsnorm", "rmsnorm"),
        ("det_rope_qk", "rope"),
        ("det_attention", "attention"),
        ("lm_logits", "lm_head"),
        ("selected_logp", "selected_logp"),
    ):
        rec.wrap(det, attr, label)

    if args.mode == "decode":
        eng.early_stop = False
        eng.rollout(prompts, 8, 8, temperature=1.0)
        rec.take()
        torch.cuda.synchronize()

        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        eng.rollout(prompts, 8, 1, temperature=1.0)
        e.record()
        pre = totals(rec.take())
        pre_total = s.elapsed_time(e)

        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = eng.rollout(prompts, 8, 33, temperature=1.0)
        e.record()
        dec = totals(rec.take())
        dec_total = s.elapsed_time(e)
        n = 32
        print(f"decode per-step over {n} steps (ms)")
        for k in pre:
            v = (dec.get(k, 0.0) - pre[k]) / n
            if v > 1e-4:
                print(f"  {k:14s} {v:8.3f}")
        other = (dec_total - pre_total) / n - sum(
            (dec.get(k, 0.0) - pre[k]) / n for k in pre)
        print(f"  {'other':14s} {other:8.3f}   (embed/add/silu/cache/sample)")
        print(f"  {'total':14s} {(dec_total-pre_total)/n:8.3f}")
        return

    opt = FP32AdamW(model.parameters(), lr=1e-6)
    out = eng.rollout(prompts, 8, 64, temperature=1.0)
    logp = eng.training_forward(out)
    loss, _ = cispo_loss(logp, out.rollout_logp,
                         group_advantages(torch.tensor([
                             translation_reward(
                                 decode_response(tok, out.response_ids[r, : int(out.response_lens[r])]),
                                 batch[r // 8]["ref"], batch[r // 8]["src"])
                             for r in range(out.response_ids.shape[0])
                         ], device="cuda"), 8), out.response_mask, 2.0)
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    rec.take()

    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    logp = eng.training_forward(out)
    e.record()
    fwd = totals(rec.take())
    fwd_total = s.elapsed_time(e)
    loss, _ = cispo_loss(logp, out.rollout_logp,
                         group_advantages(torch.tensor([
                             translation_reward(
                                 decode_response(tok, out.response_ids[r, : int(out.response_lens[r])]),
                                 batch[r // 8]["ref"], batch[r // 8]["src"])
                             for r in range(out.response_ids.shape[0])
                         ], device="cuda"), 8), out.response_mask, 2.0)
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    loss.backward()
    opt.step()
    e.record()
    torch.cuda.synchronize()
    bwd_opt = s.elapsed_time(e)
    print("training forward per-op (ms)")
    for k, v in sorted(fwd.items(), key=lambda kv: -kv[1]):
        print(f"  {k:14s} {v:8.3f}")
    print(f"  {'other':14s} {fwd_total - sum(fwd.values()):8.3f}")
    print(f"  {'total':14s} {fwd_total:8.3f}")
    print(f"backward+optimizer {bwd_opt:.3f}")
    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]) as prof:
        logp = eng.training_forward(out)
        cispo_loss(logp, out.rollout_logp,
                   group_advantages(torch.tensor([
                       translation_reward(
                           decode_response(tok, out.response_ids[r, : int(out.response_lens[r])]),
                           batch[r // 8]["ref"], batch[r // 8]["src"])
                       for r in range(out.response_ids.shape[0])
                   ], device="cuda"), 8), out.response_mask, 2.0)[0].backward()
        opt.step()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18))


if __name__ == "__main__":
    main()
