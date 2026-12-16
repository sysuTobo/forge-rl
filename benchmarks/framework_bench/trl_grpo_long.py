"""TRL GRPO long-rollout benchmark (GSM8K, max 4096, 8 prompts x 8)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from long_common import format_prompt_text, gsm8k_reward


def reward_fn(completions=None, ref=None, **kwargs):
    refs = ref or [""] * len(completions or [])
    out = []
    for c, r in zip(completions or [], refs):
        text = c if isinstance(c, str) else c[-1]["content"]
        out.append(gsm8k_reward(text, r))
    return out


class StepTimer(TrainerCallback):
    def __init__(self):
        self.t0 = 0.0
        self.times = []

    def on_step_begin(self, args, state, control, **kwargs):
        self.t0 = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        dt = time.time() - self.t0
        self.times.append(dt)
        print(f"STEP {state.global_step} {dt:.3f}s", flush=True)


def make_dataset(model_dir: str, data_path: str) -> Dataset:
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    rows = []
    with open(data_path) as f:
        for line in f:
            rows.append(json.loads(line))
    prompts = []
    for r in rows:
        prompts.append(format_prompt_text(tok, r["src"]))
    return Dataset.from_dict(
        {"prompt": prompts, "ref": [r["ref"] for r in rows], "src": [r["src"] for r in rows]}
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="/tmp/trl-long")
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--tmax", type=int, default=4608)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--vllm", action="store_true")
    ap.add_argument("--eager", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    ds = make_dataset(args.model_dir, args.data)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
    )

    if args.vllm:
        import trl.generation.vllm_generation as vg

        _orig_llm = vg.LLM

        def _patched_llm(*a, **kw):
            kw.setdefault("attention_backend", "TRITON_ATTN")
            if args.eager:
                kw.setdefault("enforce_eager", True)
            return _orig_llm(*a, **kw)

        vg.LLM = _patched_llm

    cfg_kwargs = dict(
        output_dir=args.out,
        per_device_train_batch_size=args.prompts * args.group,
        steps_per_generation=1,
        gradient_accumulation_steps=1,
        num_generations=args.group,
        max_completion_length=args.max_new,
        max_steps=args.steps + 1,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        bf16=True,
        fp16=False,
        temperature=1.0,
        learning_rate=args.lr,
        gradient_checkpointing=True,
        beta=0.0,
        loss_type="grpo",
        scale_rewards="group",
        num_iterations=1,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        disable_tqdm=True,
        seed=0,
        use_vllm=args.vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.45,
        vllm_enable_sleep_mode=False,
        vllm_max_model_length=args.tmax,
        log_completions=False,
    )
    valid = {f.name for f in dataclasses.fields(GRPOConfig)}
    dropped = sorted(k for k in cfg_kwargs if k not in valid)
    cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in valid}
    if dropped:
        print(f"ignored GRPOConfig fields: {dropped}", flush=True)
    cfg = GRPOConfig(**cfg_kwargs)

    timer = StepTimer()
    trainer = GRPOTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        reward_funcs=reward_fn,
        callbacks=[timer],
    )

    gen_times = []
    orig_generate = trainer._generate

    def timed_generate(*a, **kw):
        t = time.time()
        out = orig_generate(*a, **kw)
        gen_times.append(time.time() - t)
        print(f"GEN {gen_times[-1]:.3f}s", flush=True)
        return out

    trainer._generate = timed_generate
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    total = time.time() - t0

    timed = timer.times[1:] if len(timer.times) > 1 else timer.times
    gens = gen_times[1:] if len(gen_times) > 1 else gen_times
    print(
        f"RESULT backend={'trl_vllm' if args.vllm else 'trl_hf'} steps={len(timed)} "
        f"gen_med={statistics.median(gens) if gens else -1:.3f} "
        f"train_med={statistics.median(timed) if timed else -1:.3f} "
        f"e2e_med={(statistics.median(gens) if gens else 0)+(statistics.median(timed) if timed else 0):.3f} "
        f"wall={total:.1f} peak_gib={torch.cuda.max_memory_allocated()/2**30:.1f} "
        f"steps_s={[round(x, 2) for x in timer.times]}"
    )


if __name__ == "__main__":
    main()
