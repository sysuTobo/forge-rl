"""TRL GRPOTrainer step-time benchmark (HF generation or vLLM colocate).

Same workload as bench_forge.py: Qwen3-1.7B, 2 prompts x 8 generations,
64 new tokens, temperature 1.0, negligible CJK-presence reward.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
os.environ.setdefault("VLLM_USE_V1", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from forge_rl.data import SYSTEM_PROMPT, build_prompt


def length_reward(completions=None, **kwargs):
    out = []
    for c in completions or []:
        text = c if isinstance(c, str) else c[-1]["content"]
        out.append(-float(len(text)))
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


def make_dataset(model_dir: str, data_dir: str, n: int) -> Dataset:
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    rows = []
    with open(f"{data_dir}/train.jsonl") as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    prompts = []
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
        prompts.append(text)
    return Dataset.from_dict(
        {"prompt": prompts, "src": [r["src"] for r in rows], "ref": [r["ref"] for r in rows]}
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="/tmp/trl-grpo")
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-prompt", type=int, default=128)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--vllm", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    ds = make_dataset(args.model_dir, args.data_dir, args.prompts)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
    )

    if args.vllm:
        # vLLM 0.35 dropped VLLM_ATTENTION_BACKEND; TRL's LLM call does not
        # expose attention_backend. The default flash-attn cubin is built for a
        # newer toolchain than the validation host's nvcc, so force the portable Triton
        # attention backend on sm120.
        import trl.generation.vllm_generation as vg

        _orig_llm = vg.LLM

        def _patched_llm(*a, **kw):
            kw.setdefault("attention_backend", "TRITON_ATTN")
            return _orig_llm(*a, **kw)

        vg.LLM = _patched_llm

    cfg_kwargs = dict(
        output_dir=args.out,
        per_device_train_batch_size=args.prompts * args.group,
        steps_per_generation=1,
        gradient_accumulation_steps=1,
        num_generations=args.group,
        max_prompt_length=args.max_prompt,
        max_completion_length=args.max_new,
        max_steps=args.steps + 1,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        bf16=True,
        fp16=False,
        temperature=1.0,
        learning_rate=args.lr,
        gradient_checkpointing=False,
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
        vllm_max_model_length=512,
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
        reward_funcs=length_reward,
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

    # First step includes vLLM engine start / generation warmup; drop it.
    timed = timer.times[1:] if len(timer.times) > 1 else timer.times
    gens = gen_times[1:] if len(gen_times) > 1 else gen_times
    train_times = [
        h["train/step_time"] for h in trainer.state.log_history if "train/step_time" in h
    ]
    train_times = train_times[1:] if len(train_times) > 1 else train_times
    import statistics

    print(
        f"RESULT backend={'trl_vllm' if args.vllm else 'trl_hf'} steps={len(timed)} "
        f"step_median={statistics.median(timed):.3f} "
        f"gen_median={statistics.median(gens) if gens else -1:.3f} "
        f"train_median={statistics.median(train_times) if train_times else -1:.3f} "
        f"wall={total:.3f} peak_gib={torch.cuda.max_memory_allocated() / 2**30:.1f} "
        f"times={[round(x, 3) for x in timer.times]}"
    )


if __name__ == "__main__":
    main()
