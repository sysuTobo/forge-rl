# GRPO post-training stack comparison — RTX 6000D (sm_120)

Date: 2026-12-13. One RTX 6000D (85 GB, sm_120). This compares the minimal
forge-rl loop with two widely used post-training stacks (TRL and verl) on a
single GPU. It is a **per-step overhead** comparison, not a distributed
throughput benchmark: verl/TRL target multi-GPU clusters, forge-rl is
deliberately single-GPU.

Two workloads are reported: a **realistic long, variable-length GSM8K rollout**
(16 concurrent sequences, max 4096, 10 steps) and the earlier **fixed 64-token
microbenchmark** for reference.

## Long, variable-length, concurrent rollout (GSM8K, max 4096, 10 steps)

To get closer to real RL, this run uses GSM8K math prompts: **2 prompts × 8
samples = 16 concurrent sequences per step, max_new=4096, EOS stops the
generation, 10 optimizer steps**. Reward is GSM8K exact match (lenient final
number parser). Actual response lengths are 100–650 tokens, so the 4096 cap is
not hit and truncation is 0.

| stack | rollout s | train s | e2e s | tokens/s | len mean / p95 / max | peak GiB | train/infer drift |
|---|---:|---:|---:|---:|---|---:|---|
| **forge-rl aligned** | 1.885 | 1.116 | **3.053** | 1871 | 250 / 384 / 472 | 80.0 | **0** |
| forge-rl normal | 4.848 | 0.748 | 5.596 | 828 | 264 / 419 / 644 | 79.0 | 24,377 / 160 seqs |
| TRL 1.20 HF | 7.089 | 7.901 | 14.989 | 723 | ~260 / — / 534 | 14.3 | not exposed |
| TRL 1.20 + vLLM 0.35 | 1.661 | 2.518 | 4.179 | 3190 | ~260 / — / 513 | 50.9 | ratio min 0, max ~2.36 |
| vLLM 0.35 rollout only | 0.479 | — | — | 3358 | 101 / 121 / 125 | 37.8 | — |
| verl 0.10 + vLLM 0.35 | 2.117 | 2.394 | 4.652 | 1721 | 128–350 / — / 505 | 49.3 | 946–2399 tokens/step |

Notes:

- **Prompt subsets differ**: forge samples 2 random prompts per step from the
  80-prompt pool, TRL shuffles, verl uses the first 20, standalone vLLM uses the
  first 2 (which happen to be short). All use the same pool, model, 2×8
  concurrency and 10 steps; compare **tokens/s and drift** across stacks, and
  read e2e together with the length column.
- At 4k context, **vLLM/TRL's rollout is faster per token than the aligned
  rollout** (3190–3358 vs 1871 tok/s). The aligned path still wins e2e because
  its training step is much cheaper (1.12 s vs 2.52 s for TRL+vLLM, 2.39 s for
  verl, 7.90 s for TRL HF). Normal mode's standard SDPA rollout is 2.6× slower
  than aligned at this length.
- Peak memory is high for forge (80 GiB) because the det training path keeps
  full-sequence activations plus the KV cache; TRL+vLLM/verl fit in ~50 GiB.
- TRL+vLLM's importance ratio in this long run: mean 0.69–1.28, max 1.35–2.36,
  min 0 near some tokens; logp diff mean 0.006–0.009, max up to 2.80. verl
  reports 946–2399 differing tokens per step (diff_max 0.43–0.68, diff_mean
  0.005–0.013). forge aligned stays exactly 0.

## Short fixed-length benchmark (64 tokens, 3 steps)

Workload: Qwen3-1.7B, bf16, full fine-tuning. 2 OPUS-100 en→zh prompts × 8
generations, temperature 1.0, max 64 new tokens. One optimizer step per
measurement; the first step (engine/JIT init) is excluded; medians of the
following 3 steps. All stacks in this table use torch 2.14.0+cu130 /
transformers 5.18; reward is a negligible length proxy (`-len`; forge's 60-step
runs use chrF, CPU cost ~ms).

| stack | rollout s/step | train s/step | e2e s/step | peak GiB | train/infer logp drift |
|---|---:|---:|---:|---:|---|
| **forge-rl aligned** | 0.231 | 0.213 | **0.444** | 38.2 | **0** (ratio ≡ 1) |
| forge-rl normal (same code, standard ops) | 0.501 | 0.203 | 0.704 | 38.0 | 17,526 tokens / 60 steps |
| TRL 1.20, HF generation | 0.855 | 1.007 | 1.862 | 17.3 | not exposed |
| TRL 1.20 + vLLM 0.35, colocate | 0.345 | 0.509 | 0.854 | 54.1 | ratio 0.51–2.32, mean ~1.08 |
| vLLM 0.35 rollout only (eager) | 0.603 | — | — | 37.8 | — |
| verl 0.10 + vLLM 0.35 (FSDP2) | 2.113 | 1.95 | 4.146 | 49.6 | 472–503 tokens/step differ |

forge-rl aligned is **1.9× faster end-to-end than TRL+vLLM, 4.2× faster than
TRL HF, and 9.3× faster than verl** on this single-GPU workload, while being the
only path with exactly zero rollout/training logprob drift. It is also 1.59×
faster than the same algorithm on standard PyTorch ops (normal mode).

Notes on the columns:

- forge rows show the median step; component medians over the 3 steps are
  0.193/0.051/0.162 (aligned) and 0.501/0.044/0.159 (normal), so `e2e` can
  differ slightly from the sum of the displayed rollout/train columns.
- forge `train` = forward + backward + fused optimizer; `e2e` = rollout + train.
  The aligned path's forward-time SDPA shadow is counted in train.
- TRL `train` is the trainer's `train/step_time` (loss forward/backward/optimizer);
  `rollout` is the `_generate` timer. TRL HF and TRL+vLLM differ: HF generation
  does not return logprobs, so TRL recomputes rollout logps with an extra forward;
  vLLM returns them.
- verl `rollout` is `timing_s/gen`; `train` = `old_log_prob` 0.43 +
  `update_actor` 1.31 + `update_weights` 0.20 + `adv` 0.01; `e2e` is
  `timing_s/step`. verl's async HTTP agent-loop path is the reason its
  generation is slower than TRL's colocate path on one GPU. Rewards/advantages
  were non-degenerate (score −53..−55, advantage ±2), so the update is a real
  backward/optimizer step.

## Alignment evidence

TRL+vLLM logs the importance ratio between vLLM sampling logprobs and the
trainer's logprobs at the same weights:

```
sampling/sampling_logp_difference/mean 0.018-0.023, max 0.35-0.74
sampling/importance_sampling_ratio min 0.51-0.64, mean 1.08, max 1.77-2.32
```

verl logs the same mismatch directly: 472–503 differing tokens per step (out of
~523 response tokens), `diff_max` 0.23–0.40, `diff_mean` 0.018–0.025, Pearson
correlation 0.997. The large correlation and small mean difference are exactly
why naive RL still trains: the ratio is close to 1 on average, but individual
tokens are not identical.

forge-rl aligned reports `mismatch_count=0`, `diff_max=0`, ratio exactly 1 over
all 60 steps. This is the Forge-v2 premise visible in other stacks: the standard
vLLM/FSDP→trainer path is not token-identical, while the shared-kernel path is.

## 60-step forge runs (torch 2.9.1+cu128, chrF reward)

| mode | rollout s/step | train s/step | e2e s/step | mismatch (60 steps) | diff_max |
|---|---:|---:|---:|---:|---:|
| aligned | 0.165 (mean 0.186) | 0.186 (mean 0.224) | **0.350 (mean 0.410)** | **0** | **0** |
| normal | 0.452 (mean 0.525) | 0.208 (mean 0.216) | 0.660 (mean 0.741) | 17,526 | 28.4 |

The 3-step and 60-step numbers agree within noise; the 60-step runs are the
real training curves (final chrF 0.4644 aligned vs 0.4528 normal at lr=1e-6).

## Why the aligned path is faster

- **Rollout**: deterministic Triton GEMM/RMSNorm/RoPE/attention plus one
  CUDA-graph decode step. vLLM eager (0.603 s) is 2.6× slower than the graphed
  aligned rollout (0.231 s on the median step); TRL+vLLM's graphed colocate
  rollout (0.345 s) is still 1.5× slower.
- **Training**: one fused det forward and a flat fused AdamW + stochastic
  rounding; the normal path's train time is nearly identical, so the rollout is
  the main difference between aligned and normal.
- **Scope trade-off**: verl pays for Ray + HTTP agent-loop + FSDP2 + weight
  transfer, which only pays off at multi-node scale. TRL pays for the general HF
  model/trainer stack. Neither is optimized for this 1.7B single-GPU shape.

## Caveats

- Single GPU, 1.7B model: absolute numbers do not transfer to cluster
  throughput; verl/TRL are designed for much larger jobs.
- Different generation paths: TRL vLLM uses CUDA graphs; short standalone vLLM
  is eager while the long standalone run uses graphs; verl uses an async HTTP
  agent loop.
- Reward: the short benchmark uses a length proxy; the long benchmark uses GSM8K
  exact match (lenient final-number parser). No translation-quality comparison
  was made.
- Long-benchmark prompt subsets differ (random/shuffled/first-N); compare
  tokens/s and drift, and read e2e together with the length column.
- Peak memory includes different KV-cache policies: forge preallocates its own
  KV cache plus full-sequence training activations (38 GiB short, 80 GiB at
  4k); TRL+vLLM keeps a vLLM cache plus the training copy (54/51 GiB); verl is
  ~49 GiB.

## Reproduce

```bash
# long GSM8K run (16 concurrent, max 4096, 10 steps)
python benchmarks/framework_bench/bench_forge_long.py --mode aligned \
  --model-dir .../Qwen3-1.7B --data .../gsm8k/train.jsonl \
  --prompts 2 --group 8 --max-new 4096 --tmax 4608 --steps 10
python benchmarks/framework_bench/trl_grpo_long.py --model-dir ... \
  --data .../gsm8k/train.jsonl --prompts 2 --group 8 --max-new 4096 \
  --tmax 4608 --steps 10 [--vllm]
python benchmarks/framework_bench/vllm_rollout_long.py --model-dir ... \
  --data .../gsm8k/train.jsonl --prompts 2 --group 8 --max-new 4096 --tmax 4608
bash benchmarks/framework_bench/run_verl_long.sh

# short 64-token benchmark (3 steps)
python benchmarks/framework_bench/bench_forge.py --mode aligned \
  --model-dir .../Qwen3-1.7B --data-dir .../data
python benchmarks/framework_bench/trl_grpo.py --model-dir ... --data-dir ... --steps 3
python benchmarks/framework_bench/trl_grpo.py --model-dir ... --data-dir ... --steps 3 --vllm
python benchmarks/framework_bench/vllm_rollout_bench.py --model-dir ... --data-dir ...

# verl (short)
bash benchmarks/framework_bench/run_verl.sh
```

Environment fixes required on the validation host (sm_120, driver 580, nvcc 12.1):
vLLM 0.35 needs `attention_backend=TRITON_ATTN` (its FlashAttention cubin is
built for a newer toolchain and crashes with `cudaErrorUnsupportedPtxVersion`);
verl 0.10 needs `use_fused_kernels=False` (TileLang tries to compile `sm_120a`
with nvcc 12.1), `attn_implementation=sdpa`, a direct
`reward.custom_reward_function` config, `TransferQueue`, and a TRL 1.20
`AutoModelForCausalLMWithValueHead` shim.
