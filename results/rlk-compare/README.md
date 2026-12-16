# RL-Kernel / vime on RTX 6000D (sm_120) — probe results

Date: 2026-12-12. GPU: 1× RTX 6000D 85 GB, sm_120, driver 580. Machine: 16 CPU / 64 GiB.

## Step 1 — RL-Kernel Triton path works on sm120

- Installed `RL-Kernel` from source in a venv with torch 2.11.0+cu128 / Triton 3.6.0.
  The CUDA extension `_C` was **not** built: the validation host's nvcc is 12.1 (no `sm_120`), and the
  SM90 TMA/WGMMA sources are opt-in (`KERNEL_ALIGN_*`). The package fell back to the
  pure-Python/Triton backends.
- Triton operator tests (`tests/ops/logprob`, `tests/ops/attention/test_triton_*`):
  **92 passed, 100 skipped** (skips are Ascend/ROCm-only or TE-specific).
  The GEMM test file self-skips on CUDA because it imports a symbol
  (`_det_gemm_tree_reduce_to_output_kernel`) that no longer exists in HEAD — test/source
  drift, not a hardware failure.
- Toy single-GPU GRPO (`examples/post_training/grpo_single_gpu.py`, 2 steps):
  ran on cuda with `backend=NativeLogpOp` (the CUDA deterministic logp needs `_C`).
- Operator A/B on matched Qwen3-1.7B shapes (bf16, batch-invariance checked by row splits):

| shape (N,K), M | forge-rl det GEMM | RL-Kernel Triton GEMM | invariant |
|---|---:|---:|---|
| qkv (4096,2048), M=16 | 0.03 ms | 0.2 ms | both |
| gate/up (12288,2048), M=700 | 0.3 ms | 4.2 ms | both |
| lm_head (151936,2048), M=16 | 0.5 ms | 4.6 ms | both |
| lm_head (151936,2048), M=700 | 5.4 ms | 176 ms | both |

- selected-token logp (V=151936): RL-Kernel Triton vs forge-rl det, max |diff| 2e-6,
  both batch-invariant, ~0.1–0.2 ms for M=16/700.
- Conclusion: RL-Kernel's deterministic **Triton ops do run on sm120**; its SM90 TMA
  fast path is unavailable, and the Triton det GEMM is a correctness-first implementation
  (much slower than the tuned forge-rl kernels).

## Step 2 — single-GPU vime + Qwen3-1.7B: works up to training, then blocked by TE

Environment: torch 2.9.1+cu128, vLLM 0.16.0, Ray 2.57.0, Megatron-LM `1dcf0da`,
RL-Align/vime base `c80200e` + RL-Kernel `vime.patch`, no Transformer Engine/Apex.

What works on sm120:

- vLLM 0.16 loads Qwen3-1.7B and generates with raw logprobs (eager, ~18 tok/s;
  4 prompts × 8 tokens + model load = 12.9 s).
- `vime` (single-GPU colocate: `--actor-num-gpus-per-node 1 --rollout-num-gpus 1`)
  starts Ray, launches the vLLM server, and services `/sleep` (frees ~38 GB).
- HF→Megatron `torch_dist` conversion of Qwen3-1.7B succeeds (28 layers, TP=1/PP=1).
- Disk weight transport (`--update-weight-transport=disk --update-weight-mode=full`)
  completes the first weight sync and rollout, then enters `train_one_step`.

Blocker:

```
AssertionError: Packed sequence is not supported by DotProductAttention.
Please use TEDotProductAttention instead.
```

vime trains on packed THD sequences; Megatron's local attention cannot handle them —
only `TEDotProductAttention` can. vime's image builds TE 2.18 for `90;100a;103a`
(no sm120), and the open RL-Kernel vime patch only wires the `linear_logp` provider;
the attention/FFN providers are not installed into `model.py` by this patch.
So the official vime stack cannot complete a training step on RTX 6000D without TE
(or a custom packed-attention provider). This is a vime/TE limitation, not an
RL-Kernel operator gap.

Workarounds used to get this far (all in the scratch venv): pinned `mbridge` commit
from vime's Dockerfile; local-impl layernorm name mappings (`input_layernorm`,
`pre_mlp_layernorm`) added to mbridge; Megatron `torch.load(..., weights_only=False)`
for the trusted local checkpoint (never enable this for downloaded checkpoints);
vime colocate IPC replaced by the disk transport
(the fork's `ipc` backend is not in upstream vLLM 0.16); `VLLM_ATTENTION_BACKEND=TRITON_ATTN`
for RL-Kernel aligned mode; LD_LIBRARY_PATH pointed at the venv's CUDA 12.8 libs.

## Fallback: native vLLM rollout vs the aligned det trainer (same tokens/weights)

4 en→zh prompts, 8 new tokens, vLLM `logprobs_mode="raw_logprobs"`, temperature 1.0,
weights = the same Qwen3-1.7B HF checkpoint. The generated tokens were replayed through
forge-rl's det `training_forward`.

| metric | value |
|---|---:|
| response-token logp mismatch | **20 / 23** |
| diff_max | 4.05e-2 |
| diff_mean | 2.29e-3 |
| \|ratio−1\| max / mean | 0.0397 / 0.0023 |
| aligned forge-rl rollout vs trainer (60 steps) | **0 mismatch** |

Example (row 0, “The weather is nice today.” → 今天天气不错。):
vLLM logp `[-0.0213, 0.0, -0.5965, 0.0, 0.0]` vs det trainer
`[-0.0183, 0.0, -0.5958, 0.0, 0.0]`.

This is the Forge-v2 premise seen from the other side: a native vLLM rollout has
non-zero train/inference logprob drift even at identical weights, while the shared-kernel
aligned path is exactly 0.
