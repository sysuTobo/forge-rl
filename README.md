# forge-rl

Minimal single-GPU reproduction of **Forge-v2-style bitwise rollout/training
alignment** for GRPO on Qwen3-1.7B (English → Chinese translation).

Two modes share one model and one RL loop:

| mode | rollout | training forward |
|---|---|---|
| `normal` (baseline) | `F.linear` + SDPA + `log_softmax` | padded full-seq + SDPA + `F.linear` |
| `aligned` | det GEMM + absolute-tiled GQA attention + det logprob | same det kernels, ragged full-seq |

`aligned` makes `logp_train == logp_rollout` bit-for-bit for every response token
at the rollout weights, so the on-policy importance ratio is exactly 1.

## Why it works

Forge V2's alignment has two ingredients:

1. **Batch invariance** — a token's result must not depend on batch size,
   sequence length, or step composition. Implemented here by
   - fixed-`(BN, BK)`, no-split-K Triton GEMM (`forge_rl/ops/kernels/det_gemm.py`);
   - row-wise fixed-order RMSNorm (`forge_rl/ops/kernels/rmsnorm.py`);
   - absolute-position-tiled split-KV attention with a fixed `CH/BT/NS`
     (`forge_rl/ops/kernels/attention.py`), GQA-aware (`kv_head = q_head // 2`);
   - per-token RoPE and a row-wise fp32 log-softmax.
2. **Module sharing** — rollout and training call the *same* kernel for every
   module. The det backend's forward is the kernel output; backward uses a
   standard PyTorch shadow graph (only the forward needs to be aligned).

The attention kernel is the key: a query at position `p` reads keys `[0, p]` in
tiles aligned to absolute positions, and the partial softmax states are merged in
a fixed order. **Every path uses the same query tile (NQP=16), and long
prefills/training sequences are processed in 16-query tiles with the tile's
absolute start passed as `LEN`.** This was the last missing invariant: with
decode NQP=16 and prefill NQP=256, the per-token hidden states differed by ~1
bf16 ulp; fixing NQP made them bitwise identical.

## Bit-exact execution optimizations

The aligned path was first made correct, then made fast without relaxing the
invariant. None of these change a single output value relative to the same
kernels run step by step:

- **One attention launch per call.** Every NQP=16 query tile (`lens[b] + j*16`)
  is a program in one grid `(H, B*n_tiles, NS)`; the old host loop launched one
  kernel per tile and synchronised on `qc`/`qs` via `.item()` (thousands of
  syncs per training step). `n_tiles` is derived from host-side lengths.
- **No split-K combine when `CH >= tmax`.** With `NS=1` the kernel writes
  `acc / l_sum` directly; the combine kernel (an exact no-op for one partial)
  is skipped.
- **Decode CUDA Graph.** One det decode step (forward + lm_head) is captured and
  replayed per token; the sampler stays eager. Only launch overhead changes.
- **Fused det RoPE.** The rotate-half math runs in one Triton kernel per q/k
  tensor instead of ~16 eager ops, identically in rollout and training.
- **Cached shadow indices.** The padded-view scatter/gather indices and causal
  mask for the SDPA gradient shadow are built once per training forward, not
  once per layer.
- **Forward-time attention shadow.** The differentiable SDPA is computed in the
  forward (`out_kernel + (shadow - shadow.detach())`), so backward does not
  rebuild a 28-layer autograd graph.
- **Early stop.** When every sequence in the batch has emitted EOS, remaining
  steps can only write masked tokens, so decoding stops (checked every 4 steps).
- **Fixed GEMM configs, tuned by streaming.** `(BN, BK, warps, stages)` are
  fixed per `(N, K)` for all `M` (only the row tile `TM` depends on `M`), chosen
  by benchmarking each shape with HBM-resident weights so the L2 cannot hide
  the decode bandwidth.

## Verified alignment (real Qwen3-1.7B, 2 prompts x 2, 8 new tokens)

| mode | response-token logp mismatch | diff_max | diff_mean | hidden mismatch | logit mismatch |
|---|---:|---:|---:|---:|---:|
| `aligned` | **0 / 24** | **0** | **0** | **0 / 49152** | **0** |
| `normal` | 16 / 24 | 1.199e-01 | 1.017e-02 | 44870 / 49152 | — |

`tests/test_alignment.py` asserts the aligned case is exactly zero. The normal
mode is the same algorithm with standard cuBLAS/SDPA kernels, and shows the
expected mismatch.

## Two more RL details

- **fp32 master + stochastic rounding**: serving weights are bf16, but RL
  updates at lr~1e-5 are below one bf16 ulp. AdamW runs on a single flat fp32
  master and `_adam_sr_kernel` fuses the update, the fp32→bf16 sync and
  stochastic rounding in one pass (Forge's FP4-SR analog); the fp32 master
  matches `torch.optim.AdamW` to ~1e-7.
- **K/V cache writes are `no_grad`**: the cache is only read by the no-grad
  attention kernel; gradients use the packed q/k/v. Writing the cache from
  grad-requiring tensors builds an autograd node on a reused buffer and breaks
  the second backward.

## Scope

In: Qwen3-1.7B dense, OPUS-100 en-zh, GRPO/CISPO, single RTX 6000D (85 GB,
sm_120), fp32 master weights, chrF++ reward, alignment diagnostics.

Out: verl/Ray/FSDP, vLLM/SGLang/pegainfer in the loop, multi-node, async/partial
rollout, MoE/FP8/FP4, speculative decoding.

## Layout

```
forge_rl/
  model.py              Qwen3-1.7B, fast and det forward paths, HF weight loading
  engine.py             ragged KV-cache rollout + full-sequence training forward
  ops/fast.py           standard PyTorch backend
  ops/det.py            aligned backend (exact forward, shadow backward)
  ops/rope.py           shared RoPE
  ops/kernels/          det GEMM, RMSNorm, RoPE, absolute-tiled attention
  grpo.py               group advantages, CISPO / GRPO-clip
  reward.py             sentence chrF++ + anti-hacking penalties
  data.py               OPUS-100 subset + Qwen3 chat prompt
  train.py              RL loop, flat fp32-master AdamW + fused SR, diagnostics, eval
tests/
  test_invariance.py    per-op bitwise invariance (GPU)
  test_model_parity.py  fast path vs HF Qwen3 logits
  test_alignment.py     aligned = 0 mismatch, normal > 0
  test_optimizer.py     flat fused AdamW matches torch.optim.AdamW
  test_small_model.py   roll+train+backward, early-stop equivalence
scripts/                bootstrap / download / run / op_time / bench_stream / summarize
```

## Setup

Requirements: one CUDA GPU (validated on an RTX 6000D, 85 GB, sm_120),
Python 3.10+, and a CUDA-enabled PyTorch build with Triton. The 64-token runs
peak at ~38 GiB; the 4k-context long-rollout benchmark peaks around 80 GiB.

```bash
git clone https://github.com/sysuTobo/forge-rl.git
cd forge-rl
bash scripts/bootstrap.sh
source .venv/bin/activate
bash scripts/download_assets.sh
```

`bootstrap.sh` creates `.venv` and installs the Python dependencies.
`download_assets.sh` downloads Qwen3-1.7B and the OPUS-100 en-zh parquet files
under `assets/` (`assets/models/Qwen3-1.7B`, `assets/data`). Override the asset
location with `FORGE_RL_STORE=/path/to/assets`; `FORGE_RL_VENV` and `PYTHON`
override the virtual environment and interpreter.

Run a short smoke test or the full normal/aligned pair:

```bash
bash scripts/smoke.sh
bash scripts/run_all.sh
```

The scripts default to `MODEL_DIR=assets/models/Qwen3-1.7B` and
`DATA_DIR=assets/data`; pass `--model-dir` / `--data-dir` directly or set the
environment variables to use another path.

## Tests

```bash
source .venv/bin/activate
export MODEL_DIR=assets/models/Qwen3-1.7B
python -m pytest tests/test_invariance.py -q -s
python -m pytest tests/test_model_parity.py -q -s
python -m pytest tests/test_alignment.py -q -s
python -m pytest tests/test_optimizer.py -q -s
python -m pytest tests/test_small_model.py -q -s
```

`test_invariance.py` includes `test_selected_logp_grad_direction`, which
guards the onehot−softmax sign against PyTorch, the fused-RoPE parity check,
and a multi-tile check (`n_tiles=3` equals three single-tile calls).
`test_small_model.py` checks that stopping at the last EOS produces exactly the
same response ids/logprobs/lengths as decoding to `max_new`.
`test_optimizer.py` checks the fused flat AdamW + stochastic rounding against
`torch.optim.AdamW` (fp32 master agrees to ~1e-7).

## Diagnostics

Every step logs (JSONL): reward mean/std/min/max, loss, response length, valid
token count, `mismatch_count`, `diff_max`, `diff_mean`, ratio mean/std/|r-1|,
rollout/train seconds. `aligned` should show `mismatch_count = 0`; `normal`
should show a nonzero `diff_max` (order 1–30 on this model).

## Results

_60-step runs, 2 prompts × 8 GRPO samples, max 64 new tokens, CISPO,
OPUS-100 en-zh 5k train / 100-prompt eval, one RTX 6000D (85 GB, sm_120)._

### lr = 1e-6 (fair comparison)

| metric | normal | aligned |
|---|---:|---:|
| eval chrF, step 0 | 0.3745 | 0.3745 |
| final eval chrF | 0.4528 | **0.4644** |
| best eval chrF | 0.5040 | **0.5499** |
| reward (first → last-10 mean) | 0.161 → 0.171 | 0.161 → **0.196** |
| response-token logp mismatch (60 steps) | 17,526 | **0** |
| diff_max | 28.4 | **0** |
| ratio absdev mean (last step) | 0.095 | **0** |
| rollout s / step | 0.549 | **0.206** |
| train s / step | 0.225 | 0.245 |
| end-to-end s / step | 0.775 | **0.450** |

Overhead (aligned / normal): rollout **0.37×**, train **1.09×**, end-to-end
**0.58×** — the aligned path is bitwise-aligned (0 mismatched tokens over 60
steps, every ratio exactly 1) and ~1.7× faster end-to-end. Both modes use the
same early-stop rule. The baseline's rollout/training ratio drift
(`|ratio−1|` mean 0.095, logprob diffs up to 28.4) is the source of its
instability; the aligned curve also ends higher (0.464 vs 0.453) and peaks
higher (0.550 vs 0.504).

### lr = 1e-5 (both modes over-step)

| metric | normal | aligned |
|---|---:|---:|
| final eval chrF | 0.3312 | **0.3957** |
| best eval chrF | 0.3745 | **0.4160** |
| mismatch (60 steps) | 22,388 | **0** |
| rollout / train / e2e s | 0.647 / 0.236 / 0.883 | 0.244 / 0.224 / 0.469 |

At 1e-5 both policies degrade — normal falls to 0.331, aligned still drifts up
to 0.396 (best 0.416). The earlier "aligned collapses at 1e-5" observation came
from the pre-optimization optimizer; with the fused flat AdamW + SR the setting
is simply too large for both. 1e-6 is the fair comparison.

The first aligned run (before the gradient-sign fix) collapsed from chrF 0.375
to 0.034: the selected-logp backward returned `softmax − onehot` instead of
`onehot − softmax`, so the aligned policy gradient ascended the loss. The
forward stayed bitwise-aligned; only the gradient sign was wrong.
`test_selected_logp_grad_direction` now checks it against PyTorch (2.4e-7 max
diff).

**Normal mode's numerical drift is large**: 17,526 response tokens (60 steps at
1e-6; 22,388 at 1e-5) have a training-vs-rollout logprob mismatch, with logprob
diffs up to 28.4 and a mean |ratio−1| of ~0.095, while the aligned mode is
exactly 0. This is the Forge-v2 premise reproduced at 1.7B scale.

## Per-operator profile

`nsys profile --trace=cuda` on the validation host records CUDA API events but no kernel
activity (even a trivial matmul yields "does not contain CUDA kernel data"), and
`ncu` is blocked by `ERR_NVGPUCTRPERM`. `scripts/op_time.py` therefore uses
torch.profiler (CUPTI activity) for kernel totals and CUDA events for
per-module attribution.

Graphed decode, per generated token (38-step rollout, prefill excluded):

| module | GPU ms/token | share |
|---|---:|---:|
| det GEMM (all linears, incl. lm_head) | 3.19 | ~62% |
| └ lm_head | 0.50 | ~10% |
| absolute-tiled attention | 0.26 | 5% |
| RMSNorm (4 per layer) | 0.18 | 3.6% |
| RoPE (2 per layer, fused) | 0.08 | 1.6% |
| selected-logp + softmax + multinomial | 0.14 | 2.8% |
| elementwise / cache writes / embedding | 0.68 | 13% |
| replay and rounding | ~0.4 | ~8% |
| **total** | **~5.1** | 100% |

Decode is HBM weight-streaming bound: the GEMMs move 3.3 GB of weights per
token at ~1 TB/s. With the graph disabled the same decode step is 17.1 ms, of
which 9.1 ms is host launch gaps — exactly what the CUDA Graph removes.

Training step (forward + backward + optimizer, same profiler; categories can
overlap):

| stage | GPU ms | notes |
|---|---:|---|
| forward | 55 | det GEMM 37, SDPA gradient shadow ~10, glue ~8 |
| backward | 90–110 | cuBLAS matmuls 58, SDPA-backward GEMMs ~41, RMSNorm/elementwise ~27 |
| optimizer | 73 | fused Adam+SR 40, grad/weight copies 14, clip scaling 11 |

This matches the design choices above: the streaming GEMMs and attention are
the shared critical kernels; RMSNorm/RoPE are small (5%) and are custom fused
kernels; the rest of decode is the unavoidable weight read. In training the
forward is now the small part — backward matmuls and optimizer memory traffic
dominate.

## Cross-implementation checks (RL-Kernel / vime on sm_120)

Full probe: `results/rlk-compare/README.md`.

- **RL-Kernel Triton ops run on the RTX 6000D.** Its CUDA fast path is SM90-only
  (TMA/WGMMA behind `KERNEL_ALIGN_*` flags); the portable Triton det GEMM is
  correctness-first and much slower than the tuned kernels here (lm_head M=16:
  4.6 ms vs 0.5 ms; M=700: 176 ms vs 5.4 ms), while the Triton batch-invariant
  logp matches ours to ~2e-6 at similar speed.
- **Single-GPU `vime` + Qwen3-1.7B gets through rollout but not training.**
  vLLM 0.16 + TRITON_ATTN generates on sm120 with raw logprobs; HF→Megatron
  `torch_dist` conversion and disk weight sync work. Training then fails because
  vime's packed THD batches require Transformer Engine's `TEDotProductAttention`,
  and vime's TE 2.18 build targets 90/100a/103a (no sm120). RL-Kernel's sm120
  Triton ops are necessary but not sufficient for the vime stack.
- **Native vLLM vs the aligned trainer (same tokens/weights):** 20/23 response
  tokens have different logprobs (`diff_max` 4.05e-2, `|ratio−1|` max 0.0397),
  while the aligned rollout/trainer is exactly 0 over 60 steps.

## Framework comparison (TRL / verl, single RTX 6000D)

Same workload (Qwen3-1.7B, 2 prompts × 8 samples, 64 new tokens) in the
torch 2.14 / transformers 5.18 / vLLM 0.35 environment:

| stack | rollout | train | e2e | drift |
|---|---:|---:|---:|---|
| forge-rl aligned | 0.231 | 0.213 | **0.444** | **0** |
| forge-rl normal | 0.501 | 0.203 | 0.704 | 17,526 / 60 steps |
| TRL 1.20 HF | 0.855 | 1.007 | 1.862 | not exposed |
| TRL 1.20 + vLLM 0.35 colocate | 0.345 | 0.509 | 0.854 | ratio 0.51–2.32 |
| vLLM 0.35 rollout only (eager) | 0.603 | — | — | — |
| verl 0.10 + vLLM 0.35 (FSDP2) | 2.113 | 1.95 | 4.146 | 472–503 tokens/step |

Aligned is 1.9× faster than TRL+vLLM, 4.2× faster than TRL HF and 9.3× faster
than verl on this single-GPU workload, and is the only path with zero
rollout/training logprob drift. Full table and caveats:
`results/framework-compare/`.

Long variable-length check (GSM8K, 2 prompts × 8 samples, max 4096, EOS, 10
steps, 16 concurrent): aligned 3.05 s e2e / 1871 tok/s with **0 drift**; normal
5.60 s / 828 tok/s with 24,377 mismatched tokens; TRL+vLLM 4.18 s / 3190 tok/s
with ratio 0.69–1.28 (max 2.36); TRL HF 14.99 s; verl 4.65 s with 946–2399
mismatched tokens per step. At 4k context vLLM's rollout is faster per token
than the aligned det attention, but the aligned training step is much cheaper,
so aligned remains fastest end-to-end.



## Acknowledgments

- Deterministic kernel design adapted from `floodgates` (Apache-2.0).
- Model: Qwen3-1.7B; datasets: OPUS-100 and GSM8K.
- Framework comparison uses TRL, verl, and vLLM.
