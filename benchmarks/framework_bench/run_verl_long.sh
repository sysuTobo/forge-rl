#!/bin/bash
# Single-GPU verl GRPO long-rollout benchmark (GSM8K, max 4096, 8x8).
set -euo pipefail
ROOT=${FORGE_RL_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
STORE=${FORGE_RL_STORE:-$ROOT/assets}
V=$ROOT/venv/bin
export PYTHONPATH=$ROOT/benchmarks/framework_bench/shims:$ROOT
export VLLM_USE_V1=1
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export USE_HUB_KERNELS=NO
export HF_HOME=$STORE/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR=$STORE/triton-cache
export TORCHINDUCTOR_CACHE_DIR=$STORE/inductor-cache
export VLLM_CACHE_ROOT=$STORE/vllm-cache
export FLASHINFER_WORKSPACE_BASE=$STORE
export FLASHINFER_CACHE_DIR=$STORE/flashinfer-cache
export XDG_CACHE_HOME=$STORE/xdg
export TORCH_HOME=$STORE/torch
export RAY_TMPDIR=$STORE/raytmp
export RAY_USAGE_STATS_ENABLED=0
export PYTHONNOUSERSITE=1
mkdir -p "$STORE/verl-outputs" "$STORE/verl-ckpt"
if [ ! -f "$STORE/gsm8k_verl/train.parquet" ]; then
  $V/python "$ROOT/benchmarks/framework_bench/make_gsm8k_data.py" --store "$STORE"
fi
cd "$ROOT"

$V/python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files=$STORE/gsm8k_verl/train.parquet \
  data.val_files=$STORE/gsm8k_verl/test.parquet \
  data.train_batch_size=2 \
  data.max_prompt_length=512 \
  data.max_response_length=4096 \
  data.filter_overlong_prompts=False \
  data.truncation=left \
  data.dataloader_num_workers=0 \
  data.val_batch_size=8 \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.model.path=$STORE/models/Qwen3-1.7B \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.model.use_fused_kernels=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.total_training_steps=11 \
  actor_rollout_ref.actor.ppo_mini_batch_size=2 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.actor.use_dynamic_bsz=False \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.max_num_seqs=16 \
  actor_rollout_ref.rollout.max_model_len=4608 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=TRITON_ATTN \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False \
  reward_model.enable=False \
  reward.custom_reward_function.path=$ROOT/benchmarks/framework_bench/verl_gsm8k_reward.py \
  reward.custom_reward_function.name=compute_score \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.total_epochs=0.25 \
  trainer.val_before_train=False \
  trainer.test_freq=-1 \
  trainer.save_freq=-1 \
  trainer.logger=['console'] \
  trainer.project_name=forge-compare \
  trainer.experiment_name=verl-grpo-long \
  trainer.default_local_dir=$STORE/verl-ckpt \
  hydra.run.dir=$STORE/verl-outputs "$@"
