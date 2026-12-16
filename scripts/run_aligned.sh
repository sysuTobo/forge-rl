set -euo pipefail
ROOT=${FORGE_RL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
STORE=${FORGE_RL_STORE:-$ROOT/assets}
VENV=${FORGE_RL_VENV:-$ROOT/.venv}
export PYTHONPATH=$ROOT
export HF_HOME=$STORE/hf
export TRITON_CACHE_DIR=$STORE/triton-cache
export TORCHINDUCTOR_CACHE_DIR=$STORE/inductor-cache
export PYTHONNOUSERSITE=1
V=$VENV/bin
mkdir -p "$STORE/runs"
COMMON="--model-dir $STORE/models/Qwen3-1.7B --data-dir $STORE/data --steps 60 \
  --prompts 2 --group 8 --max-prompt 128 --max-new 64 --tmax 256 --lr 1e-5 \
  --loss cispo --eval-every 10 --eval-n 100 --save-every 0"
$V/python -m forge_rl.train --mode aligned $COMMON --out "$STORE/runs/aligned" "$@"
