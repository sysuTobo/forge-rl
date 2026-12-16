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
COMMON="--model-dir $STORE/models/Qwen3-1.7B --data-dir $STORE/data --steps 2 \
  --prompts 2 --group 2 --max-prompt 128 --max-new 16 --tmax 256 --lr 1e-5 \
  --loss cispo --eval-every 0 --eval-n 4 --save-every 0"
$V/python -m forge_rl.train --mode aligned $COMMON --out "$STORE/runs/smoke_aligned"
$V/python -m forge_rl.train --mode normal  $COMMON --out "$STORE/runs/smoke_normal"
