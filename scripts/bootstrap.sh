#!/bin/bash
# Create a local virtual environment and install the demo dependencies.
set -euo pipefail

ROOT=${FORGE_RL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
VENV=${FORGE_RL_VENV:-$ROOT/.venv}
PYTHON=${PYTHON:-python3}

mkdir -p "$ROOT"
if [ ! -x "$VENV/bin/python" ]; then
  "$PYTHON" -m venv "$VENV"
fi
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$ROOT/.cache/pip}
$VENV/bin/pip install -q --no-cache-dir --upgrade pip
$VENV/bin/pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
$VENV/bin/pip install -q --no-cache-dir transformers datasets sacrebleu safetensors \
  huggingface_hub "numpy<2.4" pytest tqdm
$VENV/bin/python -c "import torch,triton; print('TORCH',torch.__version__,'TRITON',triton.__version__,'CUDA',torch.cuda.is_available())"
