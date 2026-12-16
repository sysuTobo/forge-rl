#!/bin/bash
# Download Qwen3-1.7B and the OPUS-100 en-zh parquet files into $FORGE_RL_STORE.
set -euo pipefail

ROOT=${FORGE_RL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
STORE=${FORGE_RL_STORE:-$ROOT/assets}
VENV=${FORGE_RL_VENV:-$ROOT/.venv}
export HF_HOME=$STORE/hf
export HF_DATASETS_CACHE=$STORE/hf/datasets
export PYTHONPATH=$ROOT
V=$VENV/bin
mkdir -p "$STORE/models/Qwen3-1.7B" "$STORE/data/raw"

# Qwen3-1.7B via ModelScope's CDN with parallel ranges.
$V/python "$ROOT/scripts/download_parallel.py" \
  --url-base https://modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master \
  --dest "$STORE/models/Qwen3-1.7B" --threads 16 \
  --files model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
          config.json generation_config.json merges.txt model.safetensors.index.json \
          tokenizer.json tokenizer_config.json vocab.json

# OPUS-100 en-zh parquet (Hugging Face Range download).
B="https://huggingface.co/datasets/Helsinki-NLP/opus-100/resolve/refs%2Fconvert%2Fparquet/en-zh"
for s in train test validation; do
  $V/python "$ROOT/scripts/download_parallel.py" \
    --url-base "$B/$s" --dest "$STORE/data/raw/$s" --files 0000.parquet --threads 16
done

STORE="$STORE" $V/python - <<'PY'
import os
from forge_rl.data import ensure_opus100

print(ensure_opus100(os.path.join(os.environ["STORE"], "data"), 5000, 500, 0))
PY
