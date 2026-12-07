#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Installing uv (if missing) ==="
if ! command -v uv &> /dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "=== 2. Syncing project dependencies ==="
uv sync

echo "=== 3. Installing vLLM (Linux CUDA) ==="
uv pip install vllm

echo "=== 4. Verifying GPU & PyTorch CUDA ==="
uv run python scripts/check_env.py

echo "=== 5. Preparing dataset splits (if not already present) ==="
if [ ! -d "data/processed/bitext_qwen_splits" ]; then
  uv run python -m e_commerce.data_prep
else
  echo "data/processed/bitext_qwen_splits already exists, skipping."
fi

echo "=== Setup complete! ==="
