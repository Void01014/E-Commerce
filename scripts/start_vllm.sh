#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-outputs/merged_model}"
PORT="${2:-8000}"

echo "Starting vLLM OpenAI-compatible server for $MODEL_PATH on port $PORT..."
uv run vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --dtype auto \
  --max-model-len 2048
