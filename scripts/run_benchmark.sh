#!/usr/bin/env bash
set -euo pipefail

MODEL=${1:-Qwen3-8B}
MODE=${2:-llm}
RUN_ID=${3:-${MODEL}_${MODE}_$(date +%Y%m%d_%H%M)}
DATA_ROOT=${DATA_ROOT:-/root/autodl-tmp/MedTSdata}
MODELS_ROOT=${MODELS_ROOT:-/root/autodl-tmp/models}
BACKEND=${BACKEND:-vllm}

medts benchmark run \
  --mode "${MODE}" \
  --model "${MODEL}" \
  --backend "${BACKEND}" \
  --data-root "${DATA_ROOT}" \
  --models-root "${MODELS_ROOT}" \
  --run-id "${RUN_ID}"
