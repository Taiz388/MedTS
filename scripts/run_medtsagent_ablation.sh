#!/usr/bin/env bash
set -euo pipefail

MODEL=${1:-Qwen3-8B}
RUN_ID=${2:-${MODEL}_medtsagent_$(date +%Y%m%d_%H%M)}
DATA_ROOT=${DATA_ROOT:-/root/autodl-tmp/MedTSdata}
MODELS_ROOT=${MODELS_ROOT:-/root/autodl-tmp/models}
BACKEND=${BACKEND:-vllm}

for VARIANT in full no_dynamic_branch no_temporal_summary no_disease_panels no_target_calibration; do
  medts benchmark run \
    --mode medtsagent \
    --model "${MODEL}" \
    --backend "${BACKEND}" \
    --data-root "${DATA_ROOT}" \
    --models-root "${MODELS_ROOT}" \
    --run-id "${RUN_ID}_${VARIANT}" \
    --medtsagent-variant "${VARIANT}"
done
