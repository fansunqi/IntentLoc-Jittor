#!/usr/bin/env bash
# Usage: bash scripts/eval_screenspot_pro.sh <checkpoint> <ScreenSpot-Pro root> [gpu_id] [save_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"
MODEL="${1:?checkpoint path or HF repo id required}"
DATA="${2:?ScreenSpot-Pro root (images/ + annotations/all.json) required}"
GPU="${3:-0}"
SAVE="${4:-results/screenspot_pro/$(basename "${MODEL}")}"
CUDA_VISIBLE_DEVICES="${GPU}" python eval/screenspot_pro.py \
  --model_name_or_path "${MODEL}" \
  --data_path "${DATA}" \
  --save_path "${SAVE}"
