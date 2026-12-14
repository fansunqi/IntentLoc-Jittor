#!/usr/bin/env bash
# RoboRefIt (natural-image pointing) evaluation.
# Usage: bash scripts/eval_roborefit.sh <checkpoint> <roborefit root> [gpu_id] [save_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"
MODEL="${1:?checkpoint path or HF repo id required}"
DATA="${2:?RoboRefIt root containing data/test-0000*-of-00002.parquet required}"
GPU="${3:-0}"
SAVE="${4:-results/roborefit/$(basename "${MODEL}")}"
CUDA_VISIBLE_DEVICES="${GPU}" python eval/roborefit.py \
  --model_name_or_path "${MODEL}" \
  --data_file "${DATA}/data/test-00000-of-00002.parquet,${DATA}/data/test-00001-of-00002.parquet" \
  --save_path "${SAVE}"
