#!/usr/bin/env bash
# Stage 1: warm-start the IntentLoc head with the VLM frozen.
# Recipe of the released IntentLoc-GUI-7B: 1 epoch over the 1.25M GUI-Actor data,
# global batch 64 (8 GPUs x 8), lr 5e-5, cosine schedule, patch + 0.1 x crosshair loss.
#
# Usage: GUI_ACTOR_DATA=/path/to/GUI-Actor-Data bash scripts/train_stage1_warmup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export JITTOR_HOME="${JITTOR_HOME:-$HOME/.cache/jittor}"   # compiled-kernel cache

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/intentloc_gui_7b_stage1}"
DATA_CONFIG="${DATA_CONFIG:-configs/data/gui_actor_data.yaml}"
NUM_GPUS="${NUM_GPUS:-8}"
NUM_LAYERS="${NUM_LAYERS:-4}"   # released checkpoint: 4; main paper setting: 3
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
MPIRUN_ARGS="${MPIRUN_ARGS:-}"   # e.g. --allow-run-as-root for Open MPI 5 as root

mpirun ${MPIRUN_ARGS:-} -np "${NUM_GPUS}" python train.py \
  --model_name_or_path "${BASE_MODEL}" \
  --data_path "${DATA_CONFIG}" \
  --output_dir "${OUTPUT_DIR}" \
  --intentloc_num_layers "${NUM_LAYERS}" \
  --use_dual_visual_fusion True \
  --use_crosshair True \
  --tune_backbone False \
  --lm_loss_weight 0.0 \
  --patch_loss_weight 1.0 \
  --crosshair_loss_weight 0.1 \
  --learning_rate 5e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.03 \
  --weight_decay 0.0 \
  --max_grad_norm 1.0 \
  --num_train_epochs 1 \
  --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --bf16 True \
  --gradient_checkpointing True \
  --model_max_length 24576 \
  --max_pixels 5720064 \
  --group_by_modality_length True \
  --save_steps 2000 \
  --logging_steps 10 \
  --seed 42 \
  "$@"
