#!/usr/bin/env bash
# Stage 2: joint SFT of the VLM backbone and the IntentLoc head.
# Recipe of the released IntentLoc-GUI-7B: initialized from stage 1 (step 16000),
# 1 epoch over GUI-Actor data x1 + additional grounding data x2, global batch 64
# (8 GPUs x 4 x grad-accum 2), linear schedule with 10% warmup and three learning
# rates: backbone 5e-6, IntentLoc head 1e-6, crosshair MLPs / scales 5e-5.
# Loss = 1.0 x LM (action text) + 0.5 x patch + 0.1 x crosshair
# (crosshair : patch = 0.2, i.e. lambda_crosshair = 0.2 in the paper).
# The released checkpoint is step 20000 of 22113.
#
# Usage: GUI_ACTOR_DATA=... INTENTLOC_EXTRA_DATA=... STAGE1_CKPT=... bash scripts/train_stage2_sft.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export JITTOR_HOME="${JITTOR_HOME:-$HOME/.cache/jittor}"   # compiled-kernel cache

STAGE1_CKPT="${STAGE1_CKPT:-checkpoints/intentloc_gui_7b_stage1/checkpoint-16000}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/intentloc_gui_7b_stage2}"
DATA_CONFIG="${DATA_CONFIG:-configs/data/gui_actor_data_plus_extra.yaml}"
NUM_GPUS="${NUM_GPUS:-8}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
MPIRUN_ARGS="${MPIRUN_ARGS:-}"   # e.g. --allow-run-as-root for Open MPI 5 as root

mpirun ${MPIRUN_ARGS:-} -np "${NUM_GPUS}" python train.py \
  --model_name_or_path "${STAGE1_CKPT}" \
  --data_path "${DATA_CONFIG}" \
  --output_dir "${OUTPUT_DIR}" \
  --tune_backbone True \
  --lm_loss_weight 1.0 \
  --patch_loss_weight 0.5 \
  --crosshair_loss_weight 0.1 \
  --learning_rate 5e-6 \
  --learning_rate_head 1e-6 \
  --learning_rate_crosshair 5e-5 \
  --lr_scheduler_type linear \
  --warmup_ratio 0.1 \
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
