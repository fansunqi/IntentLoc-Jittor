#!/usr/bin/env bash
# IntentLoc-Embodied stage 2: joint SFT of the VLM backbone and the IntentLoc head.
# Same recipe as the GUI stage 2, on the RoboRefIt training split.
#
# Usage: EMBODIED_DATA=/path/to/Embodied-R1-Dataset STAGE1_CKPT=... bash scripts/train_embodied_stage2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export JITTOR_HOME="${JITTOR_HOME:-$HOME/.cache/jittor}"   # compiled-kernel cache

STAGE1_CKPT="${STAGE1_CKPT:-checkpoints/intentloc_embodied_3b_stage1}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/intentloc_embodied_3b_stage2}"
DATA_CONFIG="${DATA_CONFIG:-configs/data/roborefit_35k.yaml}"
NUM_GPUS="${NUM_GPUS:-2}"

PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
TARGET_DISTRIBUTION="${TARGET_DISTRIBUTION:-uniform}"
MPIRUN_ARGS="${MPIRUN_ARGS:-}"   # e.g. --allow-run-as-root for Open MPI 5 as root

mpirun ${MPIRUN_ARGS:-} -np "${NUM_GPUS}" python train.py \
  --model_name_or_path "${STAGE1_CKPT}" \
  --data_path "${DATA_CONFIG}" \
  --task reg \
  --output_dir "${OUTPUT_DIR}" \
  --use_dual_visual_fusion True \
  --use_crosshair True \
  --target_distribution "${TARGET_DISTRIBUTION}" \
  --gaussian_sigma "${GAUSSIAN_SIGMA:-1.5}" \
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
  --model_max_length 8192 \
  --max_pixels 1605632 \
  --group_by_modality_length False \
  --save_steps 1000 \
  --logging_steps 10 --seed 42 --data_seed 42 \
  "$@"
