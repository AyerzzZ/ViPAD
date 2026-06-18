#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${PROJECT_ROOT}/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
BACKBONE="${BACKBONE:-ViT-L/14@336px}"

VISA_ROOT="${VISA_ROOT:-${REPO_ROOT}/dataset/VisA}"
BTAD_ROOT="${BTAD_ROOT:-${REPO_ROOT}/dataset/BTAD}"
MVTEC_ROOT="${MVTEC_ROOT:-${REPO_ROOT}/dataset/mvtec_anomaly_detection}"

SAVE_PATH="${SAVE_PATH:-${REPO_ROOT}/checkpoints/vipad_multimodal_visa}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/test_results/vipad_multimodal_visa}"
CHECKPOINT_PATH="${SAVE_PATH}/final_model.pth"

echo "Start ViPAD multimodal training"
"${PYTHON_BIN}" train.py \
  --train_data_path "${VISA_ROOT}" \
  --train_dataset visa \
  --save_path "${SAVE_PATH}" \
  --backbone "${BACKBONE}" \
  --device "${DEVICE}" \
  --epoch 15 \
  --batch_size 2 \
  --image_size 518 \
  --enable_text_branch \
  --fusion_mode dynamic \
  --text_align_loss_weight 0.2 \
  --text_map_loss_weight 0.5 \
  --text_fusion_weight 0.35

echo "Start BTAD evaluation"
"${PYTHON_BIN}" test.py \
  --test_data_path "${BTAD_ROOT}" \
  --test_dataset btad \
  --checkpoint_path "${CHECKPOINT_PATH}" \
  --save_path "${RESULT_ROOT}/BTAD" \
  --device "${DEVICE}" \
  --sigma 4

echo "Start MVTec evaluation; dial is ignored by test.py by default"
"${PYTHON_BIN}" test.py \
  --test_data_path "${MVTEC_ROOT}" \
  --test_dataset mvtec \
  --checkpoint_path "${CHECKPOINT_PATH}" \
  --save_path "${RESULT_ROOT}/MVTec_no_dial" \
  --device "${DEVICE}" \
  --sigma 4
