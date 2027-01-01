#!/usr/bin/env bash
set -euo pipefail

FP_EPOCHS="${FP_EPOCHS:-14}"
QAT_EPOCHS="${QAT_EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
WORKERS="${WORKERS:-10}"
EPOCH_SAMPLES="${EPOCH_SAMPLES:-16000}"
LR_G="${LR_G:-1.5e-4}"
LR_D="${LR_D:-1.0e-4}"
QAT_LR_G="${QAT_LR_G:-3.5e-5}"
QAT_LR_D="${QAT_LR_D:-2.0e-5}"
W_DISTS="${W_DISTS:-0.38}"
W_VGG="${W_VGG:-0.09}"
W_FFT="${W_FFT:-0.09}"
W_GAN="${W_GAN:-0.0}"
W_GAN_QAT="${W_GAN_QAT:-0.0}"
W_TEMP_WARP="${W_TEMP_WARP:-0.40}"
OUT_DIR="${OUT_DIR:-/workspace/runs/xdna_omni_v2}"
MAX_STEPS="${MAX_STEPS:-0}"

echo "[omni-v2] Starting XDNA-Omni v2 Perceptual + Anti-Shimmer Fine-Tune at $(date -Iseconds)"
echo "[omni-v2] Config: bs=${BATCH_SIZE} workers=${WORKERS} ep=${FP_EPOCHS}+${QAT_EPOCHS} samples/ep=${EPOCH_SAMPLES} out=${OUT_DIR}"

EXTRA_ARGS=()
if [ -n "${RESUME:-}" ]; then
  EXTRA_ARGS+=(--resume "${RESUME}")
fi
if [ "${MAX_STEPS}" != "0" ]; then
  EXTRA_ARGS+=(--max-steps "${MAX_STEPS}")
fi

python3 -u /workspace/src_omni/train_omni_v2.py \
  --sr-data-dir /workspace/data_sr/packed \
  --vfi-data-dir /workspace/data/packed \
  --init-fp-ckpt /workspace/runs/xdna_omni_v1/best_fp.pt \
  --v1-qat-ckpt /workspace/runs/xdna_omni_v1/best_qat.pt \
  --out-dir "${OUT_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  --epoch-samples "${EPOCH_SAMPLES}" \
  --fp-epochs "${FP_EPOCHS}" \
  --qat-epochs "${QAT_EPOCHS}" \
  --lr-g "${LR_G}" \
  --lr-d "${LR_D}" \
  --qat-lr-g "${QAT_LR_G}" \
  --qat-lr-d "${QAT_LR_D}" \
  --w-dists "${W_DISTS}" \
  --w-vgg "${W_VGG}" \
  --w-fft "${W_FFT}" \
  --w-gan "${W_GAN}" \
  --w-gan-qat "${W_GAN_QAT}" \
  --w-temp-warp "${W_TEMP_WARP}" \
  "${EXTRA_ARGS[@]}"

echo "[omni-v2] Finished cleanly at $(date -Iseconds)"
ls -lh "${OUT_DIR}/"
