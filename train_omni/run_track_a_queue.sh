#!/usr/bin/env bash
set -euo pipefail

echo "================================================================="
echo "[track-a] Stage 1/2: XDNA-Omni-2x (540p->1080p) + Viewmodel Aug"
echo "[track-a] Started at $(date -Iseconds)"
echo "================================================================="

python3 -u /workspace/src_omni/train_omni_2x.py \
  --sr-data-dir /workspace/data_sr/packed \
  --vfi-data-dir /workspace/data/packed \
  --out-dir /workspace/runs/xdna_omni_2x_v1 \
  --batch-size "${BATCH_SIZE:-24}" \
  --workers "${WORKERS:-10}" \
  --epoch-samples "${EPOCH_SAMPLES:-18000}" \
  --fp-epochs "${FP_EPOCHS:-38}" \
  --qat-epochs "${QAT_EPOCHS:-14}" \
  --lr "${LR:-6.0e-4}" \
  --qat-lr "${QAT_LR:-6.0e-5}" \
  --w-dists "${W_DISTS:-0.38}" \
  --w-vgg "${W_VGG:-0.09}" \
  --w-fft "${W_FFT:-0.09}" \
  --w-temp-warp "${W_TEMP_WARP:-0.40}" \
  --viewmodel-prob "${VIEWMODEL_PROB:-0.32}"

echo "================================================================="
echo "[track-a] Stage 2/2: XDNA-TSR-1.5x v3 Perceptual Fine-Tune"
echo "[track-a] Started at $(date -Iseconds)"
echo "================================================================="

python3 -u /workspace/src_sr/train_sr_v3_perceptual.py \
  --data-dir /workspace/data_sr/packed \
  --init-fp-ckpt /workspace/runs/xdna_tsr_v2_fast/best_fp.pt \
  --out-dir /workspace/runs/xdna_tsr_v3_perceptual \
  --batch-size "${TSR_BATCH_SIZE:-24}" \
  --workers "${WORKERS:-10}" \
  --epoch-samples "${TSR_EPOCH_SAMPLES:-16000}" \
  --fp-epochs "${TSR_FP_EPOCHS:-12}" \
  --qat-epochs "${TSR_QAT_EPOCHS:-8}" \
  --lr 1.5e-4 \
  --qat-lr 3.5e-5 \
  --w-dists 0.38 \
  --w-vgg 0.09 \
  --w-fft 0.09

echo "================================================================="
echo "[track-a] BOTH STAGES FINISHED CLEANLY at $(date -Iseconds)"
ls -lh /workspace/runs/xdna_omni_2x_v1/xdna_omni_2x_480x272_int8.onnx /workspace/runs/xdna_tsr_v3_perceptual/xdna_tsr_15x_640x360_int8.onnx
echo "================================================================="
