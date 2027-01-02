#!/usr/bin/env bash
# Sequential RTX 5090 training queue on KonradPC:
#   1. XDNA-Omni Quality v3 (720p -> 1080p TrueType HUD/Text + Held-Viewmodel fine-tune, 8 FP + 6 QAT)
#   2. XDNA-Omni 1440p      (native 720p -> 1440p 2.0x fused SR+FG warm-started from Quality v3, 18 FP + 10 QAT)
set -euo pipefail

export TORCH_HOME=/workspace/.torch_cache
mkdir -p /workspace/runs/xdna_omni_v3_hud /workspace/runs/xdna_omni_1440p

echo "========================================================================="
echo "[queue] Stage 1/2: XDNA-Omni Quality v3 QAT (from converged best_fp.pt, q=0.9995)"
echo "========================================================================="
python3 -u src_omni/train_omni_v3_hud.py \
  --sr-data-dir /workspace/data_sr/packed \
  --vfi-data-dir /workspace/data/packed \
  --init-fp-ckpt /workspace/runs/xdna_omni_v3_hud/best_fp.pt \
  --v2-qat-ckpt /workspace/runs/xdna_omni_v2/best_qat.pt \
  --out-dir /workspace/runs/xdna_omni_v3_hud \
  --batch-size 20 \
  --workers 10 \
  --epoch-samples 14400 \
  --fp-epochs 0 \
  --qat-epochs 8 \
  --lr 1.5e-4 \
  --qat-lr 4.0e-5 \
  --hud-prob 0.55 \
  --viewmodel-prob 0.32

echo "========================================================================="
echo "[queue] Stage 2/2: XDNA-Omni 1440p (native 720p->1440p 2.0x Fused SR+FG)"
echo "========================================================================="
python3 -u src_omni/train_omni_1440p.py \
  --sr-data-dir /workspace/data_sr/packed \
  --vfi-data-dir /workspace/data/packed \
  --init-omni-ckpt /workspace/runs/xdna_omni_v3_hud/best_fp.pt \
  --out-dir /workspace/runs/xdna_omni_1440p \
  --batch-size 20 \
  --workers 10 \
  --epoch-samples 16000 \
  --fp-epochs 18 \
  --qat-epochs 10 \
  --lr 3.2e-4 \
  --head-lr-mult 2.5 \
  --qat-lr 4.5e-5 \
  --hud-prob 0.50 \
  --viewmodel-prob 0.32

echo "========================================================================="
echo "[queue] ALL STAGES COMPLETE!"
echo "========================================================================="
ls -lh /workspace/runs/xdna_omni_v3_hud/xdna_omni_v1_640x360_int8.onnx \
       /workspace/runs/xdna_omni_1440p/xdna_omni_1440p_640x360_int8.onnx
