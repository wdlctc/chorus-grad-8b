#!/usr/bin/env bash
# Single-node 8x H100 / 8x B200 FSDP FULL_SHARD launch for CHORUS-GRAD 8B
set -euo pipefail

CONFIG=${CONFIG:-configs/llama8b_chorus_grad.yaml}
TRAIN_DATA=${TRAIN_DATA:?Please set TRAIN_DATA glob, e.g. /data/train_*.bin}
OUT_DIR=${OUT_DIR:-runs/chorus_grad_8b_1node}
TOTAL_STEPS=${TOTAL_STEPS:-19073}   # 19,073 steps * 524,288 tok = 10B tokens (scaling-law proof)
GPU_TFLOPS=${GPU_TFLOPS:-989.0}     # 989.0 (H100 SXM) or 2250.0 (B200 SXM)

# Global batch = 8 GPUs * micro_bs 2 * grad_accum 16 * seq 2048 = 524,288 tok/step
torchrun --standalone --nproc_per_node=8 train_8b.py \
  --config "${CONFIG}" \
  --train_data "${TRAIN_DATA}" \
  --out_dir "${OUT_DIR}" \
  --micro_bs 2 \
  --grad_accum 16 \
  --total_steps "${TOTAL_STEPS}" \
  --warmup_steps 500 \
  --lr 3e-4 \
  --ple_lr_mult 3.0 \
  --grad_ckpt \
  --compile \
  --save_final \
  --gpu_peak_tflops "${GPU_TFLOPS}"
