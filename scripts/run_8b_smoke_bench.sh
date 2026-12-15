#!/usr/bin/env bash
# 5-minute real cluster MFU & VRAM benchmark on 8x H100 / 8x B200 (synthetic tokens)
set -euo pipefail

CONFIG=${CONFIG:-configs/llama8b_chorus_grad.yaml}
NGPU=${NGPU:-8}
GPU_TFLOPS=${GPU_TFLOPS:-989.0}  # Set 2250.0 for B200 SXM

torchrun --standalone --nproc_per_node="${NGPU}" train_8b.py \
  --config "${CONFIG}" \
  --out_dir runs/bench_8b \
  --micro_bs 2 \
  --grad_accum 8 \
  --total_steps 20 \
  --warmup_steps 5 \
  --grad_ckpt \
  --compile \
  --log_every 2 \
  --gpu_peak_tflops "${GPU_TFLOPS}"
