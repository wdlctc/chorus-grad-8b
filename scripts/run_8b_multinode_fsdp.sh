#!/usr/bin/env bash
# Multi-node FSDP HYBRID_SHARD launch (e.g., 4 nodes x 8 GPUs = 32x H100 / B200)
set -euo pipefail

NNODES=${NNODES:?Set NNODES, e.g. 4}
NODE_RANK=${NODE_RANK:?Set NODE_RANK, 0..NNODES-1}
MASTER_ADDR=${MASTER_ADDR:?Set MASTER_ADDR}
MASTER_PORT=${MASTER_PORT:-29500}
CONFIG=${CONFIG:-configs/llama8b_chorus_grad.yaml}
TRAIN_DATA=${TRAIN_DATA:?Set TRAIN_DATA glob}
OUT_DIR=${OUT_DIR:-runs/chorus_grad_8b_multinode}
TOTAL_STEPS=${TOTAL_STEPS:-38147}   # 38,147 * 4.19M tok/step = 160B tokens (20 TPP Chinchilla)
GPU_TFLOPS=${GPU_TFLOPS:-989.0}

export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
export NCCL_CROSS_NIC=${NCCL_CROSS_NIC:-1}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# At 32 GPUs: 32 * micro_bs 2 * grad_accum 32 * seq 2048 = 4,194,304 tok/step (4.19M tok/step)
torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node=8 \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  train_8b.py \
  --config "${CONFIG}" \
  --train_data "${TRAIN_DATA}" \
  --out_dir "${OUT_DIR}" \
  --micro_bs 2 \
  --grad_accum 32 \
  --total_steps "${TOTAL_STEPS}" \
  --warmup_steps 1000 \
  --lr 3e-4 \
  --ple_lr_mult 3.0 \
  --hybrid_shard \
  --grad_ckpt \
  --compile \
  --save_final \
  --gpu_peak_tflops "${GPU_TFLOPS}"
