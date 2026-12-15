#!/usr/bin/env python3
"""
Multi-node FSDP pretraining script for CHORUS-GRAD 8B (and Standard 8B control).
Supports:
  - PyTorch FSDP FULL_SHARD (1 node) and HYBRID_SHARD (multi-node)
  - Separate 3x LR / 0.0 WD optimizer group for sparse Chorus-PLE tables
  - WSD learning rate schedule (warmup -> stable plateau -> linear cooldown)
  - Activation checkpointing + torch.compile + live MFU & ETA logging
  - Exact algebraic serving fold & sharded BF16 safetensors export
"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from src.model_8b import ChorusGrad8BConfig, ChorusGrad8BLM, ChorusPLEBank, TransformerBlock


class MemmapShardDataset:
    """Zero-copy uint16/uint32 token shard stream with deterministic per-rank sharding."""

    def __init__(self, pattern: str, seq_len: int, rank: int, world_size: int, dtype=np.uint16):
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No token shards matched pattern: {pattern}")
        self.arrays = [np.memmap(f, dtype=dtype, mode="r") for f in files]
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.total_tokens = sum(len(a) for a in self.arrays)
        self.cursor = rank * (seq_len + 1)

    def next_batch(self, batch_size: int, device: torch.device):
        xs, ys = [], []
        stride = self.world_size * (self.seq_len + 1)
        for _ in range(batch_size):
            pos = self.cursor % (self.total_tokens - self.seq_len - 2)
            self.cursor += stride
            # Locate shard
            rem = pos
            for arr in self.arrays:
                if rem + self.seq_len + 1 < len(arr):
                    chunk = np.asarray(arr[rem : rem + self.seq_len + 1], dtype=np.int64)
                    xs.append(chunk[:-1])
                    ys.append(chunk[1:])
                    break
                rem -= len(arr)
            else:
                chunk = np.asarray(self.arrays[0][: self.seq_len + 1], dtype=np.int64)
                xs.append(chunk[:-1])
                ys.append(chunk[1:])
        x = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True)
        y = torch.from_numpy(np.stack(ys)).to(device, non_blocking=True)
        return x, y


def wsd_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    cooldown_start = int(total_steps * 0.80)
    if step < cooldown_start:
        return peak_lr
    prog = float(step - cooldown_start) / float(max(1, total_steps - cooldown_start))
    return peak_lr * (1.0 - (1.0 - min_ratio) * min(max(prog, 0.0), 1.0))


def build_optimizer(model: FSDP, lr: float, ple_lr_mult: float, wd: float):
    ple_params, decay_params, nodecay_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "ple_bank" in name:
            ple_params.append(p)
        elif p.ndim >= 2 and "norm" not in name and "sig_" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    groups = [
        {"params": decay_params, "lr": lr, "weight_decay": wd, "lr_mult": 1.0},
        {"params": nodecay_params, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    if ple_params:
        groups.append({"params": ple_params, "lr": lr * ple_lr_mult, "weight_decay": 0.0, "lr_mult": ple_lr_mult})
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=torch.cuda.is_available())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to YAML model config")
    p.add_argument("--train_data", type=str, default="", help="Glob for train *.bin shards (empty => synthetic bench)")
    p.add_argument("--val_data", type=str, default="", help="Path to val.bin")
    p.add_argument("--token_dtype", type=str, default="uint16", choices=["uint16", "uint32"])
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--micro_bs", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--total_steps", type=int, default=1000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ple_lr_mult", type=float, default=3.0)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--hybrid_shard", action="store_true", help="Use HYBRID_SHARD across multi-node clusters")
    p.add_argument("--grad_ckpt", action="store_true", help="Enable per-block activation checkpointing")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on FSDP model")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_final", action="store_true")
    p.add_argument("--gpu_peak_tflops", type=float, default=989.0, help="989 for H100 SXM, 2250 for B200 SXM")
    args = p.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    with open(args.config) as f:
        cfg = ChorusGrad8BConfig(**yaml.safe_load(f))

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "config.json", "w") as f:
            json.dump(cfg.__dict__, f, indent=2)

    raw_model = ChorusGrad8BLM(cfg)
    summary = raw_model.param_summary()
    n_active = summary["active_non_offloadable"]
    if rank == 0:
        print(
            f"[CHORUS-GRAD-8B] world={world_size} | active={n_active/1e9:.3f}B | "
            f"ple_host={summary['ple_offloadable_host']/1e9:.3f}B | "
            f"ple_gates={summary['ple_active_gates']/1e6:.1f}M",
            flush=True,
        )

    auto_wrap = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={TransformerBlock, ChorusPLEBank},
    )
    mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16)
    shard_strat = ShardingStrategy.HYBRID_SHARD if args.hybrid_shard else ShardingStrategy.FULL_SHARD
    model = FSDP(
        raw_model,
        auto_wrap_policy=auto_wrap,
        mixed_precision=mp,
        sharding_strategy=shard_strat,
        device_id=device,
        use_orig_params=True,
        limit_all_gathers=True,
    )

    if args.grad_ckpt:
        wrapper = functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
        apply_activation_checkpointing(model, checkpoint_wrapper_fn=wrapper, check_fn=lambda m: isinstance(m, TransformerBlock))

    if args.compile:
        model = torch.compile(model)

    opt = build_optimizer(model, args.lr, args.ple_lr_mult, args.weight_decay)

    dt = np.uint16 if args.token_dtype == "uint16" else np.uint32
    ds = MemmapShardDataset(args.train_data, cfg.max_seq_len, rank, world_size, dtype=dt) if args.train_data else None

    tokens_per_step = world_size * args.micro_bs * args.grad_accum * cfg.max_seq_len
    flops_per_tok = 6.0 * n_active + 12.0 * cfg.n_layers * cfg.d_model * cfg.max_seq_len
    metrics_f = open(out_dir / "metrics.jsonl", "a") if rank == 0 else None

    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    model.train()

    for step in range(1, args.total_steps + 1):
        cur_lr = wsd_lr(step - 1, args.total_steps, args.warmup_steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = cur_lr * g["lr_mult"]

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            if ds is not None:
                x, y = ds.next_batch(args.micro_bs, device)
            else:
                x = torch.randint(0, cfg.vocab_size, (args.micro_bs, cfg.max_seq_len), device=device)
                y = torch.randint(0, cfg.vocab_size, (args.micro_bs, cfg.max_seq_len), device=device)
            loss = model(x, y)["loss"] / float(args.grad_accum)
            loss.backward()
            loss_acc += float(loss.detach().item())

        grad_norm = model.clip_grad_norm_(1.0)
        opt.step()

        if step % args.log_every == 0 or step == 1 or step == args.total_steps:
            torch.cuda.synchronize()
            elapsed = time.time() - t_start
            tok_total = step * tokens_per_step
            tps = tok_total / max(elapsed, 1e-6)
            tflops_per_gpu = (tps * flops_per_tok) / world_size / 1e12
            mfu = 100.0 * tflops_per_gpu / args.gpu_peak_tflops
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            if rank == 0:
                rec = {
                    "step": step,
                    "tokens_B": tok_total / 1e9,
                    "lr": cur_lr,
                    "loss": round(loss_acc, 4),
                    "grad_norm": round(float(grad_norm), 3),
                    "ktok_s": round(tps / 1e3, 1),
                    "tflops_gpu": round(tflops_per_gpu, 1),
                    "mfu_pct": round(mfu, 1),
                    "peak_gb": round(peak_gb, 2),
                }
                print(
                    f"step {step:6d}/{args.total_steps} | tok={rec['tokens_B']:.3f}B | loss={rec['loss']:.4f} | "
                    f"{rec['ktok_s']:6.1f} ktok/s | {rec['tflops_gpu']:.0f} TF/gpu ({rec['mfu_pct']:.1f}% MFU) | "
                    f"VRAM={rec['peak_gb']:.1f}GB",
                    flush=True,
                )
                metrics_f.write(json.dumps(rec) + "\n")
                metrics_f.flush()

    if args.save_final:
        save_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_cfg):
            full_sd = model.state_dict()
        if rank == 0:
            # Export algebraically folded BF16 checkpoint
            export_model = ChorusGrad8BLM(cfg)
            export_model.load_state_dict(full_sd, strict=True)
            export_model.fold_for_serving()
            torch.save(
                {"step": args.total_steps, "config": cfg.__dict__, "state_dict": export_model.state_dict()},
                out_dir / "served_model_zero_overhead.pt",
            )
            print(f"Saved algebraically folded serving checkpoint to {out_dir / 'served_model_zero_overhead.pt'}", flush=True)

    if metrics_f:
        metrics_f.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
