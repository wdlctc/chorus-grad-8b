#!/usr/bin/env python3
"""
Exact 8B CHORUS-GRAD vs Standard-8B FLOPs, per-GPU FSDP VRAM, and wall-clock runtime estimator.
"""
import argparse


GPU_SPECS = {
    "h100": {"name": "H100 SXM 80GB", "peak_tflops": 989.0, "vram_gb": 80.0, "default_mfu": 0.42},
    "h800": {"name": "H800 SXM 80GB", "peak_tflops": 989.0, "vram_gb": 80.0, "default_mfu": 0.40},
    "b200": {"name": "B200 SXM 192GB", "peak_tflops": 2250.0, "vram_gb": 192.0, "default_mfu": 0.42},
}


def compute_8b_params(vocab: int, n_layers=32, d=4096, n_q=32, n_kv=8, d_ff=14336,
                      ple_params=1_000_000_000, grad_tie_rank=256):
    dh = d // n_q
    per_layer = d * (n_q * dh + 2 * n_kv * dh + d) + 3 * d * d_ff + 2 * d
    backbone = n_layers * per_layer
    emb = vocab * d
    std_tied = backbone + emb
    # CHORUS-GRAD active adapters: 16 odd layers * (256->4096 k + 256->4096 v) + grad_tie U,V
    ple_gates = (n_layers // 2) * (2 * 256 * d + 2 * d)
    grad_tie = (vocab + d) * grad_tie_rank
    chorus_active = std_tied + ple_gates
    chorus_total_train = chorus_active + ple_params + grad_tie
    return {
        "backbone": backbone,
        "emb": emb,
        "std_tied": std_tied,
        "chorus_active": chorus_active,
        "ple_offloadable": ple_params,
        "chorus_total_train": chorus_total_train,
    }


def estimate_vram_gb(total_params: int, ngpus: int, seq_len: int, micro_bs: int,
                     n_layers=32, d=4096, grad_ckpt=True):
    # FSDP FULL_SHARD: 16 bytes/param (bf16 param + fp32 master + fp32 m,v) sharded across min(ngpus, 8) or ngpus
    shard_div = ngpus
    states_gb = (total_params * 16.0 / shard_div) / 1e9
    # Unsharded working layer + comm buffer (~3x one layer in bf16)
    working_gb = 3.2
    # Activations (with per-block AC: only layer inputs + 1 recomputed block; chunked CE avoids [B*S,V] peak!)
    if grad_ckpt:
        act_gb = (micro_bs * seq_len * d * 2.0 * (n_layers + 8)) / 1e9
    else:
        act_gb = (micro_bs * seq_len * d * 2.0 * n_layers * 14.0) / 1e9
    chunk_ce_gb = (1024 * 128256 * 4.0 * 2.0) / 1e9  # ~1.05 GB
    return states_gb + working_gb + act_gb + chunk_ce_gb


def fmt_time(hours: float) -> str:
    if hours < 48.0:
        return f"{hours:5.1f} h"
    return f"{hours / 24.0:5.1f} d ({hours:.0f}h)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", choices=list(GPU_SPECS.keys()), default="h100")
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--tokens_b", type=float, default=160.0, help="Training tokens in Billions")
    ap.add_argument("--vocab", type=int, default=128256)
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--micro_bs", type=int, default=2)
    ap.add_argument("--mfu", type=float, default=None)
    ap.add_argument("--ple_b", type=float, default=1.0, help="Offloadable Chorus-PLE size in Billions")
    args = ap.parse_args()

    spec = GPU_SPECS[args.gpu]
    mfu = args.mfu if args.mfu is not None else spec["default_mfu"]
    ps = compute_8b_params(args.vocab, ple_params=int(args.ple_b * 1e9))

    flops_tok = 6.0 * ps["chorus_active"] + 12.0 * 32 * 4096 * args.seq_len
    sustained_tflops = spec["peak_tflops"] * mfu
    tps = (args.gpus * sustained_tflops * 1e12) / flops_tok
    hours = (args.tokens_b * 1e9) / tps / 3600.0
    gpu_hours = hours * args.gpus

    vram_std = estimate_vram_gb(ps["std_tied"], args.gpus, args.seq_len, args.micro_bs, grad_ckpt=True)
    vram_cg = estimate_vram_gb(ps["chorus_total_train"], args.gpus, args.seq_len, args.micro_bs, grad_ckpt=True)

    print(f"=== CHORUS-GRAD 8B Estimate ({args.gpus}x {spec['name']}, MFU={mfu*100:.0f}%) ===")
    print(f"  Vocab={args.vocab:,} | SeqLen={args.seq_len} | Active={ps['chorus_active']/1e9:.3f}B | Offloadable PLE={args.ple_b:.2f}B")
    print(f"  FLOPs/token       : {flops_tok/1e9:.2f} GFLOPs/tok")
    print(f"  Throughput        : {tps/1e3:.1f} ktok/s ({sustained_tflops:.0f} TFLOP/s per GPU)")
    print(f"  Wall-clock ({args.tokens_b:.0f}B) : {fmt_time(hours)}  ({gpu_hours:,.0f} GPU-hours)")
    print(f"  Est Peak VRAM/GPU : Std-8B ~{vram_std:.1f} GB | CHORUS-GRAD-8B ~{vram_cg:.1f} GB (limit {spec['vram_gb']:.0f} GB)")


if __name__ == "__main__":
    main()
