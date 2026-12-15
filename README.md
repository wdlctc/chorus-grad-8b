# CHORUS-GRAD 8B Pretraining (`chorus-grad-8b`)

Production-ready multi-node FSDP pretraining codebase for scaling **`CHORUS-GRAD`** (`Chorus-PLE` + `Gradient-Scaled Residual Tying` + `2-Scalar Generalized Sigsoftmax`, **strictly `1.0×` LM-head inference FLOPs**) to **8B parameters** on **H100 / B200** clusters.

Built directly on the empirical lessons from our 142M → 330M (40 TPP) → 1B Dense (20 TPP) → 1B 8-Expert MoE scaling study ([`wdlctc/chorus-grad`](https://github.com/wdlctc/chorus-grad)):

## Architecture & Micro-Design Schematics

### End-to-End 8B Blueprint (`32L` Backbone + `1.0×` Folded LM Head)
![CHORUS-GRAD 8B Architecture Overview](assets/diagrams/arch_overview_8b.png)

### Algorithm Micro-Designs (Modules A–D)
![CHORUS-GRAD 8B Algorithm Micro-Designs](assets/diagrams/micro_designs_algorithm.png)

### 8B Multi-Node Systems Micro-Designs (Modules E–G)
![CHORUS-GRAD 8B Systems Micro-Designs](assets/diagrams/micro_designs_systems_8b.png)

> Regenerate all PNG & vector PDF diagrams via `python3 tools/generate_arch_diagrams.py`.

---

## Key Architectural & Systems Upgrades for 8B

1. **Clean Pareto Core (No Byte-CNN)**: Our 142M factorial ablation proved `Chorus-PLE + Grad-Tied Residual + 2-Scalar Generalized Sigsoftmax` is the highest-throughput, lowest-loss Pareto optimum (`2.9986`), dropping Byte-CNN's training overhead completely.
2. **Chunked Memory-Efficient Generalized Sigsoftmax**: Computes $\log p_v = z_v + \log\sigma(\alpha z_v + \gamma) - \log Z$ over sequence chunks (`chunk_size=1024`), cutting peak `[B*S, V]` FP32 logit memory by **`>16 GB/GPU`** at $V = 128\text{k}$ while keeping exact backward gradients.
3. **FSDP `FULL_SHARD` / `HYBRID_SHARD` + Sharded `Chorus-PLE`**: Shards both Transformer blocks and the `1.0B–2.0B` DRAM-offloadable `Chorus-PLE` memory bank across GPUs (`+2.0 GB/GPU` on 8×GPU), cutting 1B DDP's `~30%` sparse-table communication overhead down to **`<6–8%`** at 8B.
4. **In-Place Algebraic Serving Fold to BF16 `safetensors`**: Exports `model.safetensors` with `train_only_extra = 0` and strictly `1.0×` LM-head FLOPs.

---

## 8B Architecture & VRAM Budget (`L=32, d=4096, GQA 32/8, d_ff=14336`)

| Variant | Vocab $V$ | Active Backbone | Offloadable `Chorus-PLE` | Active Overhead | Est. Peak VRAM (8×H100 FSDP + AC, `S=2048`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Std-8B` (Tied) | `50,304` / `128,256` | `7.19B` / `7.50B` | `0` | `0%` | `~38–44 GB / GPU` |
| **`CHORUS-GRAD-8B`** | `50,304` / `128,256` | `7.22B` / `7.54B` | `1.0B` (16 odd layers) | `+0.45%` active (`0` LM-head FLOPs) | `~42–50 GB / GPU` |

---

## Wall-Clock Runtime Estimate (`N=7.5B`, `S=2048`, `48.2 GFLOPs/tok`)

Assuming sustained **`42%` MFU** (`~415 TFLOP/s` per H100 SXM, `~945 TFLOP/s` per B200 SXM with `FSDP + torch.compile + FA2/SDPA + chunked Sigsoftmax`):

| Cluster | Est. Throughput | `10B` tok (Scaling Law) | `80B` tok (10 TPP) | `160B` tok (20 TPP Chinchilla) | `320B` tok (40 TPP) | `1T` tok (Production) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **8× H100** (1 node) | `~68.8 ktok/s` | `40.3 h` (`1.7 d`) | `13.4 d` | `26.9 d` | `53.8 d` | `168 d` |
| **16× H100** (2 nodes) | `~134.4 ktok/s` | `20.7 h` | `6.9 d` | `13.8 d` | `27.6 d` | `86 d` |
| **32× H100** (4 nodes) | `~262.1 ktok/s` | `10.6 h` | `3.5 d` | `7.1 d` | `14.1 d` | `44 d` |
| **64× H100** (8 nodes) | `~511.0 ktok/s` | `5.4 h` | `43.5 h` (`1.8 d`) | `3.6 d` | `7.2 d` | `22.7 d` |
| **8× B200** (1 node) | `~156.8 ktok/s` | `17.7 h` | `5.9 d` | `11.8 d` | `23.6 d` | `73.8 d` |
| **32× B200** (4 nodes) | `~597.2 ktok/s` | `4.7 h` | `37.2 h` (`1.6 d`) | `3.1 d` | `6.2 d` | `19.4 d` |

Run `python3 tools/estimate_8b.py --help` to customize GPU type, node count, sequence length, MFU, and token budget.

---

## Quick Start

```bash
# 1. Verify chunked Sigsoftmax gradients, Chorus-PLE causality & algebraic folding parity
python3 tests/test_8b_parity.py

# 2. Estimate runtime & per-GPU VRAM for your exact H100/B200 allocation
python3 tools/estimate_8b.py --gpu b200 --gpus 8 --tokens_b 160 --vocab 128256 --seq_len 4096

# 3. Run 10-minute real cluster MFU & VRAM benchmark before launching full training
bash scripts/run_8b_smoke_bench.sh

# 4. Launch single-node 8x H100 / 8x B200 FSDP training
TRAIN_DATA="/path/to/train_*.bin" VAL_DATA="/path/to/val.bin" \
  bash scripts/run_8b_1node_8gpu.sh

# 5. Launch multi-node (e.g. 4x8 = 32x H100/B200) HYBRID_SHARD FSDP training
NNODES=4 NODE_RANK=0 MASTER_ADDR=<head_ip> TRAIN_DATA="/path/to/train_*.bin" VAL_DATA="/path/to/val.bin" \
  bash scripts/run_8b_multinode_fsdp.sh
```
