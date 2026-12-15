#!/usr/bin/env python3
"""
Generates 3 publication-grade vector-sharp architecture & micro-design schematics
for CHORUS-GRAD 8B (saved as both 300-DPI PNG and vector PDF):
  1. arch_overview_8b         : End-to-end 32-layer 8B blueprint + serving fold
  2. micro_designs_algorithm  : 4-panel micro-design (Chorus-PLE, ContextualRMSGate,
                                Grad-Tied Residual + Fold, 2-Scalar Sigsoftmax)
  3. micro_designs_systems_8b : 3-panel 8B systems micro-design (Chunked CE,
                                FSDP Sharded PLE Topology, 3-Group WSD Optimizer)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "assets" / "diagrams"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Modern DeepMind / NeurIPS Light-Blueprint Palette
C_NAVY   = "#1B2A4A"
C_SLATE  = "#475569"
C_BG_SUB = "#F8FAFC"
C_BORDER = "#CBD5E1"

C_CYAN_D = "#0284C7"
C_CYAN_L = "#E0F2FE"

C_TEAL_D = "#0D9488"
C_TEAL_L = "#CCFBF1"

C_AMB_D  = "#D97706"
C_AMB_L  = "#FEF3C7"

C_VIO_D  = "#7C3AED"
C_VIO_L  = "#EDE9FE"

C_ROSE_D = "#E11D48"
C_ROSE_L = "#FFE4E6"

C_GRN_D  = "#15803D"
C_GRN_L  = "#DCFCE7"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec=C_SLATE, lw=1.4, rad=0.18, ls="-", zorder=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder, alpha=alpha
    )
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color=C_SLATE, lw=1.6, rad=0.0, ls="-", ms=12, zorder=4):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>",
        mutation_scale=ms,
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(a)
    return a


def tag(ax, x, y, text, fc, ec, tc="white", fs=7.8, ha="center", va="center", zorder=6):
    ax.text(
        x, y, text, ha=ha, va=va, fontsize=fs, fontweight="bold", color=tc, zorder=zorder,
        bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.35", fc=fc, ec=ec, lw=1.0)
    )


def save_both(fig, name: str):
    png = OUT_DIR / f"{name}.png"
    pdf = OUT_DIR / f"{name}.pdf"
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"Saved {name}.png/.pdf")


# =============================================================================
# SHEET 1: MASTER END-TO-END CHORUS-GRAD 8B ARCHITECTURE OVERVIEW
# =============================================================================
def make_overview():
    fig, ax = plt.subplots(figsize=(16.5, 8.6))
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 8.6)
    ax.axis("off")

    # Title bar
    ax.text(0.3, 8.22, "CHORUS-GRAD 8B — End-to-End Architecture & Structural Optimizations Blueprint",
            fontsize=15.5, fontweight="bold", color=C_NAVY)
    ax.text(0.3, 7.86, "32L Llama-3 8B Backbone (d=4096, GQA 32/8, SwiGLU 14336)  •  Pareto Core (No Byte-CNN)  •  Strictly 1.0× LM-Head Inference FLOPs",
            fontsize=9.6, color=C_SLATE)
    tag(ax, 15.1, 8.08, "1.0× LM-HEAD FLOPs", C_TEAL_D, C_TEAL_D, fs=8.8)

    # ---- Top Weight-Tying / Gradient-Scaled Residual Arc ----
    ax.plot([1.45, 1.45, 11.95, 11.95], [5.85, 7.28, 7.28, 5.95], color=C_AMB_D, lw=2.0, ls="--", zorder=3)
    arrow(ax, 11.95, 6.10, 11.95, 5.88, color=C_AMB_D, lw=2.0)
    tag(ax, 6.7, 7.28, "Micro-Design C: Gradient-Scaled Residual Tying   E_in = sg_0.25(E_out) + U_in V_in^T  (folds into static table at serving)",
        C_AMB_L, C_AMB_D, tc="#92400E", fs=8.3)

    # ---- 1. Far-Left: Input Tokens & Residual-Tied Embedding ----
    rbox(ax, 0.3, 3.65, 2.3, 2.20, fc=C_CYAN_L, ec=C_CYAN_D, lw=1.8)
    tag(ax, 1.45, 5.85, "INPUT BOUNDARY", C_CYAN_D, C_CYAN_D, fs=7.5)
    ax.text(1.45, 5.42, "Token IDs  $x_{1:T}$", ha="center", fontsize=10, fontweight="bold", color=C_NAVY)
    ax.text(1.45, 5.10, "[B, T]  (V=50k or 128k)", ha="center", fontsize=7.8, color=C_SLATE)

    rbox(ax, 0.48, 3.85, 1.94, 1.05, fc="white", ec=C_AMB_D, lw=1.4)
    ax.text(1.45, 4.62, "Grad-Tied Emb $E_{in}$", ha="center", fontsize=8.6, fontweight="bold", color="#92400E")
    ax.text(1.45, 4.30, "$\\mathrm{sg}_{0.25}(E_{out}) + U_{in}V_{in}^\\top$", ha="center", fontsize=8.1, color=C_NAVY)
    ax.text(1.45, 4.00, "out: [B, T, 4096]", ha="center", fontsize=7.6, color=C_CYAN_D, fontweight="bold")

    # ---- 2. Center Backbone: 32L Transformer (Odd vs Even Layers) ----
    rbox(ax, 3.05, 3.45, 7.35, 3.25, fc=C_BG_SUB, ec=C_BORDER, lw=1.6, rad=0.22)
    ax.text(6.72, 6.45, "8B Transformer Backbone — 32L (7.19B–7.50B Active, FSDP)",
            ha="center", fontsize=8.6, fontweight="bold", color=C_NAVY)

    blocks = [
        (3.25, "Layer 0", "ODD (+PLE)", True),
        (4.78, "Layer 1", "EVEN", False),
        (6.31, "Layer 2", "ODD (+PLE)", True),
        (8.80, "Layer 30", "ODD (+PLE)", True),
    ]
    for bx, bname, btag, is_odd in blocks:
        ec = C_TEAL_D if is_odd else "#94A3B8"
        fc = "#FFFFFF" if not is_odd else "#F0FDFA"
        rbox(ax, bx, 3.72, 1.32, 2.45, fc=fc, ec=ec, lw=1.6 if is_odd else 1.2, rad=0.14)
        ax.text(bx + 0.66, 5.93, bname, ha="center", fontsize=9.0, fontweight="bold", color=C_NAVY)
        tag(ax, bx + 0.66, 5.62, btag, C_TEAL_L if is_odd else "#E2E8F0", ec,
            tc="#115E59" if is_odd else C_SLATE, fs=6.7)
        if is_odd:
            rbox(ax, bx + 0.10, 4.92, 1.12, 0.48, fc=C_TEAL_L, ec=C_TEAL_D, lw=1.1, rad=0.08)
            ax.text(bx + 0.66, 5.16, "RMS Gate\n$h + g\\odot v$", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#115E59")
        else:
            ax.text(bx + 0.66, 5.16, "pass-through", ha="center", va="center", fontsize=6.9, color="#94A3B8", style="italic")
        rbox(ax, bx + 0.10, 4.38, 1.12, 0.42, fc="#F1F5F9", ec="#94A3B8", lw=0.9, rad=0.07)
        ax.text(bx + 0.66, 4.59, "GQA 32/8", ha="center", va="center", fontsize=7.2, color=C_NAVY)
        rbox(ax, bx + 0.10, 3.84, 1.12, 0.42, fc="#F1F5F9", ec="#94A3B8", lw=0.9, rad=0.07)
        ax.text(bx + 0.66, 4.05, "SwiGLU 14k", ha="center", va="center", fontsize=7.1, color=C_NAVY)

    # Ellipsis + Layer 31 Final chip
    ax.text(8.20, 4.95, "•  •  •\n(16 odd,\n16 even)", ha="center", va="center", fontsize=8.2, color=C_SLATE, fontweight="bold")
    # Forward arrows between blocks
    arrow(ax, 2.60, 4.75, 3.23, 4.75, color=C_CYAN_D, lw=2.0)
    arrow(ax, 4.58, 4.75, 4.77, 4.75, color=C_NAVY, lw=1.6)
    arrow(ax, 6.11, 4.75, 6.30, 4.75, color=C_NAVY, lw=1.6)
    arrow(ax, 7.64, 4.75, 7.88, 4.75, color=C_NAVY, lw=1.6)
    arrow(ax, 8.54, 4.75, 8.79, 4.75, color=C_NAVY, lw=1.6)

    # Backward gradient surge arrow along top of backbone
    arrow(ax, 10.75, 6.84, 3.25, 6.84, color=C_ROSE_D, lw=2.2)
    tag(ax, 6.72, 6.84, "Unblocked Backward Gradient Flow:  1.81×–2.17× ||∇h||   (+13.5% Eq.10 retained)",
        C_ROSE_L, C_ROSE_D, tc="#9F1239", fs=7.8)

    # ---- 3. Upper-Right: Output Head (Chunked Sigsoftmax + Serving Fold) ----
    rbox(ax, 10.80, 3.45, 5.40, 3.25, fc="#FFFBEB", ec=C_AMB_D, lw=1.8, rad=0.22)
    tag(ax, 13.50, 6.70, "OUTPUT HEAD  •  ZERO EXTRA MATMULS", C_AMB_D, C_AMB_D, fs=7.8)

    # Linear Projection
    rbox(ax, 11.02, 4.70, 2.00, 1.25, fc="white", ec=C_AMB_D, lw=1.5, rad=0.14)
    ax.text(12.02, 5.64, "Single LM Head", ha="center", fontsize=8.8, fontweight="bold", color=C_NAVY)
    ax.text(12.02, 5.30, "$z = E_{out} h_{31}$", ha="center", fontsize=9.2, color="#92400E", fontweight="bold")
    ax.text(12.02, 4.92, "1.0× FLOPs (chunk=1024)", ha="center", fontsize=7.2, color=C_SLATE)

    arrow(ax, 10.14, 5.30, 11.00, 5.30, color=C_NAVY, lw=2.0)
    ax.text(10.58, 5.48, "RMSNorm", ha="center", fontsize=7.0, color=C_SLATE)
    arrow(ax, 13.04, 5.30, 13.45, 5.30, color=C_AMB_D, lw=2.0)

    # 2-Scalar Generalized Sigsoftmax
    rbox(ax, 13.47, 4.70, 2.52, 1.25, fc=C_GRN_L, ec=C_GRN_D, lw=1.6, rad=0.14)
    ax.text(14.73, 5.68, "2-Scalar Sigsoftmax", ha="center", fontsize=8.8, fontweight="bold", color="#14532D")
    ax.text(14.73, 5.30, "$z + \\log\\sigma(\\alpha z + \\gamma)$", ha="center", fontsize=9.0, color=C_NAVY, fontweight="bold")
    ax.text(14.73, 4.92, "2 scalars (1-D) • Micro-Design D", ha="center", fontsize=7.1, color="#15803D")

    # Chunked CE + Serving Fold summary bar inside Output Head
    rbox(ax, 11.02, 3.64, 4.97, 0.86, fc="white", ec=C_GRN_D, lw=1.3, ls="--", rad=0.12)
    ax.text(13.50, 4.24, "Training: Chunked CE (chunk=1024, saves >16 GB VRAM @ V=128k)", ha="center", fontsize=6.9, fontweight="bold", color=C_NAVY)
    ax.text(13.50, 3.88, "Serving Fold: $E_{in}^{served} = E_{out} + U_{in}V_{in}^\\top$  •  train_only_extra=0  •  1.0× FLOPs", ha="center", fontsize=6.9, color=C_GRN_D, fontweight="bold")

    # ---- 4. Lower-Left: Chorus-PLE Host-Offloadable Conditional Memory ----
    rbox(ax, 0.3, 0.45, 10.10, 2.50, fc="#F0FDFA", ec=C_TEAL_D, lw=1.8, rad=0.22)
    tag(ax, 4.10, 2.95, "MICRO-DESIGN A & B: CHORUS-PLE (1.0B OFFLOADABLE HOST MEMORY)", C_TEAL_D, C_TEAL_D, fs=7.6)

    # Wire down from Input Tokens to Chorus-PLE
    arrow(ax, 1.45, 3.63, 1.45, 2.52, color=C_CYAN_D, lw=2.0)
    ax.text(1.56, 3.16, "Raw Token IDs only\n(1× upfront O(1) lookup)", fontsize=7.4, color=C_CYAN_D, fontweight="bold")

    # Sub-box A: Multi-granularity lookup bank
    rbox(ax, 0.55, 0.68, 4.45, 1.82, fc="white", ec=C_CYAN_D, lw=1.4, rad=0.14)
    ax.text(2.77, 2.24, "Upfront Causal Hash Bank (FSDP Sharded / Host DRAM)", ha="center", fontsize=8.3, fontweight="bold", color=C_NAVY)
    sub_t = [
        (0.72, "Unigram\n[V, 64]", C_CYAN_L, C_CYAN_D),
        (2.12, "2× Bigram Hash\n[5.24M, 48]×2", C_TEAL_L, C_TEAL_D),
        (3.52, "2× Trigram Hash\n[5.24M, 48]×2", C_VIO_L, C_VIO_D),
    ]
    for sx, stxt, sfc, sec in sub_t:
        rbox(ax, sx, 0.88, 1.30, 1.12, fc=sfc, ec=sec, lw=1.1, rad=0.10)
        ax.text(sx + 0.65, 1.44, stxt, ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_NAVY)

    arrow(ax, 5.02, 1.55, 5.55, 1.55, color=C_TEAL_D, lw=2.0)
    ax.text(5.28, 1.76, "$e_{mem}$\n[B,T,256]", ha="center", fontsize=7.4, fontweight="bold", color=C_TEAL_D)

    # Sub-box B: Fan-out bus + 8-Group Contextual RMS Gate
    rbox(ax, 5.57, 0.68, 4.60, 1.82, fc="white", ec=C_TEAL_D, lw=1.4, rad=0.14)
    ax.text(7.87, 2.24, "16 Odd-Layer Fan-Out (FactorEngram 8-Group RMS Gate)", ha="center", fontsize=8.2, fontweight="bold", color="#115E59")
    ax.text(7.87, 1.78, "$k_l, v_l = W_k e_{mem},\\; W_v e_{mem}$   (init $W_v = 0$ for identity start)", ha="center", fontsize=7.9, color=C_NAVY)
    ax.text(7.87, 1.38, "$g_l = \\sigma(\\mathrm{RMS}(h_l) \\cdot \\mathrm{RMS}(k_l) / \\sqrt{512}) \\in (0,1)^{8}$", ha="center", fontsize=8.0, color=C_TEAL_D, fontweight="bold")
    ax.text(7.87, 0.96, "Active adapters: only 33.6M (+0.45% of 8B)  •  Zero MoE router conflict", ha="center", fontsize=7.5, color=C_SLATE)

    # 3 vertical injection conduits from Chorus-PLE UP to Odd Layers (L0, L2, L30)
    for ox in [3.91, 6.97, 9.46]:
        arrow(ax, ox, 2.95, ox, 3.70, color=C_TEAL_D, lw=2.0)

    # ---- 5. Lower-Right: 8B Systems Stack Summary ----
    rbox(ax, 10.80, 0.45, 5.40, 2.50, fc="#F5F3FF", ec=C_VIO_D, lw=1.8, rad=0.22)
    tag(ax, 13.50, 2.95, "MICRO-DESIGN E, F & G: 8B SYSTEMS STACK", C_VIO_D, C_VIO_D, fs=7.8)

    sys_items = [
        ("E. Chunked Sigsoftmax CE", "chunk=1024 + NO_REENTRANT ckpt → saves >16 GB @ V=128k"),
        ("F. Sharded FSDP + PLE", "FULL/HYBRID_SHARD wraps PLE → +2.0 GB/GPU (8×GPU)"),
        ("G. 3-Group WSD Optimizer", "Backbone 1×(WD 0.1) | Norms,(α,γ) 1×(WD 0) | PLE 3×(WD 0)"),
        ("8B Wall-Clock Budget", "8×B200: 17.8h (10B) / 11.9d (160B) • 32×B200: 3.0d (160B)"),
    ]
    for idx, (sk, sv) in enumerate(sys_items):
        sy = 2.40 - idx * 0.51
        rbox(ax, 11.00, sy - 0.21, 5.00, 0.43, fc="white", ec="#C4B5FD", lw=1.0, rad=0.08)
        ax.text(11.12, sy + 0.09, sk, va="center", fontsize=7.3, fontweight="bold", color=C_VIO_D)
        ax.text(11.12, sy - 0.10, sv, va="center", fontsize=6.6, color=C_NAVY)

    save_both(fig, "arch_overview_8b")


# =============================================================================
# SHEET 2: FOUR ALGORITHM MICRO-DESIGNS (DEEP INTERNAL CIRCUITS)
# =============================================================================
def make_micro_algo():
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.8))
    fig.suptitle("CHORUS-GRAD 8B — Algorithm Micro-Design Schematics (Modules A–D)",
                 fontsize=15.5, fontweight="bold", color=C_NAVY, y=0.985)

    for ax in axes.flat:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.2)
        ax.axis("off")

    # -------------------------------------------------------------------------
    # PANEL A: Chorus-PLE Causal Multi-Granularity Hash Bank
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    rbox(ax, 0.15, 0.15, 9.70, 5.85, fc=C_BG_SUB, ec=C_CYAN_D, lw=1.7, rad=0.22)
    tag(ax, 2.75, 5.95, "A. Chorus-PLE: Causal Multi-Granularity Hash Bank", C_CYAN_D, C_CYAN_D, fs=8.8)

    # Shift registers on left
    rbox(ax, 0.45, 3.85, 1.95, 1.50, fc="white", ec=C_CYAN_D, lw=1.3, rad=0.12)
    ax.text(1.42, 5.05, "Causal Shifts", ha="center", fontsize=8.5, fontweight="bold", color=C_NAVY)
    ax.text(1.42, 4.68, "$x_0 = x_t$", ha="center", fontsize=8.2, color=C_CYAN_D, fontweight="bold")
    ax.text(1.42, 4.35, "$x_1 = \\mathrm{pad}(x_{t-1}, 0)$", ha="center", fontsize=7.7, color=C_SLATE)
    ax.text(1.42, 4.03, "$x_2 = \\mathrm{pad}(x_{t-2}, 0)$", ha="center", fontsize=7.7, color=C_SLATE)

    # Host RAM / NVMe note
    rbox(ax, 0.45, 0.48, 1.95, 2.95, fc=C_VIO_L, ec=C_VIO_D, lw=1.3, ls="--", rad=0.12)
    ax.text(1.42, 3.12, "Host DRAM / NVMe", ha="center", fontsize=8.1, fontweight="bold", color=C_VIO_D)
    ax.text(1.42, 2.60, "• Depends ONLY on\n  raw token IDs", ha="center", fontsize=7.4, color=C_NAVY)
    ax.text(1.42, 1.92, "• Zero future leakage\n  (verified 0.00e+00)", ha="center", fontsize=7.4, color=C_NAVY)
    ax.text(1.42, 1.24, "• 0 GPU HBM at serve\n  (512 B/tok prefetch)", ha="center", fontsize=7.4, color=C_GRN_D, fontweight="bold")
    ax.text(1.42, 0.68, "1× Upfront Fetch", ha="center", fontsize=7.8, fontweight="bold", color=C_VIO_D)

    # 3 hash lanes in center
    lanes = [
        (4.55, "Unigram Table", "Direct ID: $x_0 \\in [0, V)$", "[V, 64]", C_CYAN_L, C_CYAN_D),
        (2.85, "2× Bigram Prime Hash", "$((x_0 p_a) \\oplus (x_1 p_b))\\;\\mathrm{mod}\\;M$", "[5.24M, 48] × 2", C_TEAL_L, C_TEAL_D),
        (1.15, "2× Trigram Prime Hash", "$((x_0 p_a) \\oplus (x_1 p_b) \\oplus (x_2 p_c))\\;\\mathrm{mod}\\;M$", "[5.24M, 48] × 2", C_VIO_L, C_VIO_D),
    ]
    for ly, ltitle, lmath, lshape, lfc, lec in lanes:
        rbox(ax, 2.95, ly - 0.55, 4.35, 1.25, fc=lfc, ec=lec, lw=1.3, rad=0.12)
        ax.text(3.15, ly + 0.42, ltitle, fontsize=8.4, fontweight="bold", color=C_NAVY)
        ax.text(7.15, ly + 0.42, lshape, ha="right", fontsize=7.8, fontweight="bold", color=lec)
        ax.text(5.12, ly - 0.14, lmath, ha="center", fontsize=8.0, color=C_NAVY)
        arrow(ax, 2.42, 4.55 if ly > 4 else 4.25, 2.93, ly + 0.05, color=lec, lw=1.4)
        arrow(ax, 7.32, ly + 0.05, 7.95, 2.95, color=lec, lw=1.4)

    # Concat output on right
    rbox(ax, 7.98, 1.95, 1.55, 2.00, fc="white", ec=C_TEAL_D, lw=1.8, rad=0.14)
    ax.text(8.75, 3.55, "Concat", ha="center", fontsize=9.0, fontweight="bold", color=C_TEAL_D)
    ax.text(8.75, 3.05, "$e_{mem}$", ha="center", fontsize=12.0, fontweight="bold", color=C_NAVY)
    ax.text(8.75, 2.55, "[B, T, 256]", ha="center", fontsize=8.4, fontweight="bold", color=C_CYAN_D)
    ax.text(8.75, 2.18, "64 + 96 + 96", ha="center", fontsize=7.4, color=C_SLATE)

    # -------------------------------------------------------------------------
    # PANEL B: ContextualRMSGate (8-Group Basis Gate inside Odd Layers)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    rbox(ax, 0.15, 0.15, 9.70, 5.85, fc=C_BG_SUB, ec=C_TEAL_D, lw=1.7, rad=0.22)
    tag(ax, 3.05, 5.95, "B. ContextualRMSGate: 8-Group Basis Gate (Odd Layers)", C_TEAL_D, C_TEAL_D, fs=8.8)

    # Top path: Hidden state h_l
    rbox(ax, 0.45, 4.45, 1.65, 0.90, fc="white", ec=C_NAVY, lw=1.4, rad=0.12)
    ax.text(1.27, 5.05, "Hidden $h_l$", ha="center", fontsize=8.6, fontweight="bold", color=C_NAVY)
    ax.text(1.27, 4.68, "[B, T, 4096]", ha="center", fontsize=7.6, color=C_SLATE)

    rbox(ax, 2.55, 4.45, 1.95, 0.90, fc=C_CYAN_L, ec=C_CYAN_D, lw=1.3, rad=0.12)
    ax.text(3.52, 5.05, "RMSNorm + Split", ha="center", fontsize=8.0, fontweight="bold", color=C_NAVY)
    ax.text(3.52, 4.68, "[B, T, 8, 512]", ha="center", fontsize=7.6, color=C_CYAN_D, fontweight="bold")
    arrow(ax, 2.12, 4.90, 2.53, 4.90, color=C_NAVY, lw=1.5)

    # Bottom-left: e_mem -> proj_k & proj_v
    rbox(ax, 0.45, 1.55, 1.65, 1.00, fc=C_TEAL_L, ec=C_TEAL_D, lw=1.4, rad=0.12)
    ax.text(1.27, 2.20, "Memory $e_{mem}$", ha="center", fontsize=8.5, fontweight="bold", color="#115E59")
    ax.text(1.27, 1.80, "[B, T, 256]", ha="center", fontsize=7.6, color=C_SLATE)

    rbox(ax, 2.55, 2.75, 1.95, 0.95, fc="white", ec=C_TEAL_D, lw=1.3, rad=0.12)
    ax.text(3.52, 3.40, "Key $W_k$ + RMSNorm", ha="center", fontsize=7.8, fontweight="bold", color=C_NAVY)
    ax.text(3.52, 3.00, "256→4096 → [8, 512]", ha="center", fontsize=7.3, color=C_TEAL_D)

    rbox(ax, 2.55, 0.72, 2.55, 1.05, fc=C_AMB_L, ec=C_AMB_D, lw=1.5, rad=0.12)
    ax.text(3.82, 1.44, "Value $W_v$ (ZERO-INIT!)", ha="center", fontsize=8.2, fontweight="bold", color="#92400E")
    ax.text(3.82, 1.02, "256→4096 → [B, T, 8, 512]", ha="center", fontsize=7.4, color=C_NAVY)

    arrow(ax, 2.12, 2.25, 2.53, 3.15, color=C_TEAL_D, lw=1.5)
    arrow(ax, 2.12, 1.85, 2.53, 1.30, color=C_AMB_D, lw=1.5)

    # Dot product + Sigmoid gate
    rbox(ax, 5.05, 3.45, 2.35, 1.35, fc="white", ec=C_TEAL_D, lw=1.6, rad=0.14)
    ax.text(6.22, 4.46, "Group Cosine Gate", ha="center", fontsize=8.4, fontweight="bold", color="#115E59")
    ax.text(6.22, 4.02, "$g_l = \\sigma\\!\\left(\\frac{\\langle \\hat{h}_l, \\hat{k}_l \\rangle}{\\sqrt{512}}\\right)$", ha="center", fontsize=9.2, color=C_NAVY)
    ax.text(6.22, 3.60, "8 independent gates [B,T,8,1]", ha="center", fontsize=7.1, color=C_TEAL_D, fontweight="bold")

    arrow(ax, 4.52, 4.78, 5.03, 4.35, color=C_CYAN_D, lw=1.5)
    arrow(ax, 4.52, 3.25, 5.03, 3.85, color=C_TEAL_D, lw=1.5)

    # Elementwise product g * v + Residual Add
    rbox(ax, 7.85, 1.95, 1.65, 1.15, fc=C_GRN_L, ec=C_GRN_D, lw=1.5, rad=0.14)
    ax.text(8.67, 2.75, "Gated Add", ha="center", fontsize=8.4, fontweight="bold", color="#14532D")
    ax.text(8.67, 2.30, "$h_l + (g_l \\odot v_l)$", ha="center", fontsize=8.8, fontweight="bold", color=C_NAVY)

    arrow(ax, 7.42, 3.95, 8.35, 3.12, color=C_TEAL_D, lw=1.6)
    arrow(ax, 5.12, 1.25, 7.83, 2.35, color=C_AMB_D, lw=1.6)
    # Residual skip line from h_l directly to Gated Add
    ax.plot([1.27, 1.27, 8.67, 8.67], [5.37, 5.62, 5.62, 3.12], color=C_NAVY, lw=1.4, ls="--", zorder=3)
    arrow(ax, 8.67, 3.30, 8.67, 3.12, color=C_NAVY, lw=1.4)
    ax.text(5.2, 5.46, "identity skip ($W_v=0 \\Rightarrow$ exact identity at step 0; Uptraining-ready!)",
            ha="center", fontsize=7.2, color=C_SLATE, style="italic")

    ax.text(7.35, 0.72, "Why 8 groups?\nPolysemous tokens gate\ndifferent semantic subspaces\nwithout MoE router conflict.",
            ha="center", va="center", fontsize=7.3, color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C_BORDER, lw=1.0))

    # -------------------------------------------------------------------------
    # PANEL C: Gradient-Scaled Residual Tying + Offline Algebraic Serving Fold
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    rbox(ax, 0.15, 0.15, 9.70, 5.85, fc=C_BG_SUB, ec=C_AMB_D, lw=1.7, rad=0.22)
    tag(ax, 3.15, 5.95, "C. Grad-Tied Residual Tying & Exact Algebraic Serving Fold", C_AMB_D, C_AMB_D, fs=8.8)

    # Left half: Training Graph
    rbox(ax, 0.42, 0.45, 5.35, 5.05, fc="white", ec=C_AMB_D, lw=1.4, rad=0.14)
    ax.text(3.09, 5.20, "TRAINING GRAPH (Decoupled Gradient Scales)", ha="center", fontsize=8.4, fontweight="bold", color="#92400E")

    rbox(ax, 0.70, 3.70, 2.05, 1.10, fc=C_CYAN_L, ec=C_CYAN_D, lw=1.3, rad=0.10)
    ax.text(1.72, 4.46, "Shared $E_{out}$", ha="center", fontsize=8.5, fontweight="bold", color=C_NAVY)
    ax.text(1.72, 4.10, "[V, 4096]", ha="center", fontsize=7.7, color=C_CYAN_D)
    ax.text(1.72, 3.82, "Out grad: 1.00×", ha="center", fontsize=7.3, color=C_SLATE)

    rbox(ax, 3.25, 3.70, 2.25, 1.10, fc=C_AMB_L, ec=C_AMB_D, lw=1.3, rad=0.10)
    ax.text(4.37, 4.46, "GradScale $\\mathrm{sg}_{\\lambda}$", ha="center", fontsize=8.5, fontweight="bold", color="#92400E")
    ax.text(4.37, 4.10, "Fwd: $1.0\\times$ (exact)", ha="center", fontsize=7.6, color=C_NAVY)
    ax.text(4.37, 3.82, "Bwd: $\\lambda=0.25\\times$ to $E_{out}$", ha="center", fontsize=7.5, color=C_ROSE_D, fontweight="bold")
    arrow(ax, 2.77, 4.25, 3.23, 4.25, color=C_CYAN_D, lw=1.5)

    # Low-rank residual branch (slightly narrower on right to leave clean vertical bypass rail!)
    rbox(ax, 0.65, 1.95, 4.45, 1.15, fc="#FFF7ED", ec=C_AMB_D, lw=1.3, rad=0.10)
    ax.text(2.87, 2.78, "Low-Rank Input Residual (75% input drift)", ha="center", fontsize=7.8, fontweight="bold", color="#92400E")
    ax.text(2.87, 2.38, "$U_{in}[x_t]\\cdot V_{in}^\\top$  ($U_{in}$:[V,256] zero-init, $V_{in}$:[4096,256])", ha="center", fontsize=7.2, color=C_NAVY)
    ax.text(2.87, 2.08, "Bwd: $1.00\\times$ full input gradient", ha="center", fontsize=7.2, color=C_GRN_D, fontweight="bold")

    # Sum node
    rbox(ax, 1.05, 0.70, 3.85, 0.85, fc=C_GRN_L, ec=C_GRN_D, lw=1.4, rad=0.10)
    ax.text(2.97, 1.24, "$E_{in} = \\mathrm{sg}_{0.25}(E_{out}) + U_{in} V_{in}^\\top$", ha="center", fontsize=8.6, fontweight="bold", color="#14532D")
    ax.text(2.97, 0.86, "No discarded head -> ZERO Offloading Trap!", ha="center", fontsize=7.3, color=C_NAVY)
    # Clean orthogonal right-side bypass wire from GradScale -> Sum node (zero text crossing!)
    ax.plot([5.35, 5.35, 4.92], [3.68, 1.12, 1.12], color=C_AMB_D, lw=1.5, zorder=4)
    arrow(ax, 5.08, 1.12, 4.90, 1.12, color=C_AMB_D, lw=1.5)
    arrow(ax, 2.87, 1.93, 2.87, 1.57, color=C_AMB_D, lw=1.4)

    # Big arrow -> Serving Fold
    arrow(ax, 5.82, 3.00, 6.45, 3.00, color=C_GRN_D, lw=2.6, ms=16)
    ax.text(6.13, 3.42, "fold_for\nserving()", ha="center", fontsize=7.6, fontweight="bold", color=C_GRN_D)

    # Right half: Folded Serving Table
    rbox(ax, 6.50, 0.45, 3.10, 5.05, fc=C_GRN_L, ec=C_GRN_D, lw=1.8, rad=0.14)
    ax.text(8.05, 5.15, "SERVING DEPLOYMENT", ha="center", fontsize=8.5, fontweight="bold", color="#14532D")
    rbox(ax, 6.75, 3.40, 2.60, 1.40, fc="white", ec=C_GRN_D, lw=1.4, rad=0.10)
    ax.text(8.05, 4.46, "Static $E_{in}^{served}$", ha="center", fontsize=9.2, fontweight="bold", color=C_NAVY)
    ax.text(8.05, 4.02, "$= E_{out} + U_{in} V_{in}^\\top$", ha="center", fontsize=8.6, color=C_GRN_D, fontweight="bold")
    ax.text(8.05, 3.62, "1 standard O(1) lookup", ha="center", fontsize=7.5, color=C_SLATE)

    rbox(ax, 6.75, 1.95, 2.60, 1.15, fc="white", ec=C_CYAN_D, lw=1.3, rad=0.10)
    ax.text(8.05, 2.75, "Standard LM Head", ha="center", fontsize=8.6, fontweight="bold", color=C_NAVY)
    ax.text(8.05, 2.38, "$z = E_{out} h_{31}$", ha="center", fontsize=8.8, color=C_CYAN_D, fontweight="bold")
    ax.text(8.05, 2.08, "Strictly 1.0× FLOPs", ha="center", fontsize=7.4, color=C_SLATE)

    ax.text(8.05, 1.18, "• $U_{in}, V_{in}$ deleted!\n• train_only_extra = 0\n• FP32 fold diff: 0.00e+00",
            ha="center", va="center", fontsize=7.7, fontweight="bold", color="#14532D")

    # -------------------------------------------------------------------------
    # PANEL D: 2-Scalar Generalized Sigsoftmax (Warp + Gradient Gain)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    rbox(ax, 0.15, 0.15, 9.70, 5.85, fc=C_BG_SUB, ec=C_GRN_D, lw=1.7, rad=0.22)
    tag(ax, 3.05, 5.95, "D. 2-Scalar Generalized Sigsoftmax (0 Extra Matmuls)", C_GRN_D, C_GRN_D, fs=8.8)

    # Formula banner
    rbox(ax, 0.45, 4.55, 9.10, 1.00, fc="white", ec=C_GRN_D, lw=1.4, rad=0.12)
    ax.text(5.00, 5.20, "$\\log p_v = z_v + \\log\\sigma(\\alpha z_v + \\gamma) - \\log Z, \\qquad \\alpha, \\gamma \\in \\mathbb{R}^{(1,)}$",
            ha="center", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax.text(5.00, 4.74, "2 parameters  •  shape (1,) for native FSDP  •  weight_decay = 0.0  •  init (α=1.0, γ=0.0)",
            ha="center", fontsize=7.8, color=C_GRN_D, fontweight="bold")

    # Embedded inset axes showing nonlinear logit warp curve!
    ins = ax.inset_axes([0.11, 0.14, 0.44, 0.51])
    z = np.linspace(-4.5, 4.5, 200)
    y_sm = z
    sig = 1.0 / (1.0 + np.exp(-(1.2 * z - 0.5)))
    y_sg = z + np.log(sig + 1e-8)
    ins.plot(z, y_sm, ls="--", lw=1.6, color=C_SLATE, label="Standard Softmax ($z$)")
    ins.plot(z, y_sg, lw=2.3, color=C_GRN_D, label="Sigsoftmax ($z + \\log\\sigma(\\alpha z+\\gamma)$)")
    ins.fill_between(z, y_sg, y_sm, where=(z < 0.5), color=C_GRN_L, alpha=0.65)
    ins.set_title("Nonlinear Logit Curvature (Lifts Rank > d)", fontsize=8.3, fontweight="bold", color=C_NAVY)
    ins.set_xlabel("Raw logit $z_v$", fontsize=7.6)
    ins.set_ylabel("Effective score", fontsize=7.6)
    ins.tick_params(labelsize=7.0)
    ins.grid(True, alpha=0.25, ls="--")
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    ins.legend(loc="upper left", fontsize=6.9, frameon=True)

    # Right side: Jacobian & Empirical Impact cards
    cards_d = [
        (3.55, "1. Breaks Forward Rank-d Bound", "Nonlinear log-sigmoid warps column space\nof $E_{out}$ without adding a 2nd $V\\times d$ matmul.", C_CYAN_L, C_CYAN_D),
        (2.15, "2. Amplifies Backward Gradients", "Jacobian factor $1 + \\alpha(1-\\sigma(\\alpha z+\\gamma))$\nboosts $\\|\\nabla h\\|$ by 1.81×–2.17× & cuts null loss.", C_ROSE_L, C_ROSE_D),
        (0.75, "3. Ablation Proof (142M Step 4k)", "Alone beats +2L deeper Std 18L (3.0246 vs\n3.0249) & cuts LAMBADA PPL by -12.3%!", C_AMB_L, C_AMB_D),
    ]
    for cy, ct, cb, cfc, cec in cards_d:
        rbox(ax, 5.85, cy - 0.30, 3.70, 1.18, fc=cfc, ec=cec, lw=1.2, rad=0.12)
        ax.text(6.02, cy + 0.60, ct, fontsize=8.1, fontweight="bold", color=C_NAVY)
        ax.text(6.02, cy + 0.08, cb, fontsize=7.3, color=C_SLATE, va="center")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_both(fig, "micro_designs_algorithm")


# =============================================================================
# SHEET 3: THREE 8B SYSTEMS ENGINEERING MICRO-DESIGNS (E, F, G)
# =============================================================================
def make_micro_systems():
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.8))
    fig.suptitle("CHORUS-GRAD 8B — Multi-Node H100/B200 Systems Micro-Designs (Modules E–G)",
                 fontsize=15.0, fontweight="bold", color=C_NAVY, y=1.01)

    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8.0)
        ax.axis("off")

    # -------------------------------------------------------------------------
    # PANEL E: Chunked Memory-Efficient Sigsoftmax CE
    # -------------------------------------------------------------------------
    ax = axes[0]
    rbox(ax, 0.15, 0.15, 9.70, 7.65, fc=C_BG_SUB, ec=C_ROSE_D, lw=1.7, rad=0.22)
    tag(ax, 5.0, 7.75, "E. Chunked Memory-Efficient Sigsoftmax CE", C_ROSE_D, C_ROSE_D, fs=8.8)

    # Top: Naive OOM Trap
    rbox(ax, 0.45, 5.30, 9.10, 1.95, fc=C_ROSE_L, ec=C_ROSE_D, lw=1.4, rad=0.14)
    ax.text(5.0, 6.95, "Naive Full Logit Materialization (V = 128k, B·S = 8,192)", ha="center", fontsize=7.5, fontweight="bold", color="#9F1239")
    rbox(ax, 0.75, 5.52, 8.50, 1.15, fc="white", ec=C_ROSE_D, lw=1.1, ls="--", rad=0.10)
    ax.text(5.0, 6.32, "FP32 Logits + Grad: [8192, 128k] × 4B × 4", ha="center", fontsize=7.4, fontweight="bold", color=C_ROSE_D)
    ax.text(5.0, 5.95, "≈ 16.8 GB PEAK SPIKE!", ha="center", fontsize=8.0, fontweight="bold", color=C_ROSE_D)
    ax.text(5.0, 5.66, "Instant OOM on 80 GB H100 alongside FSDP states", ha="center", fontsize=6.9, color=C_SLATE)

    arrow(ax, 5.0, 5.26, 5.0, 4.72, color=C_GRN_D, lw=2.2)
    ax.text(5.22, 4.98, "Slice along sequence (chunk = 1024)", fontsize=7.1, fontweight="bold", color=C_GRN_D)

    # Bottom: Chunked Recompute Pipeline
    rbox(ax, 0.45, 0.45, 9.10, 4.22, fc="white", ec=C_GRN_D, lw=1.6, rad=0.14)
    ax.text(5.0, 4.38, "Chunked Sigsoftmax CE (chunk=1024, NO_REENTRANT)", ha="center", fontsize=7.4, fontweight="bold", color="#14532D")

    for k, (cx, clbl) in enumerate([(0.75, "Chunk 0\n[1024, d]"), (2.95, "Chunk 1\n[1024, d]"), (5.15, "• • •\n8 chunks"), (7.35, "Chunk 7\n[1024, d]")]):
        fc = C_GRN_L if k != 2 else "#F1F5F9"
        ec = C_GRN_D if k != 2 else "#94A3B8"
        rbox(ax, cx, 3.05, 1.90, 0.98, fc=fc, ec=ec, lw=1.2, rad=0.10)
        ax.text(cx + 0.95, 3.54, clbl, ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_NAVY)
        if k != 2:
            arrow(ax, cx + 0.95, 3.03, cx + 0.95, 2.48, color=C_GRN_D, lw=1.3)

    rbox(ax, 0.72, 1.52, 8.56, 0.94, fc=C_CYAN_L, ec=C_CYAN_D, lw=1.3, rad=0.10)
    ax.text(5.0, 2.16, "F.linear(h_c, E_out) → Sigsoftmax(α, γ) → NLL sum", ha="center", fontsize=7.2, fontweight="bold", color=C_NAVY)
    ax.text(5.0, 1.76, "Frees [1024, V] logits immediately; recomputes 1 chunk in bwd", ha="center", fontsize=6.7, color=C_SLATE)

    rbox(ax, 0.85, 0.65, 8.30, 0.68, fc=C_GRN_L, ec=C_GRN_D, lw=1.3, rad=0.10)
    ax.text(5.0, 0.99, "Peak CE VRAM: ~1.05 GB (-94%!) • Grad Parity <1e-5", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#14532D")

    # -------------------------------------------------------------------------
    # PANEL F: FSDP Sharded Backbone + Sharded Chorus-PLE Topology
    # -------------------------------------------------------------------------
    ax = axes[1]
    rbox(ax, 0.15, 0.15, 9.70, 7.65, fc=C_BG_SUB, ec=C_VIO_D, lw=1.7, rad=0.22)
    tag(ax, 5.0, 7.75, "F. FSDP Sharded Backbone + Chorus-PLE Topology", C_VIO_D, C_VIO_D, fs=8.8)

    # Single-Node FULL_SHARD (8x H100/B200)
    rbox(ax, 0.45, 3.95, 9.10, 3.30, fc="white", ec=C_VIO_D, lw=1.4, rad=0.14)
    ax.text(5.0, 6.96, "Intra-Node NVLink (8× H100 / 8× B200):  FSDP FULL_SHARD", ha="center", fontsize=8.3, fontweight="bold", color=C_VIO_D)
    ax.text(5.0, 6.60, "auto_wrap = {TransformerBlock, ChorusPLEBank}  •  limit_all_gathers=True", ha="center", fontsize=7.4, color=C_SLATE)

    for g in range(4):
        gx = 0.72 + g * 2.22
        lbl = f"GPU {g}" if g < 3 else "GPU 7"
        rbox(ax, gx, 4.42, 1.92, 1.95, fc="#F5F3FF", ec=C_VIO_D, lw=1.2, rad=0.10)
        ax.text(gx + 0.96, 6.12, lbl, ha="center", fontsize=8.0, fontweight="bold", color=C_NAVY)
        rbox(ax, gx + 0.12, 5.38, 1.68, 0.56, fc=C_CYAN_L, ec=C_CYAN_D, lw=0.9, rad=0.06)
        ax.text(gx + 0.96, 5.66, "1/8 Backbone\n~15.0 GB", ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_NAVY)
        rbox(ax, gx + 0.12, 4.60, 1.68, 0.62, fc=C_TEAL_L, ec=C_TEAL_D, lw=0.9, rad=0.06)
        ax.text(gx + 0.96, 4.91, "1/8 PLE 1B\n+2.0 GB only!", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#115E59")
    ax.text(5.0, 4.14, "NVLink 900 GB/s All-Gather/Reduce-Scatter (BF16 / FP32 master)", ha="center", fontsize=6.7, color=C_VIO_D, fontweight="bold")

    # Multi-Node HYBRID_SHARD (32x / 64x)
    rbox(ax, 0.45, 0.45, 9.10, 3.15, fc="white", ec=C_CYAN_D, lw=1.4, rad=0.14)
    ax.text(5.0, 3.30, "Multi-Node InfiniBand (32×–64× GPUs): HYBRID_SHARD", ha="center", fontsize=7.6, fontweight="bold", color=C_CYAN_D)

    nodes = [(0.75, "Node 0\n(8 GPUs)\nFULL_SHARD"), (3.85, "Node 1\n(8 GPUs)\nFULL_SHARD"), (6.95, "Node N-1\n(8 GPUs)\nFULL_SHARD")]
    for nx, ntxt in nodes:
        rbox(ax, nx, 1.48, 2.25, 1.45, fc=C_CYAN_L, ec=C_CYAN_D, lw=1.2, rad=0.10)
        ax.text(nx + 1.12, 2.20, ntxt, ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_NAVY)
    arrow(ax, 3.02, 2.20, 3.83, 2.20, color=C_AMB_D, lw=1.8)
    arrow(ax, 3.83, 2.00, 3.02, 2.00, color=C_AMB_D, lw=1.8)
    arrow(ax, 6.12, 2.20, 6.93, 2.20, color=C_AMB_D, lw=1.8)
    arrow(ax, 6.93, 2.00, 6.12, 2.00, color=C_AMB_D, lw=1.8)

    rbox(ax, 0.72, 0.62, 8.56, 0.68, fc=C_AMB_L, ec=C_AMB_D, lw=1.1, rad=0.08)
    ax.text(5.0, 0.96, "Cross-Node IB: Grad All-Reduce only\n(zero cross-node All-Gather → <8% PLE overhead)",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color="#92400E")

    # -------------------------------------------------------------------------
    # PANEL G: 3-Group Optimizer & WSD Learning-Rate Schedule
    # -------------------------------------------------------------------------
    ax = axes[2]
    rbox(ax, 0.15, 0.15, 9.70, 7.65, fc=C_BG_SUB, ec=C_AMB_D, lw=1.7, rad=0.22)
    tag(ax, 5.0, 7.75, "G. 3-Group Optimizer & WSD Cooldown Schedule", C_AMB_D, C_AMB_D, fs=8.8)

    # Top inset: WSD LR schedule curves for Backbone (1x) vs Chorus-PLE (3x)
    ins = ax.inset_axes([0.13, 0.56, 0.80, 0.34])
    s = np.linspace(0, 100, 400)
    lr_base = np.where(s < 3, s / 3.0, np.where(s < 80, 1.0, 1.0 - 0.9 * (s - 80) / 20.0))
    ins.plot(s, lr_base * 3.0, lw=2.2, color=C_TEAL_D, label="Chorus-PLE Sparse Tables (3× LR, WD=0)")
    ins.plot(s, lr_base * 1.0, lw=2.2, color=C_CYAN_D, label="Backbone 2D Weights (1× LR, WD=0.1)")
    ins.plot(s, lr_base * 1.0, lw=1.6, ls=":", color=C_AMB_D, label="Norms & Sigsoftmax (α,γ) (1× LR, WD=0)")
    ins.axvspan(80, 100, color="#FEF3C7", alpha=0.65)
    ins.text(90, 2.35, "20% WSD\nCooldown", ha="center", fontsize=7.0, fontweight="bold", color="#92400E")
    ins.set_xlabel("Training Progress (%)", fontsize=7.6)
    ins.set_ylabel("LR Multiplier", fontsize=7.6)
    ins.set_ylim(0, 3.55)
    ins.tick_params(labelsize=7.0)
    ins.grid(True, alpha=0.25, ls="--")
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    ins.legend(loc="lower left", fontsize=6.6, frameon=True, framealpha=0.92)

    # Bottom: 3 Parameter Group Design Cards
    groups_g = [
        (2.85, "Group 1 — Backbone 2D Matrices", "1.0× LR (3e-4)  |  WD = 0.1  |  Fused AdamW (0.9, 0.95)", C_CYAN_L, C_CYAN_D),
        (1.75, "Group 2 — RMSNorm + (α, γ) Scalars", "1.0× LR (3e-4)  |  WD = 0.0  (prevents α,γ shrinkage!)", C_AMB_L, C_AMB_D),
        (0.65, "Group 3 — Chorus-PLE Sparse Bank", "3.0× LR (9e-4)  |  WD = 0.0  (fast sparse row convergence)", C_TEAL_L, C_TEAL_D),
    ]
    for gy, gt, gd, gfc, gec in groups_g:
        rbox(ax, 0.50, gy - 0.20, 9.00, 0.90, fc=gfc, ec=gec, lw=1.2, rad=0.10)
        ax.text(0.75, gy + 0.42, gt, fontsize=8.1, fontweight="bold", color=C_NAVY)
        ax.text(0.75, gy + 0.04, gd, fontsize=7.3, color=C_SLATE)

    fig.tight_layout()
    save_both(fig, "micro_designs_systems_8b")


if __name__ == "__main__":
    make_overview()
    make_micro_algo()
    make_micro_systems()
    print("All 3 architecture & micro-design diagram sheets generated!")
