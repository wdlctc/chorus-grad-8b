"""
CHORUS-GRAD 8B Transformer (Pareto Core):
  - Llama-3 / Qwen-3 scale backbone (L=32, d=4096, GQA 32/8, SwiGLU d_ff=14336, RoPE)
  - Chorus-PLE: single upfront O(1) DRAM-offloadable multi-granularity memory bank
    injected into odd Transformer layers via basis-level contextual RMS gating
  - Gradient-Scaled Residual Tying (lambda=0.25, low-rank residual r=256)
  - Chunked Memory-Efficient 2-Scalar Generalized Sigsoftmax (zero extra matmuls,
    avoids [B*S, V] FP32 logit materialization at V=128k!)
  - Exact algebraic serving fold to 1.0x LM-head FLOPs
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ChorusGrad8BConfig:
    vocab_size: int = 50304          # 50304 (GPT-2/ClimbMix) or 128256 (Llama-3)
    n_layers: int = 32
    d_model: int = 4096
    n_heads: int = 32
    n_kv_heads: int = 8
    d_ff: int = 14336
    max_seq_len: int = 2048
    rope_theta: float = 500000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    # CHORUS-GRAD Pareto Core flags
    use_chorus_ple: bool = True
    ple_dim: int = 256               # 64 unigram + 4x48 multi-head hashed 2/3-gram
    ple_n_hash_heads: int = 4
    ple_hash_buckets: int = 5242880  # ~5.24M x 48 x 4 ~= 1.0B offloadable params!
    ple_odd_only: bool = True
    ple_basis_gate_groups: int = 8   # FactorEngram basis-level contextual gating

    use_grad_tied_residual: bool = True
    grad_tie_lambda: float = 0.25
    grad_tie_rank: int = 256

    use_sigsoftmax: bool = True
    ce_chunk_size: int = 1024        # Chunked CE/Sigsoftmax avoids [B*S, V] peak VRAM


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        x_f = x.float()
        y = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(orig)


def precompute_rope(dim: int, max_seq_len: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, Dh]
    dh = x.shape[-1] // 2
    x1, x2 = x[..., :dh], x[..., dh:]
    c = cos[: x.shape[2]].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[: x.shape[2]].unsqueeze(0).unsqueeze(0).to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class _GradScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float):
        ctx.scale = scale
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out * ctx.scale, None


def scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    return _GradScaleFn.apply(x, scale)


class ChorusPLEBank(nn.Module):
    """
    Single upfront O(1) multi-granularity conditional memory bank.
    All addressing depends strictly on raw input token IDs (zero leakage, host-DRAM offloadable).
    """

    PRIMES_A = (2654435761, 2246822519, 3266489917, 668265263)
    PRIMES_B = (374761393, 1597334677, 2971215073, 1013904223)

    def __init__(self, cfg: ChorusGrad8BConfig):
        super().__init__()
        self.cfg = cfg
        self.uni_dim = cfg.ple_dim // 4
        self.hash_head_dim = (cfg.ple_dim - self.uni_dim) // cfg.ple_n_hash_heads
        assert self.uni_dim + self.hash_head_dim * cfg.ple_n_hash_heads == cfg.ple_dim

        self.unigram = nn.Embedding(cfg.vocab_size, self.uni_dim)
        self.hash_tables = nn.ModuleList([
            nn.Embedding(cfg.ple_hash_buckets, self.hash_head_dim)
            for _ in range(cfg.ple_n_hash_heads)
        ])
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.unigram.weight, std=0.01)
        for tbl in self.hash_tables:
            nn.init.normal_(tbl.weight, std=0.01)

    @torch.no_grad()
    def _compute_ngram_hashes(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        # Strict causal shift: position t uses (x_{t-1}, x_t) for bigram and (x_{t-2}, x_{t-1}, x_t) for trigram
        x0 = input_ids.to(torch.int64)
        x1 = F.pad(x0[:, :-1], (1, 0), value=0)
        x2 = F.pad(x0[:, :-2], (2, 0), value=0)
        M = self.cfg.ple_hash_buckets
        hashes = []
        for h in range(self.cfg.ple_n_hash_heads):
            pa = self.PRIMES_A[h % len(self.PRIMES_A)]
            pb = self.PRIMES_B[h % len(self.PRIMES_B)]
            if h < self.cfg.ple_n_hash_heads // 2:
                idx = ((x0 * pa) ^ (x1 * pb)) % M
            else:
                idx = ((x0 * pa) ^ (x1 * pb) ^ (x2 * 11400714819323198485)) % M
            hashes.append(idx.abs() % M)
        return tuple(hashes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        parts = [self.unigram(input_ids)]
        hashes = self._compute_ngram_hashes(input_ids)
        for tbl, h_idx in zip(self.hash_tables, hashes):
            parts.append(tbl(h_idx))
        return torch.cat(parts, dim=-1)


class ContextualRMSGate(nn.Module):
    """Lightweight basis-level contextual RMS gate injecting e_mem into odd Transformer layers."""

    def __init__(self, d_model: int, ple_dim: int, groups: int = 8, eps: float = 1e-5):
        super().__init__()
        assert d_model % groups == 0
        self.groups = groups
        self.g_dim = d_model // groups
        self.proj_k = nn.Linear(ple_dim, d_model, bias=False)
        self.proj_v = nn.Linear(ple_dim, d_model, bias=False)
        self.norm_h = RMSNorm(d_model, eps)
        self.norm_k = RMSNorm(d_model, eps)
        self.scale = 1.0 / math.sqrt(self.g_dim)
        nn.init.normal_(self.proj_k.weight, std=0.02)
        nn.init.zeros_(self.proj_v.weight)  # starts as exact identity!

    def forward(self, h: torch.Tensor, e_mem: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        hn = self.norm_h(h).view(B, T, self.groups, self.g_dim)
        kn = self.norm_k(self.proj_k(e_mem)).view(B, T, self.groups, self.g_dim)
        g = torch.sigmoid((hn * kn).sum(dim=-1, keepdim=True) * self.scale)  # [B, T, G, 1]
        v = self.proj_v(e_mem).view(B, T, self.groups, self.g_dim)
        return h + (g * v).view(B, T, D)


class GQA(nn.Module):
    def __init__(self, cfg: ChorusGrad8BConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ChorusGrad8BConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GQA(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)

        inject_here = cfg.use_chorus_ple and (not cfg.ple_odd_only or (layer_idx % 2 == 0))
        self.ple_gate = (
            ContextualRMSGate(cfg.d_model, cfg.ple_dim, cfg.ple_basis_gate_groups, cfg.norm_eps)
            if inject_here
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        e_mem: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.ple_gate is not None and e_mem is not None:
            x = self.ple_gate(x, e_mem)
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


def _sigsoftmax_log_probs(logits: torch.Tensor, alpha: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    z = logits.float()
    a = alpha.float().squeeze()
    g = gamma.float().squeeze()
    # log(exp(z) * sigmoid(a*z + g)) = z + log_sigmoid(a*z + g)
    scores = z + F.logsigmoid(a * z + g)
    return scores - torch.logsumexp(scores, dim=-1, keepdim=True)


def chunked_sigsoftmax_ce(
    h_flat: torch.Tensor,
    w_out: torch.Tensor,
    targets_flat: torch.Tensor,
    use_sigsoftmax: bool,
    sig_alpha: Optional[torch.Tensor],
    sig_gamma: Optional[torch.Tensor],
    chunk_size: int = 1024,
) -> torch.Tensor:
    """
    Memory-efficient chunked LM-head cross-entropy / Generalized Sigsoftmax.
    Avoids materializing full [B*S, V] FP32 logits (saves >16 GB VRAM at V=128k!).
    Uses torch.utils.checkpoint per chunk during training for exact gradients at O(chunk*V) VRAM.
    """
    N = h_flat.shape[0]
    total_loss = h_flat.new_zeros((), dtype=torch.float32)

    def _chunk_loss(hc: torch.Tensor, w: torch.Tensor, tc: torch.Tensor, a: torch.Tensor, g: torch.Tensor):
        logits = F.linear(hc, w)
        if use_sigsoftmax:
            log_p = _sigsoftmax_log_probs(logits, a, g)
            return F.nll_loss(log_p, tc, reduction="sum")
        return F.cross_entropy(logits.float(), tc, reduction="sum")

    dummy_a = sig_alpha if sig_alpha is not None else h_flat.new_zeros((1,))
    dummy_g = sig_gamma if sig_gamma is not None else h_flat.new_zeros((1,))

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        hc = h_flat[start:end]
        tc = targets_flat[start:end]
        if torch.is_grad_enabled():
            loss_c = torch.utils.checkpoint.checkpoint(
                _chunk_loss, hc, w_out, tc, dummy_a, dummy_g, use_reentrant=False
            )
        else:
            loss_c = _chunk_loss(hc, w_out, tc, dummy_a, dummy_g)
        total_loss = total_loss + loss_c

    return total_loss / float(N)


class ChorusGrad8BLM(nn.Module):
    def __init__(self, cfg: ChorusGrad8BConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        # Gradient-Scaled Residual Tying: E_in = sg_lambda(E_out) + U_in @ V_in^T
        if cfg.use_grad_tied_residual:
            self.res_u = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.grad_tie_rank))
            self.res_v = nn.Parameter(torch.empty(cfg.d_model, cfg.grad_tie_rank))
            nn.init.normal_(self.res_v, std=1.0 / math.sqrt(cfg.grad_tie_rank))
        else:
            self.res_u = None
            self.res_v = None

        # Static folded input table (populated only after fold_for_serving())
        self._is_folded = False
        self.register_buffer("folded_in_weight", None, persistent=True)

        self.ple_bank = ChorusPLEBank(cfg) if cfg.use_chorus_ple else None
        self.layers = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        if not cfg.tie_embeddings:
            self.lm_head_weight = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
            nn.init.normal_(self.lm_head_weight, std=0.02)
        else:
            self.lm_head_weight = None

        # Two-scalar Generalized Sigsoftmax (1-D shape (1,) for native FSDP compatibility!)
        if cfg.use_sigsoftmax:
            self.sig_alpha = nn.Parameter(torch.ones(1))
            self.sig_gamma = nn.Parameter(torch.zeros(1))
        else:
            self.sig_alpha = None
            self.sig_gamma = None

        self._rope_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def _get_rope(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._rope_cache is None or self._rope_cache[0].device != device or self._rope_cache[0].shape[0] < seq_len:
            self._rope_cache = precompute_rope(
                self.cfg.d_model // self.cfg.n_heads,
                max(seq_len, self.cfg.max_seq_len),
                self.cfg.rope_theta,
                device,
            )
        return self._rope_cache

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._is_folded and self.folded_in_weight is not None:
            return F.embedding(input_ids, self.folded_in_weight)
        w_base = self.tok_emb.weight
        if self.cfg.use_grad_tied_residual and self.res_u is not None and self.res_v is not None:
            base_part = F.embedding(input_ids, scale_grad(w_base, self.cfg.grad_tie_lambda))
            res_part = F.embedding(input_ids, self.res_u) @ self.res_v.t()
            return base_part + res_part
        return F.embedding(input_ids, w_base)

    def _out_weight(self) -> torch.Tensor:
        return self.tok_emb.weight if self.cfg.tie_embeddings else self.lm_head_weight

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, T = input_ids.shape
        cos, sin = self._get_rope(T, input_ids.device)
        x = self._embed_tokens(input_ids)
        e_mem = self.ple_bank(input_ids) if self.ple_bank is not None else None

        for layer in self.layers:
            x = layer(x, cos, sin, e_mem)
        h = self.final_norm(x)
        w_out = self._out_weight()

        if targets is not None:
            loss = chunked_sigsoftmax_ce(
                h.reshape(-1, h.shape[-1]),
                w_out,
                targets.reshape(-1),
                use_sigsoftmax=self.cfg.use_sigsoftmax,
                sig_alpha=self.sig_alpha,
                sig_gamma=self.sig_gamma,
                chunk_size=self.cfg.ce_chunk_size,
            )
            return {"loss": loss}

        logits = F.linear(h, w_out)
        if self.cfg.use_sigsoftmax:
            log_probs = _sigsoftmax_log_probs(logits, self.sig_alpha, self.sig_gamma)
            return {"logits": logits, "log_probs": log_probs}
        return {"logits": logits}

    @torch.no_grad()
    def fold_for_serving(self) -> None:
        """
        Algebraically folds Gradient-Scaled Residual Tying into a single static input table.
        After folding: strictly 1.0x LM-head FLOPs and train_only_extra == 0!
        """
        if self._is_folded:
            return
        if self.cfg.use_grad_tied_residual and self.res_u is not None and self.res_v is not None:
            folded = (self.tok_emb.weight.float() + self.res_u.float() @ self.res_v.float().t()).to(
                self.tok_emb.weight.dtype
            )
            self.folded_in_weight = folded
            self.res_u = None
            self.res_v = None
        self._is_folded = True

    def param_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        ple_sparse = sum(p.numel() for p in self.ple_bank.parameters()) if self.ple_bank is not None else 0
        ple_gates = sum(
            p.numel() for l in self.layers if l.ple_gate is not None for p in l.ple_gate.parameters()
        )
        return {
            "total": total,
            "active_non_offloadable": total - ple_sparse,
            "ple_offloadable_host": ple_sparse,
            "ple_active_gates": ple_gates,
        }

    def config_dict(self) -> dict:
        return asdict(self.cfg)
