#!/usr/bin/env python3
"""
Unit tests verifying CHORUS-GRAD 8B core mathematical & systems invariants:
  1. Chunked Generalized Sigsoftmax forward & backward exact parity vs full materialization
  2. Chorus-PLE strict causality (no future-token leakage!)
  3. Exact algebraic serving fold (train_only_extra == 0, logit diff < 1e-5 in fp32)
  4. End-to-end micro-8B training step + parameter summary sanity check
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from src.model_8b import ChorusGrad8BConfig, ChorusGrad8BLM, _sigsoftmax_log_probs, chunked_sigsoftmax_ce


def test_chunked_sigsoftmax_parity():
    torch.manual_seed(0)
    N, D, V = 64, 32, 128
    h1 = torch.randn(N, D, requires_grad=True)
    w1 = torch.randn(V, D, requires_grad=True)
    a1 = torch.tensor([1.15], requires_grad=True)
    g1 = torch.tensor([-0.30], requires_grad=True)
    t = torch.randint(0, V, (N,))

    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    a2 = a1.detach().clone().requires_grad_(True)
    g2 = g1.detach().clone().requires_grad_(True)

    # Full reference
    log_p = _sigsoftmax_log_probs(F.linear(h1, w1), a1, g1)
    loss_ref = F.nll_loss(log_p, t, reduction="mean")
    loss_ref.backward()

    # Chunked
    loss_chk = chunked_sigsoftmax_ce(h2, w2, t, True, a2, g2, chunk_size=13)
    loss_chk.backward()

    assert torch.allclose(loss_ref, loss_chk, atol=1e-5), f"loss mismatch: {loss_ref} vs {loss_chk}"
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5), "h grad mismatch"
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5), "w grad mismatch"
    assert torch.allclose(a1.grad, a2.grad, atol=1e-5), "alpha grad mismatch"
    assert torch.allclose(g1.grad, g2.grad, atol=1e-5), "gamma grad mismatch"
    print("[PASS] test_chunked_sigsoftmax_parity")


def test_causality_and_serving_fold():
    torch.manual_seed(42)
    cfg = ChorusGrad8BConfig(
        vocab_size=256,
        n_layers=4,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=192,
        max_seq_len=32,
        ple_dim=32,
        ple_n_hash_heads=4,
        ple_hash_buckets=512,
        ple_basis_gate_groups=4,
        grad_tie_rank=16,
        ce_chunk_size=16,
    )
    model = ChorusGrad8BLM(cfg)
    # Give non-zero residual & ple_v weights to exercise all paths!
    with torch.no_grad():
        model.res_u.normal_(std=0.05)
        for l in model.layers:
            if l.ple_gate is not None:
                l.ple_gate.proj_v.weight.normal_(std=0.05)

    # 1. Strict causality test: mutating future tokens must not change prefix logits!
    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    x2[:, 10:] = (x2[:, 10:] + 7) % cfg.vocab_size
    model.eval()
    with torch.no_grad():
        out1 = model(x1)["logits"]
        out2 = model(x2)["logits"]
    max_causal_diff = (out1[:, :10] - out2[:, :10]).abs().max().item()
    assert max_causal_diff < 1e-5, f"Causality violation! diff={max_causal_diff}"

    # 2. Training step + backward test
    model.train()
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    loss = model(x1, y)["loss"]
    loss.backward()
    assert model.sig_alpha.grad is not None and model.res_u.grad is not None

    # 3. Exact algebraic serving fold parity
    model.eval()
    with torch.no_grad():
        logits_before = model(x1)["logits"].clone()
        model.fold_for_serving()
        logits_after = model(x1)["logits"]
    fold_diff = (logits_before - logits_after).abs().max().item()
    assert model.res_u is None and model.res_v is None, "train-only residual not removed!"
    assert fold_diff < 1e-5, f"Folding parity failed! diff={fold_diff}"
    print(f"[PASS] test_causality_and_serving_fold (causal_diff={max_causal_diff:.2e}, fold_diff={fold_diff:.2e})")


if __name__ == "__main__":
    test_chunked_sigsoftmax_parity()
    test_causality_and_serving_fold()
    print("ALL 8B UNIT TESTS PASSED!")
