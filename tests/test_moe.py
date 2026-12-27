from __future__ import annotations

import torch
import torch.nn.functional as F

from tinyllm.config import ModelConfig
from tinyllm.model import HybridFFN, MoE, TinyLLM, TopKGate


def test_topk_gate_shapes_and_weight_normalization() -> None:
    torch.manual_seed(0)
    gate = TopKGate(dim=32, n_experts=4, top_k=2, router_jitter=0.05, z_loss_coef=0.001)
    x = torch.randn(16, 32)
    idx, weights, aux_loss, load = gate(x)

    assert idx.shape == (16, 2)
    assert weights.shape == (16, 2)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(16), atol=1e-5)
    assert torch.isfinite(aux_loss) and aux_loss.item() > 0.0
    assert load.shape == (4,)
    assert torch.allclose(load.sum(), torch.tensor(1.0), atol=1e-5)


def test_moe_bmm_matches_reference_loop() -> None:
    torch.manual_seed(3)
    moe = MoE(
        dim=32,
        d_ff=48,
        n_experts=4,
        top_k=2,
        swiglu=True,
        dropout=0.0,
        capacity_factor=None,
    ).eval()
    x = torch.randn(2, 7, 32)
    with torch.no_grad():
        y_bmm, _ = moe(x)

        x_flat = x.reshape(-1, 32)
        idx, w, _, _ = moe.gate(x_flat)
        y_ref = torch.zeros_like(x_flat)
        for e in range(4):
            for slot in range(2):
                sel = idx[:, slot] == e
                if sel.any():
                    xe = x_flat[sel]
                    h = (xe @ moe.w1[e]) * F.silu(xe @ moe.w2[e])
                    ye = h @ moe.w3[e]
                    y_ref[sel] += w[sel, slot : slot + 1] * ye
        y_ref = y_ref.view_as(x)

    assert torch.allclose(y_bmm, y_ref, atol=1e-5)
    assert moe.last_drop_frac is not None and moe.last_drop_frac.item() == 0.0


def test_moe_and_hybrid_forward_and_active_params() -> None:
    torch.manual_seed(0)
    moe = MoE(dim=32, d_ff=48, n_experts=4, top_k=2, swiglu=True, capacity_factor=1.25)
    x = torch.randn(2, 6, 32)
    y, aux = moe(x)
    assert y.shape == x.shape
    assert torch.isfinite(aux)
    assert moe.last_load is not None and moe.last_load.shape == (4,)
    assert moe.last_drop_frac is not None and 0.0 <= moe.last_drop_frac.item() <= 1.0

    hybrid = HybridFFN(dim=32, d_ff=48, alpha=0.5, n_experts=4, top_k=1, swiglu=True)
    yh, auxh = hybrid(x)
    assert yh.shape == x.shape
    assert torch.isfinite(auxh)

    cfg = ModelConfig(
        vocab_size=128,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=48,
        context_len=16,
        mlp="moe",
        moe_n_experts=4,
        moe_top_k=1,
    )
    model = TinyLLM(cfg)
    assert model.count_active_parameters() < model.count_parameters(unique_only=True)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss_with_aux, _, aux_m = model(idx, targets=idx, include_aux_loss=True)
    _, loss_pure_ce, _, _ = model(idx, targets=idx, include_aux_loss=False)
    assert aux_m is not None and loss_with_aux is not None and loss_pure_ce is not None
    expected_ce = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), idx.reshape(-1))
    assert torch.allclose(loss_pure_ce, expected_ce, atol=1e-6)
    assert loss_with_aux.item() > loss_pure_ce.item()
