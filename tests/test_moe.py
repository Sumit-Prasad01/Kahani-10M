from __future__ import annotations

import torch

from tinyllm.config import ModelConfig
from tinyllm.model import HybridFFN, MoE, TinyLLM, TopKGate


def test_topk_gate_shapes_and_weight_normalization() -> None:
    torch.manual_seed(0)
    gate = TopKGate(dim=32, n_experts=4, top_k=2)
    x = torch.randn(16, 32)
    idx, weights, aux_loss, load = gate(x)

    assert idx.shape == (16, 2)
    assert weights.shape == (16, 2)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(16), atol=1e-5)
    assert torch.isfinite(aux_loss) and aux_loss.item() > 0.0
    assert load.shape == (4,)
    assert torch.allclose(load.sum(), torch.tensor(1.0), atol=1e-5)


def test_moe_and_hybrid_forward_and_active_params() -> None:
    torch.manual_seed(0)
    moe = MoE(dim=32, d_ff=48, n_experts=4, top_k=2, swiglu=True)
    x = torch.randn(2, 6, 32)
    y, aux = moe(x)
    assert y.shape == x.shape
    assert torch.isfinite(aux)
    assert moe.last_load is not None and moe.last_load.shape == (4,)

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
