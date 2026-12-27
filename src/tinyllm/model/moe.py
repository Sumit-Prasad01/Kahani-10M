from __future__ import annotations

import torch
import torch.nn as nn

from .mlp import build_mlp


class ExpertMLP(nn.Module):
    """Single expert MLP (SwiGLU or GELU) with explicit `d_ff`."""

    def __init__(
        self,
        dim: int,
        d_ff: int,
        swiglu: bool = True,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.net = build_mlp("swiglu" if swiglu else "gelu", dim, d_ff, dropout=dropout, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TopKGate(nn.Module):
    """Top-k softmax gating with Switch-style load-balancing auxiliary loss."""

    def __init__(self, dim: int, n_experts: int, top_k: int = 1) -> None:
        super().__init__()
        if not (1 <= top_k <= n_experts):
            raise ValueError("top_k must be in [1, n_experts]")
        self.n_experts = n_experts
        self.top_k = top_k
        self.w_g = nn.Linear(dim, n_experts, bias=True)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.w_g(x)
        probs = torch.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        if self.top_k > 1:
            topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        num_tokens, num_experts = probs.shape
        importance = probs.mean(dim=0)
        hard1 = topk_idx[:, 0]
        load = torch.zeros(num_experts, device=x.device, dtype=probs.dtype)
        load.scatter_add_(0, hard1, torch.ones_like(hard1, dtype=probs.dtype))
        load = load / max(num_tokens, 1)
        aux_loss = num_experts * (importance * load).sum()
        return topk_idx, topk_vals, aux_loss, load.detach()


class MoE(nn.Module):
    """Single-GPU token-wise top-k Mixture-of-Experts layer."""

    def __init__(
        self,
        dim: int,
        d_ff: int,
        n_experts: int = 4,
        top_k: int = 1,
        swiglu: bool = True,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = TopKGate(dim, n_experts=n_experts, top_k=top_k)
        self.experts = nn.ModuleList(
            [
                ExpertMLP(dim, d_ff, swiglu=swiglu, dropout=dropout, bias=bias)
                for _ in range(n_experts)
            ]
        )
        self.last_load: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, dim = x.shape
        x_flat = x.reshape(batch * seq_len, dim)
        idx, weights, aux_loss, load = self.gate(x_flat)
        self.last_load = load

        y = torch.zeros_like(x_flat)
        for expert_idx, expert in enumerate(self.experts):
            for slot in range(self.top_k):
                sel = idx[:, slot] == expert_idx
                if sel.any():
                    y[sel] += weights[sel, slot : slot + 1] * expert(x_flat[sel])
        return y.view(batch, seq_len, dim), aux_loss


class HybridFFN(nn.Module):
    """Blend dense FFN with MoE: y = alpha * Dense(x) + (1 - alpha) * MoE(x)."""

    def __init__(
        self,
        dim: int,
        d_ff: int,
        alpha: float = 0.5,
        n_experts: int = 4,
        top_k: int = 1,
        swiglu: bool = True,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.dense = build_mlp("swiglu" if swiglu else "gelu", dim, d_ff, dropout=dropout, bias=bias)
        self.moe = MoE(
            dim,
            d_ff,
            n_experts=n_experts,
            top_k=top_k,
            swiglu=swiglu,
            dropout=dropout,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y_dense = self.dense(x)
        y_moe, aux_loss = self.moe(x)
        return self.alpha * y_dense + (1.0 - self.alpha) * y_moe, aux_loss
